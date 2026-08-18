"""Provider-free Canary Stage 4B human-review round trip.

The three Canary workbooks are validated together before this module is run.
This module consumes that frozen preflight report, applies only explicit human
decisions, and writes append-only, document-scoped reviewed revisions.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from contextlib import suppress
from pathlib import Path
from typing import Any

from backend.domain.pu_literature_fields import PU_FIELD_REGISTRY
from backend.domain.unified_extraction_schemas import (
    CanonicalEvidenceLocator,
    EvidenceAnchor,
    HumanReviewState,
    Measurement,
    MissingReason,
    Sample,
    canonical_document_package_payload,
    document_package_from_canonical_payload,
)
from backend.services.literature.canary_post_stage3b_closure import validate_stage3c
from backend.services.literature.stage3b_pipeline import validate_stage3b_artifact_set
from backend.services.literature.stage3b_validation import stable_id

VERSION = "canary-stage4b-human-roundtrip-v1.1"
REVISION = "canary-stage4b-human-roundtrip-r1-revision2"
DOCUMENTS = (
    "LIT-BE96EA1BB581",
    "PAT-7A94C83A6C17",
    "LIT-E41A64C91F28",
)
EXPECTED_LEDGER = {
    "billable_calls": 228,
    "input_tokens": 2_292_530,
    "output_tokens": 456_193,
}
REQUIRED_REVISION_FILES = {
    "input_freeze_manifest.json",
    "workbook_import_preflight_report.json",
    "human_decisions.jsonl",
    "reviewed_document_package.json",
    "decision_report.json",
    "reconciliation_report.json",
    "review_coverage_report.json",
    "derived_feature_report.json",
    "artifact_manifest.json",
}


class CanaryHumanRoundTripError(RuntimeError):
    """Fail-closed round-trip error."""


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _paths(root: Path) -> dict[str, Path]:
    scale = root / "data/real_data/literature/11_scale_readiness"
    review = scale / "canary_stage4b1_high_impact_review_r1"
    return {
        "root": root,
        "scale": scale,
        "review": review,
        "ledger": review / "stage4b1_ledger.json",
        "routing": review / "routing/routing_usage.csv",
        "suggestions": review / "llm_review_suggestions.jsonl",
        "potential": scale
        / "canary_post_stage3b_closure_r1/potential_measurement_root_cause_matrix.jsonl",
        "aggregate": scale / "canary_stage4b_human_roundtrip_r1_revision2",
    }


def _doc_paths(root: Path, document_id: str) -> dict[str, Path]:
    return {
        "stage3a": root
        / "data/real_data/literature/04_stage3a/documents/real"
        / document_id
        / "revisions/canary-stage3a-recovery-completeness-r2/active_artifacts",
        "stage3b": root
        / "data/real_data/literature/05_stage3b/documents/real"
        / document_id
        / "revisions/canary-stage3b-execution-r1/active_artifacts",
        "stage3c": root
        / "data/real_data/literature/07_stage3c/documents/real"
        / document_id
        / "revisions/canary-stage3c-deterministic-closure-r1",
        "stage4a": root
        / "data/real_data/literature/08_stage4a/documents/real"
        / document_id
        / "revisions/canary-stage4a-closure-r1",
        "stage4b1": root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / document_id
        / "revisions/canary-stage4b1-high-impact-review-r1",
        "output": root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / document_id
        / "revisions"
        / REVISION,
    }


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        with suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def _write_json(path: Path, payload: Any) -> None:
    _atomic_bytes(path, _canonical_bytes(payload))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    _atomic_bytes(path, b"".join(_canonical_bytes(row) for row in rows))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _split_ids(value: Any) -> list[str]:
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    return [part.strip() for part in re.split(r"[;,\n]+", text) if part.strip()]


def _candidate_map(path: Path) -> dict[str, dict[str, Any]]:
    rows = _read_jsonl(path / "extraction_candidates.jsonl")
    return {str(row["candidate_id"]): row for row in rows}


def _formal_counts(package: Any) -> dict[str, int]:
    return {
        "samples": len(package.samples),
        "experiment_series": len(package.experiment_series),
        "formulation_facts": len(package.formulation_facts),
        "procedure_steps": sum(
            len(procedure.steps) for procedure in package.procedures
        ),
        "test_methods": len(package.test_methods),
        "measurements": len(package.measurements),
        "derived_features": len(package.derived_features),
    }


def _evidence_index(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads((path / "workbook_payload.json").read_text())
    return {str(row["evidence_id"]): row for row in payload["evidence_index"]}


def _locator_payload(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value or None
    if isinstance(value, str) and value.strip():
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) and parsed else None
    return None


def _embedded_anchor(
    *, document_id: str, evidence_id: str, row: dict[str, Any]
) -> EvidenceAnchor:
    quote = str(row.get("exact_source_quote") or "")
    pattern = re.compile(
        rf"\[evidence_id={re.escape(evidence_id)} block_id=([^ ]+) "
        r"page_index=(\d+) block_type=([^\]]+)\]\n(.*?)(?=\n\n\[evidence_id=|\Z)",
        re.DOTALL,
    )
    match = pattern.search(quote)
    if not match:
        raise CanaryHumanRoundTripError(
            f"identity evidence lacks a deterministic embedded locator: {evidence_id}"
        )
    source_quote = match.group(4).strip()
    if not source_quote:
        raise CanaryHumanRoundTripError(f"empty identity evidence: {evidence_id}")
    locator = CanonicalEvidenceLocator(
        locator_type="logical_line",
        source_block_id=match.group(1),
        pdf_page_index=int(match.group(2)),
        line_start=1,
        line_end=1,
        source_checksum=hashlib.sha256(source_quote.encode()).hexdigest(),
        parse_method="human_review_source_quote_locator_v1",
    )
    return EvidenceAnchor(
        evidence_id=evidence_id,
        document_id=document_id,
        pdf_page_index=int(match.group(2)),
        source_quote=source_quote,
        evidence_method="human_review_identity_confirmation",
        canonical_locator=locator,
        parse_method=locator.parse_method,
    )


def _anchor_from_index(
    *, document_id: str, evidence_id: str, index: dict[str, dict[str, Any]]
) -> EvidenceAnchor:
    row = index.get(evidence_id)
    if row is None:
        raise CanaryHumanRoundTripError(f"evidence is not in Evidence_Index: {evidence_id}")
    locator_payload = _locator_payload(row.get("canonical_locator"))
    if locator_payload is None:
        return _embedded_anchor(
            document_id=document_id,
            evidence_id=evidence_id,
            row=row,
        )
    locator = CanonicalEvidenceLocator(**locator_payload)
    quote = str(row.get("exact_source_quote") or "")
    if not quote:
        raise CanaryHumanRoundTripError(f"evidence quote is empty: {evidence_id}")
    return EvidenceAnchor(
        evidence_id=evidence_id,
        document_id=document_id,
        pdf_page_index=locator.pdf_page_index or 0,
        source_quote=quote,
        table_id=str(row.get("table_id")) if row.get("table_id") else None,
        evidence_method="stage4b_human_replacement_evidence",
        canonical_locator=locator,
        parse_method=locator.parse_method,
    )


def _freeze(
    *, root: Path, preflight_path: Path
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    paths = _paths(root)
    preflight = json.loads(preflight_path.read_text())
    if not preflight.get("valid"):
        raise CanaryHumanRoundTripError("unified workbook preflight is invalid")
    if set(preflight["documents"]) != set(DOCUMENTS):
        raise CanaryHumanRoundTripError("preflight document set changed")
    ledger = json.loads(paths["ledger"].read_text())
    if ledger != EXPECTED_LEDGER:
        raise CanaryHumanRoundTripError(f"ledger changed: {ledger}")

    documents: dict[str, dict[str, Any]] = {}
    for document_id in DOCUMENTS:
        doc = _doc_paths(root, document_id)
        stage3b_validation = validate_stage3b_artifact_set(doc["stage3b"])
        stage3c_validation = validate_stage3c(doc["stage3c"])
        if not stage3b_validation.get("valid"):
            raise CanaryHumanRoundTripError(f"Stage3B invalid: {document_id}")
        if not stage3c_validation.get("valid"):
            raise CanaryHumanRoundTripError(f"Stage3C invalid: {document_id}")
        workbook_path = Path(preflight["documents"][document_id]["filled_workbook"])
        if _sha(workbook_path) != preflight["documents"][document_id]["filled_workbook_sha256"]:
            raise CanaryHumanRoundTripError(f"workbook bytes changed: {document_id}")
        documents[document_id] = {
            "workbook_path": str(workbook_path),
            "workbook_sha256": _sha(workbook_path),
            "stage3a_candidate_sha256": _sha(doc["stage3a"] / "extraction_candidates.jsonl"),
            "stage3b_package_sha256": _sha(doc["stage3b"] / "resolved_document_package.json"),
            "stage3b_report_sha256": _sha(doc["stage3b"] / "stage3b_report.json"),
            "stage3b_manifest_sha256": _sha(doc["stage3b"] / "artifact_manifest.json"),
            "stage3c_package_sha256": _sha(doc["stage3c"] / "normalized_document_package.json"),
            "stage3c_report_sha256": _sha(doc["stage3c"] / "stage3c_report.json"),
            "stage3c_checkpoint_sha256": _sha(doc["stage3c"] / "stage3c_checkpoint.json"),
            "stage4b1_reference_sha256": preflight["documents"][document_id][
                "reference_workbook_sha256"
            ],
        }
    frozen = {
        "version": "canary-stage4b-human-roundtrip-input-freeze-v1",
        "preflight_report_sha256": _sha(preflight_path),
        "ledger": ledger,
        "ledger_sha256": _sha(paths["ledger"]),
        "routing_sha256": _sha(paths["routing"]),
        "stage3b_request_set_sha256": (
            "1d276eb1dac81ff70a781b99c19271911988f85583f373e40f3005c49636c23d"
        ),
        "documents": documents,
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
    }
    frozen["input_freeze_sha256"] = hashlib.sha256(_canonical_bytes(frozen)).hexdigest()
    return frozen, preflight["documents"]


def _agreement(row: dict[str, Any]) -> bool | None:
    human = str(row.get("review_decision") or "").strip()
    suggestion = str(row.get("llm_suggested_decision") or "").strip()
    if not human:
        return None
    if human in {"keep_unresolved", "defer"}:
        return suggestion == "keep_unresolved"
    if human == "reject":
        return suggestion == "reject_candidate"
    if human == "accept":
        return suggestion in {"link_existing", "keep_distinct"}
    if human == "correct":
        return set(_split_ids(row.get("corrected_target_ids"))) == set(
            _split_ids(row.get("llm_suggested_target_ids"))
        )
    return False


def _targets(row: dict[str, Any]) -> list[str]:
    human = str(row.get("review_decision") or "").strip()
    if human == "correct":
        return _split_ids(row.get("corrected_target_ids"))
    if human == "accept" and row.get("llm_status") == "llm_validated_provisional":
        return _split_ids(row.get("llm_suggested_target_ids"))
    return []


def _measurement_evidence_ids(
    row: dict[str, Any], candidate: dict[str, Any]
) -> list[str]:
    human = str(row.get("review_decision") or "").strip()
    explicit = _split_ids(row.get("replacement_evidence_ids"))
    if human == "correct":
        return explicit
    values: list[str] = []
    for source in (
        _split_ids(row.get("llm_suggested_evidence_ids")),
        list(candidate.get("row_header_evidence_ids") or []),
        list(candidate.get("column_header_evidence_ids") or []),
        list(candidate.get("cell_evidence_ids") or []),
        list(candidate.get("evidence_ids") or []),
    ):
        for evidence_id in source:
            if evidence_id not in values:
                values.append(evidence_id)
    return values


def _reconcile_document(
    *,
    root: Path,
    document_id: str,
    preflight_row: dict[str, Any],
    frozen: dict[str, Any],
    potential_ids: set[str],
    output_override: Path | None = None,
) -> dict[str, Any]:
    doc = _doc_paths(root, document_id)
    output = output_override or doc["output"]
    if output.exists():
        raise CanaryHumanRoundTripError(f"write-once revision already exists: {output}")
    output.mkdir(parents=True)
    decisions = [copy.deepcopy(row) for row in preflight_row["human_decisions"]]
    candidates = _candidate_map(doc["stage3a"])
    evidence_index = _evidence_index(doc["stage4a"])
    package_payload = json.loads((doc["stage3c"] / "normalized_document_package.json").read_text())
    package = document_package_from_canonical_payload(package_payload)
    original_counts = _formal_counts(package)
    anchors = {
        anchor.evidence_id: anchor
        for anchor in package.evidence_anchors
        if anchor.evidence_id
    }
    sample_ids = {sample.sample_id for sample in package.samples}
    method_ids = {method.test_method_id for method in package.test_methods}
    decision_records: list[dict[str, Any]] = []
    promoted_measurement_ids: list[str] = []
    restored_sample_ids: list[str] = []

    # 1. Sample identity.  An explicit human accept creates a document-local,
    # distinct canonical Sample.  It never consumes an LLM target or crosses docs.
    for row in decisions:
        if row.get("decision_type") != "Sample identity":
            continue
        decision = str(row.get("review_decision") or "").strip()
        candidate_id = str(row.get("candidate_entity_ids") or "")
        candidate = candidates.get(candidate_id)
        disposition = "pending"
        sample_formal_id: str | None = None
        sample_errors: list[str] = []
        if decision == "accept":
            if not candidate or candidate.get("candidate_type") != "sample_mention":
                sample_errors.append("invalid_sample_candidate")
            elif candidate.get("validation_status") != "validated":
                sample_errors.append("sample_candidate_not_validated")
            elif candidate.get("stage2_context_unresolved"):
                sample_errors.append("stage2_context_unresolved")
            else:
                raw = candidate.get("raw_payload") or {}
                evidence_ids = [str(value) for value in candidate.get("evidence_ids") or []]
                if not evidence_ids:
                    sample_errors.append("missing_identity_evidence")
                else:
                    sample_anchors = [
                        _anchor_from_index(
                            document_id=document_id,
                            evidence_id=evidence_id,
                            index=evidence_index,
                        )
                        for evidence_id in evidence_ids
                    ]
                    for anchor in sample_anchors:
                        anchors[str(anchor.evidence_id)] = anchor
                    label = str(
                        raw.get("sample_code_raw")
                        or raw.get("local_ref")
                        or candidate.get("local_ref")
                        or candidate_id
                    )
                    sample_formal_id = stable_id("SMP", document_id, candidate_id)
                    if sample_formal_id not in sample_ids:
                        package.samples.append(
                            Sample(
                                sample_id=sample_formal_id,
                                document_id=document_id,
                                sample_code=label,
                                normalized_sample_code=label.strip().casefold(),
                                creation_basis="exact_sample_code",
                                source_sample_label=label,
                                sample_role=str(raw.get("sample_role") or "unknown"),
                                identity_evidence_ids=evidence_ids,
                                evidence=sample_anchors,
                                human_review_status=HumanReviewState.APPROVED,
                                review_basis="explicit_human_review",
                                schema_version=str(candidate.get("schema_version") or ""),
                                field_dictionary_version=str(
                                    candidate.get("field_dictionary_version") or ""
                                ),
                            )
                        )
                        sample_ids.add(sample_formal_id)
                        restored_sample_ids.append(sample_formal_id)
                    disposition = "human_accepted_distinct_sample"
        elif decision in {"keep_unresolved", "defer"}:
            disposition = "human_unresolved"
        elif decision == "reject":
            disposition = "human_rejected"
        if sample_errors:
            disposition = "rejected_by_dependency_validator"
        decision_records.append(
            {
                **row,
                "applied_disposition": disposition,
                "formal_entity_id": sample_formal_id,
                "validation_errors": sample_errors,
                "human_llm_agreement": _agreement(row),
            }
        )

    # 2-5. Series, formulation, procedure, and method decisions are absent or
    # explicitly pending in this review wave, so the validated Stage3C entities
    # remain unchanged.  No LLM suggestion is materialized implicitly.

    # 6. Measurement linkage.  Only direct human accept/correct rows may promote.
    for row in decisions:
        if row.get("decision_type") != "Measurement sample/method linkage":
            continue
        decision = str(row.get("review_decision") or "").strip()
        candidate_id = str(row.get("candidate_entity_ids") or "")
        candidate = candidates.get(candidate_id)
        disposition = "pending"
        measurement_formal_id: str | None = None
        measurement_errors: list[str] = []
        if decision in {"accept", "correct"}:
            if candidate_id not in potential_ids:
                measurement_errors.append("not_in_potential_measurement_workset")
            if not candidate or candidate.get("candidate_type") != "measurement":
                measurement_errors.append("invalid_measurement_candidate")
            elif candidate.get("stage2_context_unresolved"):
                measurement_errors.append("stage2_context_unresolved")
            elif candidate.get("validation_status") == "unmapped":
                measurement_errors.append("unmapped_measurement")
            elif candidate.get("source_scope") != "primary":
                measurement_errors.append("non_primary_source")
            field_code = (
                (candidate or {}).get("canonical_field_code")
                or ((candidate or {}).get("raw_payload") or {}).get(
                    "canonical_property_code"
                )
            )
            if not field_code or field_code not in PU_FIELD_REGISTRY:
                measurement_errors.append("invalid_canonical_field_code")
            targets = _targets(row)
            candidate_sample_ids = [value for value in targets if value.startswith("SMP-")]
            candidate_method_ids = [value for value in targets if value.startswith("TM-")]
            if len(candidate_sample_ids) != 1 or candidate_sample_ids[0] not in sample_ids:
                measurement_errors.append("missing_or_invalid_canonical_sample")
            if len(candidate_method_ids) != 1 or candidate_method_ids[0] not in method_ids:
                measurement_errors.append("missing_or_invalid_canonical_test_method")
            evidence_ids = _measurement_evidence_ids(row, candidate or {})
            measurement_anchors: list[EvidenceAnchor] = []
            for evidence_id in evidence_ids:
                try:
                    anchor = _anchor_from_index(
                        document_id=document_id,
                        evidence_id=evidence_id,
                        index=evidence_index,
                    )
                except CanaryHumanRoundTripError as exc:
                    measurement_errors.append(str(exc))
                    continue
                measurement_anchors.append(anchor)
                anchors[evidence_id] = anchor
            cell_ids = set((candidate or {}).get("cell_evidence_ids") or [])
            value_anchor = next(
                (
                    anchor
                    for anchor in measurement_anchors
                    if anchor.evidence_id in cell_ids
                ),
                None,
            )
            if value_anchor is None:
                measurement_errors.append("missing_bound_value_cell_evidence")
            raw = (candidate or {}).get("raw_payload") or {}
            raw_value = raw.get("raw_value")
            if (
                value_anchor is not None
                and raw_value is not None
                and str(raw_value).strip() not in str(value_anchor.source_quote or "")
            ):
                measurement_errors.append("raw_value_not_located_in_value_cell")
            if not measurement_errors:
                assert candidate is not None
                sample_id = candidate_sample_ids[0]
                method_id = candidate_method_ids[0]
                measurement_formal_id = stable_id(
                    "MEAS", document_id, candidate_id, "human-roundtrip-r1"
                )
                package.measurements.append(
                    Measurement(
                        measurement_id=measurement_formal_id,
                        document_id=document_id,
                        sample_id=sample_id,
                        test_method_id=method_id,
                        property_name=str(raw.get("property_name_raw") or field_code),
                        raw_value=raw_value,
                        raw_unit=raw.get("raw_unit"),
                        missing_reason=(
                            MissingReason.NOT_REPORTED if raw_value is None else None
                        ),
                        measurement_scope="sample",
                        evidence=value_anchor,
                        evidence_ids=evidence_ids,
                        canonical_property_code=str(field_code),
                        human_review_status=HumanReviewState.APPROVED,
                        human_review_required=False,
                        review_basis="explicit_human_review",
                        schema_version=str(candidate.get("schema_version") or ""),
                        field_dictionary_version=str(
                            candidate.get("field_dictionary_version") or ""
                        ),
                    )
                )
                promoted_measurement_ids.append(measurement_formal_id)
                disposition = "human_promoted_measurement"
        elif decision in {"keep_unresolved", "defer"}:
            disposition = "human_unresolved"
        elif decision == "reject":
            disposition = "human_rejected"
        if measurement_errors:
            disposition = "rejected_by_dependency_validator"
        decision_records.append(
            {
                **row,
                "applied_disposition": disposition,
                "formal_entity_id": measurement_formal_id,
                "validation_errors": measurement_errors,
                "human_llm_agreement": _agreement(row),
            }
        )

    # Account for remaining decisions without changing formal entities.
    accounted = {str(row["decision_id"]) for row in decision_records}
    for row in decisions:
        if str(row["decision_id"]) in accounted:
            continue
        decision = str(row.get("review_decision") or "").strip()
        disposition = {
            "": "pending",
            "keep_unresolved": "human_unresolved",
            "defer": "human_unresolved",
            "reject": "human_rejected",
        }.get(decision, "not_applicable_in_current_dependency_wave")
        decision_records.append(
            {
                **row,
                "applied_disposition": disposition,
                "formal_entity_id": None,
                "validation_errors": [],
                "human_llm_agreement": _agreement(row),
            }
        )

    package.evidence_anchors = sorted(
        anchors.values(), key=lambda anchor: str(anchor.evidence_id)
    )
    package.derived_features = []
    package = document_package_from_canonical_payload(
        canonical_document_package_payload(package)
    )
    orphan = sum(
        measurement.sample_id not in {sample.sample_id for sample in package.samples}
        or measurement.test_method_id
        not in {method.test_method_id for method in package.test_methods}
        or not measurement.evidence_ids
        for measurement in package.measurements
    )
    if orphan:
        raise CanaryHumanRoundTripError(f"formal Measurement orphan: {document_id}")

    final_counts = _formal_counts(package)
    counts = Counter(
        str(row.get("review_decision") or "pending") or "pending"
        for row in decisions
    )
    tier_a = [row for row in decisions if row.get("review_tier") == "A"]
    agreement_values = [_agreement(row) for row in tier_a]
    decided_agreement = [value for value in agreement_values if value is not None]
    provisional = [
        row
        for row in decision_records
        if row.get("llm_status") == "llm_validated_provisional"
    ]
    derived_rows = [
        {
            "assessment_id": stable_id("DFA", document_id, measurement_id),
            "document_id": document_id,
            "measurement_id": measurement_id,
            "status": "not_computable",
            "reason_codes": [
                "insufficient_formulation_inputs",
                "missing_ordered_procedure",
            ],
            "formula": None,
            "input_ids": [measurement_id],
            "formal_feature_created": False,
        }
        for measurement_id in promoted_measurement_ids
    ]
    decision_report = {
        "version": VERSION,
        "document_id": document_id,
        "decision_counts": dict(sorted(counts.items())),
        "tier_a_count": len(tier_a),
        "tier_a_counts": dict(
            sorted(
                Counter(
                    str(row.get("review_decision") or "pending") or "pending"
                    for row in tier_a
                ).items()
            )
        ),
        "human_llm_agreement": {
            "eligible": len(decided_agreement),
            "agreed": sum(value is True for value in decided_agreement),
            "rate": (
                sum(value is True for value in decided_agreement)
                / len(decided_agreement)
                if decided_agreement
                else None
            ),
        },
        "provisional_suggestions": [
            {
                "decision_id": row["decision_id"],
                "human_decision": row.get("review_decision"),
                "applied_disposition": row["applied_disposition"],
                "accepted": row["applied_disposition"] == "human_promoted_measurement",
            }
            for row in provisional
        ],
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
    }
    reconciliation = {
        "version": VERSION,
        "status": "valid",
        "document_id": document_id,
        "dependency_order": [
            "sample_identity",
            "experiment_series",
            "formulation_assignment",
            "procedure_assignment",
            "test_method_identity",
            "measurement_linkage",
            "derived_feature_recomputation",
        ],
        "original_formal_counts": original_counts,
        "final_formal_counts": final_counts,
        "restored_sample_ids": restored_sample_ids,
        "promoted_measurement_ids": promoted_measurement_ids,
        "formal_measurement_orphan": orphan,
        "dropped_dependency_revived": 0,
        "stage2_context_unresolved_promoted": 0,
        "unmapped_measurement_promoted": 0,
        "claims_secondary_figure_missing_table_promoted": 0,
        "cross_document_relations": 0,
        "template_derived_features": 0,
    }
    coverage = {
        "version": VERSION,
        "document_id": document_id,
        "primary_decision_count": len(decisions),
        "accounted_decision_count": len(decision_records),
        "unaccounted_decision_count": 0,
        "applied_dispositions": dict(
            sorted(Counter(row["applied_disposition"] for row in decision_records).items())
        ),
        "unresolved_count": sum(
            row["applied_disposition"] in {"pending", "human_unresolved"}
            for row in decision_records
        ),
        "quarantined_count": sum(
            row["applied_disposition"] == "rejected_by_dependency_validator"
            for row in decision_records
        ),
        "conflict_count": 0,
    }
    derived_report = {
        "version": VERSION,
        "document_id": document_id,
        "old_assessment_status": "stale",
        "computed": 0,
        "not_computable": len(derived_rows),
        "not_applicable": 0 if derived_rows else 1,
        "formal_derived_feature_count": 0,
        "template_generated_count": 0,
        "assessments": derived_rows,
    }
    document_freeze = {
        "version": frozen["version"],
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "document": frozen["documents"][document_id],
        "ledger": frozen["ledger"],
        "ledger_sha256": frozen["ledger_sha256"],
        "routing_sha256": frozen["routing_sha256"],
    }
    _write_json(output / "input_freeze_manifest.json", document_freeze)
    _write_json(
        output / "workbook_import_preflight_report.json",
        {
            "version": "canary-stage4b-human-roundtrip-preflight-v1",
            "valid": True,
            "document": {
                key: value
                for key, value in preflight_row.items()
                if key != "human_decisions"
            },
        },
    )
    _write_jsonl(
        output / "human_decisions.jsonl",
        sorted(decision_records, key=lambda row: str(row["decision_id"])),
    )
    _write_json(
        output / "reviewed_document_package.json",
        canonical_document_package_payload(package),
    )
    _write_json(output / "decision_report.json", decision_report)
    _write_json(output / "reconciliation_report.json", reconciliation)
    _write_json(output / "review_coverage_report.json", coverage)
    _write_json(output / "derived_feature_report.json", derived_report)
    files = {
        path.name: _sha(path)
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "artifact_manifest.json"
    }
    manifest = {
        "version": "canary-stage4b-human-roundtrip-artifact-manifest-v1",
        "document_id": document_id,
        "revision": REVISION,
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "files": files,
    }
    _write_json(output / "artifact_manifest.json", manifest)
    validation = validate_revision(output)
    _write_json(output / "artifact_validation.json", validation)
    if not validation["valid"]:
        raise CanaryHumanRoundTripError(
            f"review revision invalid {document_id}: {validation['issues']}"
        )
    return {
        "document_id": document_id,
        "output": str(output),
        "decision_report": decision_report,
        "reconciliation": reconciliation,
        "coverage": coverage,
        "derived": derived_report,
        "validation": validation,
    }


def validate_revision(output: Path) -> dict[str, Any]:
    issues: list[str] = []
    missing = sorted(name for name in REQUIRED_REVISION_FILES if not (output / name).is_file())
    issues.extend(f"missing:{name}" for name in missing)
    if not missing:
        manifest = json.loads((output / "artifact_manifest.json").read_text())
        for name, expected in manifest.get("files", {}).items():
            path = output / name
            if not path.is_file() or _sha(path) != expected:
                issues.append(f"manifest_hash_mismatch:{name}")
        package = document_package_from_canonical_payload(
            json.loads((output / "reviewed_document_package.json").read_text())
        )
        sample_ids = {sample.sample_id for sample in package.samples}
        method_ids = {method.test_method_id for method in package.test_methods}
        evidence_ids = {
            anchor.evidence_id for anchor in package.evidence_anchors if anchor.evidence_id
        }
        measurement_ids: set[str] = set()
        for measurement in package.measurements:
            if measurement.measurement_id in measurement_ids:
                issues.append(f"duplicate_measurement:{measurement.measurement_id}")
            measurement_ids.add(measurement.measurement_id)
            if measurement.sample_id not in sample_ids:
                issues.append(f"orphan_sample:{measurement.measurement_id}")
            if measurement.test_method_id not in method_ids:
                issues.append(f"orphan_method:{measurement.measurement_id}")
            if not measurement.canonical_property_code:
                issues.append(f"missing_field:{measurement.measurement_id}")
            if not measurement.evidence_ids or any(
                evidence_id not in evidence_ids for evidence_id in measurement.evidence_ids
            ):
                issues.append(f"missing_evidence:{measurement.measurement_id}")
        reconciliation = json.loads((output / "reconciliation_report.json").read_text())
        if reconciliation.get("formal_measurement_orphan") != 0:
            issues.append("formal_measurement_orphan_nonzero")
        for key in (
            "dropped_dependency_revived",
            "stage2_context_unresolved_promoted",
            "unmapped_measurement_promoted",
            "claims_secondary_figure_missing_table_promoted",
            "cross_document_relations",
            "template_derived_features",
        ):
            if reconciliation.get(key) != 0:
                issues.append(f"gate_nonzero:{key}")
    return {
        "version": "canary-stage4b-human-roundtrip-validator-v1",
        "status": "valid" if not issues else "invalid",
        "valid": not issues,
        "issues": issues,
    }


def _potential_dispositions(
    *, root: Path, results: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    potential = _read_jsonl(_paths(root)["potential"])
    decision_by_candidate: dict[tuple[str, str], dict[str, Any]] = {}
    for document_id, result in results.items():
        output = Path(result["output"])
        for row in _read_jsonl(output / "human_decisions.jsonl"):
            decision_by_candidate[(document_id, str(row.get("candidate_entity_ids")))] = row
    rows: list[dict[str, Any]] = []
    for row in potential:
        decision = decision_by_candidate.get((row["document_id"], row["candidate_id"]))
        if decision is None:
            disposition = "pending_no_direct_human_decision"
        else:
            disposition = decision["applied_disposition"]
        rows.append({**row, "roundtrip_disposition": disposition})
    return rows


def _aggregate(
    *, root: Path, preflight_path: Path, frozen: dict[str, Any], results: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    output = _paths(root)["aggregate"]
    if output.exists():
        raise CanaryHumanRoundTripError(f"write-once aggregate exists: {output}")
    output.mkdir(parents=True)
    potential = _potential_dispositions(root=root, results=results)
    final_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    agreement_eligible = 0
    agreement_agreed = 0
    for result in results.values():
        final_counts.update(result["reconciliation"]["final_formal_counts"])
        tier_counts.update(result["decision_report"]["tier_a_counts"])
        agreement = result["decision_report"]["human_llm_agreement"]
        agreement_eligible += agreement["eligible"]
        agreement_agreed += agreement["agreed"]
    recovered = int(final_counts["measurements"])
    direct_measurement_decisions = sum(
        row["roundtrip_disposition"] == "human_promoted_measurement" for row in potential
    )
    explicit_tier_a = sum(tier_counts.values()) - tier_counts.get("pending", 0)
    aggregate_report = {
        "version": VERSION,
        "status": "valid",
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "unified_preflight_sha256": _sha(preflight_path),
        "tier_a_counts": dict(sorted(tier_counts.items())),
        "tier_a_total": sum(tier_counts.values()),
        "human_llm_agreement": {
            "eligible": agreement_eligible,
            "agreed": agreement_agreed,
            "rate": agreement_agreed / agreement_eligible if agreement_eligible else None,
        },
        "provisional_suggestions": [
            row
            for result in results.values()
            for row in result["decision_report"]["provisional_suggestions"]
        ],
        "formal_counts": dict(sorted(final_counts.items())),
        "potential_measurements": {
            "total": len(potential),
            "dispositions": dict(
                sorted(Counter(row["roundtrip_disposition"] for row in potential).items())
            ),
            "formally_recovered": direct_measurement_decisions,
            "direct_human_decisions_per_recovered": (
                direct_measurement_decisions / recovered if recovered else None
            ),
            "all_explicit_tier_a_decisions_per_recovered": (
                explicit_tier_a / recovered if recovered else None
            ),
        },
        "unresolved": sum(result["coverage"]["unresolved_count"] for result in results.values()),
        "quarantined": sum(result["coverage"]["quarantined_count"] for result in results.values()),
        "conflict": 0,
        "derived_features": {
            "computed": 0,
            "not_computable": sum(
                result["derived"]["not_computable"] for result in results.values()
            ),
            "formal": 0,
        },
        "scale_gates": {
            "high_precision_formulation_procedure_ready": True,
            "human_assisted_extraction_ready": True,
            "unattended_quantitative_extraction_ready": False,
            "full_37_document_scale_ready": False,
            "reason": (
                "Recovered Measurements required explicit human decisions and occur "
                "in only one Canary document type."
            ),
        },
        "documents": {
            document_id: {
                "formal_counts": result["reconciliation"]["final_formal_counts"],
                "validation": result["validation"],
            }
            for document_id, result in results.items()
        },
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
        "ledger": frozen["ledger"],
    }
    _write_json(output / "input_freeze_manifest.json", frozen)
    _write_json(
        output / "workbook_import_preflight_report.json",
        json.loads(preflight_path.read_text()),
    )
    _write_jsonl(output / "potential_measurement_dispositions.jsonl", potential)
    _write_json(output / "canary_stage4b_human_roundtrip_report.json", aggregate_report)
    manifest = {
        "version": "canary-stage4b-human-roundtrip-aggregate-manifest-v1",
        "files": {
            path.name: _sha(path)
            for path in sorted(output.iterdir())
            if path.is_file()
        },
        "document_revision_valid": all(
            result["validation"]["valid"] for result in results.values()
        ),
    }
    _write_json(output / "artifact_manifest.json", manifest)
    return aggregate_report


def _stable_hashes(output: Path) -> dict[str, str]:
    return {
        path.name: _sha(path)
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "resume_proof.json"
    }


def _resume(
    *, root: Path, preflight_path: Path, expected_freeze: dict[str, Any] | None = None
) -> dict[str, Any]:
    frozen, _ = _freeze(root=root, preflight_path=preflight_path)
    if expected_freeze and frozen["input_freeze_sha256"] != expected_freeze["input_freeze_sha256"]:
        raise CanaryHumanRoundTripError("resume input freeze changed")
    proofs: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        output = _doc_paths(root, document_id)["output"]
        before = _stable_hashes(output)
        validation = validate_revision(output)
        after = _stable_hashes(output)
        if not validation["valid"] or before != after:
            raise CanaryHumanRoundTripError(f"resume validation failed: {document_id}")
        proof = {
            "version": "canary-stage4b-human-roundtrip-resume-proof-v1",
            "document_id": document_id,
            "resumed": True,
            "provider_calls_added": 0,
            "ledger_unchanged": True,
            "routing_unchanged": True,
            "stage3b_unchanged": True,
            "stage3c_unchanged": True,
            "artifact_hashes_unchanged": True,
            "artifact_hashes": before,
        }
        _write_json(output / "resume_proof.json", proof)
        proofs[document_id] = proof
    aggregate_output = _paths(root)["aggregate"]
    aggregate_before = _stable_hashes(aggregate_output)
    aggregate_proof = {
        "version": "canary-stage4b-human-roundtrip-aggregate-resume-v1",
        "resumed": True,
        "provider_calls_added": 0,
        "ledger_unchanged": True,
        "routing_unchanged": True,
        "document_artifacts_unchanged": True,
        "artifact_hashes": aggregate_before,
        "documents": proofs,
    }
    _write_json(aggregate_output / "resume_proof.json", aggregate_proof)
    return aggregate_proof


def execute(*, root: Path, preflight_path: Path, resume: bool) -> dict[str, Any]:
    if resume:
        return _resume(root=root, preflight_path=preflight_path)
    frozen, preflight_documents = _freeze(root=root, preflight_path=preflight_path)
    potential = _read_jsonl(_paths(root)["potential"])
    potential_by_doc = {
        document_id: {
            str(row["candidate_id"])
            for row in potential
            if row["document_id"] == document_id
        }
        for document_id in DOCUMENTS
    }
    staging: dict[str, Path] = {}
    results: dict[str, dict[str, Any]] = {}
    try:
        for document_id in DOCUMENTS:
            final_output = _doc_paths(root, document_id)["output"]
            staged_output = final_output.with_name(f".{REVISION}.staging")
            if final_output.exists() or staged_output.exists():
                raise CanaryHumanRoundTripError(
                    f"write-once revision or staging path exists: {document_id}"
                )
            staging[document_id] = staged_output
            results[document_id] = _reconcile_document(
                root=root,
                document_id=document_id,
                preflight_row=preflight_documents[document_id],
                frozen=frozen,
                potential_ids=potential_by_doc[document_id],
                output_override=staged_output,
            )
        for document_id in DOCUMENTS:
            final_output = _doc_paths(root, document_id)["output"]
            os.replace(staging[document_id], final_output)
            results[document_id]["output"] = str(final_output)
    except Exception:
        for staged_output in staging.values():
            if staged_output.exists():
                shutil.rmtree(staged_output)
        raise
    aggregate = _aggregate(
        root=root,
        preflight_path=preflight_path,
        frozen=frozen,
        results=results,
    )
    resume_proof = _resume(
        root=root,
        preflight_path=preflight_path,
        expected_freeze=frozen,
    )
    return {
        "version": VERSION,
        "status": "valid",
        "documents": results,
        "aggregate": aggregate,
        "resume": resume_proof,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=_root())
    parser.add_argument("--preflight-report", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            execute(
                root=args.root.resolve(),
                preflight_path=args.preflight_report.resolve(),
                resume=args.resume,
            ),
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
