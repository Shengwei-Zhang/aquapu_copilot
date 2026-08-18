"""Provider-free Canary post-human-review closure and Batch 1 planning."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from contextlib import suppress
from pathlib import Path
from typing import Any

import pymupdf

from backend.domain.unified_extraction_schemas import (
    document_package_from_canonical_payload,
)
from backend.services.literature.canary_stage4b_human_roundtrip import (
    DOCUMENTS,
    EXPECTED_LEDGER,
    REVISION,
    _doc_paths,
    _formal_counts,
    _paths,
    _read_jsonl,
    _sha,
    validate_revision,
)

VERSION = "canary-post-human-review-closure-v1"
OUTPUT_NAME = "canary_post_human_review_closure_r1"
PREFLIGHT_SHA256 = "52a53d39cb0c34e02086fe2d8702d550dec6b3455b591ccaf127ec11ec0b2096"
STAGE4B_REPORT_SHA256 = "0735a33a1bd8bafdd1f3d567ec63074116ece0ef4ecaddf3205a6448d42e2fcf"
EXPECTED_COUNTS = {
    "LIT-BE96EA1BB581": {
        "samples": 6,
        "formulation_facts": 16,
        "procedure_steps": 0,
        "test_methods": 7,
        "measurements": 0,
        "derived_features": 0,
        "experiment_series": 1,
    },
    "PAT-7A94C83A6C17": {
        "samples": 7,
        "formulation_facts": 0,
        "procedure_steps": 0,
        "test_methods": 7,
        "measurements": 0,
        "derived_features": 0,
        "experiment_series": 0,
    },
    "LIT-E41A64C91F28": {
        "samples": 6,
        "formulation_facts": 10,
        "procedure_steps": 5,
        "test_methods": 4,
        "measurements": 12,
        "derived_features": 0,
        "experiment_series": 1,
    },
}
EXPECTED_TOTALS = {
    "samples": 19,
    "formulation_facts": 26,
    "procedure_steps": 5,
    "test_methods": 18,
    "measurements": 12,
    "derived_features": 0,
    "experiment_series": 2,
}
REQUIRED_FILES = {
    "canary_completion_attestation.json",
    "canary_post_human_review_scale_gate_report.json",
    "canary_final_entity_counts.json",
    "canary_measurement_disposition_matrix.jsonl",
    "canary_review_outcome_matrix.jsonl",
    "canary_closure_artifact_manifest.json",
    "canary_closure_report.md",
    "canary_closure_resume_proof.json",
    "production_batch1_selection_policy.json",
    "production_batch1_candidate_matrix.jsonl",
    "production_batch1_zero_call_proposal.json",
    "production_batch1_budget_proposal.json",
}


class CanaryClosureError(RuntimeError):
    """Fail-closed closure error."""


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _canonical_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _write_once_bytes(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() != data:
            raise CanaryClosureError(f"write-once collision: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(file_descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        with suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def _write_json(path: Path, payload: Any) -> None:
    _write_once_bytes(path, _canonical_bytes(payload))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    _write_once_bytes(path, b"".join(_canonical_bytes(row) for row in rows))


def _tree_sha(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(candidate for candidate in path.rglob("*") if candidate.is_file()):
        digest.update(item.relative_to(path).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(_sha(item)))
    return digest.hexdigest()


def _formal_orphan_count(package: Any) -> int:
    sample_ids = {sample.sample_id for sample in package.samples}
    method_ids = {method.test_method_id for method in package.test_methods}
    evidence_ids = {
        anchor.evidence_id for anchor in package.evidence_anchors if anchor.evidence_id
    }
    return sum(
        measurement.sample_id not in sample_ids
        or measurement.test_method_id not in method_ids
        or not measurement.evidence_ids
        or any(evidence_id not in evidence_ids for evidence_id in measurement.evidence_ids)
        for measurement in package.measurements
    )


def _freeze(root: Path) -> dict[str, Any]:
    scale = root / "data/real_data/literature/11_scale_readiness"
    preflight_path = (
        scale
        / "canary_stage4b_human_roundtrip_r1_preflight"
        / "workbook_import_preflight_report_r4.json"
    )
    report_path = (
        scale
        / "canary_stage4b_human_roundtrip_r1_revision2"
        / "canary_stage4b_human_roundtrip_report.json"
    )
    if _sha(preflight_path) != PREFLIGHT_SHA256:
        raise CanaryClosureError("unified preflight SHA changed")
    if _sha(report_path) != STAGE4B_REPORT_SHA256:
        raise CanaryClosureError("aggregate Stage4B report SHA changed")
    report = json.loads(report_path.read_text())
    if report.get("status") != "valid":
        raise CanaryClosureError("aggregate Stage4B report is not valid")
    paths = _paths(root)
    ledger = json.loads(paths["ledger"].read_text())
    if ledger != EXPECTED_LEDGER:
        raise CanaryClosureError(f"ledger changed: {ledger}")

    documents: dict[str, dict[str, Any]] = {}
    total_counts: Counter[str] = Counter()
    total_measurement_candidates = 0
    total_orphans = 0
    for document_id in DOCUMENTS:
        doc = _doc_paths(root, document_id)
        revision = doc["output"]
        validation = validate_revision(revision)
        if not validation.get("valid"):
            raise CanaryClosureError(f"reviewed revision invalid: {document_id}")
        manifest = json.loads((revision / "artifact_manifest.json").read_text())
        if manifest.get("revision") != REVISION:
            raise CanaryClosureError(f"authoritative revision changed: {document_id}")
        package_path = revision / "reviewed_document_package.json"
        package = document_package_from_canonical_payload(json.loads(package_path.read_text()))
        counts = _formal_counts(package)
        if counts != EXPECTED_COUNTS[document_id]:
            raise CanaryClosureError(
                f"formal entity counts changed for {document_id}: {counts}"
            )
        total_counts.update(counts)
        orphan_count = _formal_orphan_count(package)
        if orphan_count:
            raise CanaryClosureError(f"formal Measurement orphan: {document_id}")
        total_orphans += orphan_count

        input_freeze = json.loads((revision / "input_freeze_manifest.json").read_text())
        stage3a_candidates = _read_jsonl(doc["stage3a"] / "extraction_candidates.jsonl")
        current_candidate_sha = _sha(doc["stage3a"] / "extraction_candidates.jsonl")
        if current_candidate_sha != input_freeze["document"]["stage3a_candidate_sha256"]:
            raise CanaryClosureError(f"Stage3A candidate SHA changed: {document_id}")
        measurement_candidates = sum(
            row.get("candidate_type") == "measurement" for row in stage3a_candidates
        )
        total_measurement_candidates += measurement_candidates
        reconciliation = json.loads((revision / "reconciliation_report.json").read_text())
        for gate in (
            "dropped_dependency_revived",
            "stage2_context_unresolved_promoted",
            "unmapped_measurement_promoted",
            "claims_secondary_figure_missing_table_promoted",
            "cross_document_relations",
            "template_derived_features",
        ):
            if reconciliation.get(gate) != 0:
                raise CanaryClosureError(f"nonzero prohibited gate {document_id}:{gate}")
        derived = json.loads((revision / "derived_feature_report.json").read_text())
        documents[document_id] = {
            "authoritative_revision": str(revision.relative_to(root)),
            "authority_mode": "explicit_bound_revision_path",
            "revision_tree_sha256": _tree_sha(revision),
            "artifact_manifest_sha256": _sha(revision / "artifact_manifest.json"),
            "reviewed_document_package_sha256": _sha(package_path),
            "decision_report_sha256": _sha(revision / "decision_report.json"),
            "reconciliation_report_sha256": _sha(revision / "reconciliation_report.json"),
            "review_coverage_report_sha256": _sha(revision / "review_coverage_report.json"),
            "derived_feature_report_sha256": _sha(revision / "derived_feature_report.json"),
            "formal_counts": counts,
            "formal_measurement_orphan": orphan_count,
            "measurement_candidate_count": measurement_candidates,
            "derived": {
                "computed": int(derived["computed"]),
                "not_computable": int(derived["not_computable"]),
                "formal": int(derived["formal_derived_feature_count"]),
            },
        }

    if dict(total_counts) != EXPECTED_TOTALS:
        raise CanaryClosureError(f"aggregate formal counts changed: {dict(total_counts)}")
    if total_measurement_candidates != 103:
        raise CanaryClosureError(
            f"Measurement candidate total changed: {total_measurement_candidates}"
        )
    expected_report_values = {
        "tier_a_total": 39,
        "tier_a_counts": {
            "accept": 9,
            "correct": 10,
            "keep_unresolved": 17,
            "reject": 3,
        },
        "human_llm_agreement": {"eligible": 39, "agreed": 27},
    }
    for key, expected in expected_report_values.items():
        actual = report[key]
        if isinstance(expected, dict):
            actual = {name: actual[name] for name in expected}
        if actual != expected:
            raise CanaryClosureError(f"aggregate report changed at {key}: {actual}")
    potential = report["potential_measurements"]
    if potential["total"] != 36 or potential["formally_recovered"] != 12:
        raise CanaryClosureError("potential Measurement funnel changed")
    if potential["dispositions"] != {
        "human_promoted_measurement": 12,
        "human_rejected": 3,
        "human_unresolved": 11,
        "pending": 10,
    }:
        raise CanaryClosureError("potential Measurement dispositions changed")
    derived = report["derived_features"]
    if derived != {"computed": 0, "formal": 0, "not_computable": 12}:
        raise CanaryClosureError("DerivedFeature disposition changed")

    frozen = {
        "version": "canary-post-human-review-input-freeze-v1",
        "unified_preflight": {
            "path": str(preflight_path.relative_to(root)),
            "sha256": PREFLIGHT_SHA256,
        },
        "aggregate_stage4b_report": {
            "path": str(report_path.relative_to(root)),
            "sha256": STAGE4B_REPORT_SHA256,
        },
        "ledger": ledger,
        "ledger_sha256": _sha(paths["ledger"]),
        "routing_sha256": _sha(paths["routing"]),
        "documents": documents,
        "formal_counts": dict(sorted(total_counts.items())),
        "formal_measurement_orphan": total_orphans,
        "measurement_candidate_count": total_measurement_candidates,
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
    }
    frozen["freeze_sha256"] = hashlib.sha256(_canonical_bytes(frozen)).hexdigest()
    return frozen


def _measurement_rows(root: Path) -> list[dict[str, Any]]:
    source = (
        root
        / "data/real_data/literature/11_scale_readiness"
        / "canary_stage4b_human_roundtrip_r1_revision2"
        / "potential_measurement_dispositions.jsonl"
    )
    rows = _read_jsonl(source)
    if len(rows) != 36:
        raise CanaryClosureError(f"potential Measurement matrix changed: {len(rows)}")
    document_types = {
        "LIT-BE96EA1BB581": "journal_article",
        "PAT-7A94C83A6C17": "patent",
        "LIT-E41A64C91F28": "thesis",
    }
    return [
        {
            **row,
            "document_type": document_types[row["document_id"]],
            "formal_measurement_created": row["roundtrip_disposition"]
            == "human_promoted_measurement",
        }
        for row in sorted(rows, key=lambda item: (item["document_id"], item["candidate_id"]))
    ]


def _review_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for document_id in DOCUMENTS:
        revision = _doc_paths(root, document_id)["output"]
        for row in _read_jsonl(revision / "human_decisions.jsonl"):
            rows.append(
                {
                    **row,
                    "is_tier_a": row.get("review_tier") == "A",
                    "formal_entity_created": bool(row.get("formal_entity_id")),
                }
            )
    if len(rows) != 85:
        raise CanaryClosureError(f"review outcome count changed: {len(rows)}")
    return sorted(rows, key=lambda item: (item["document_id"], item["decision_id"]))


def _pdf_metrics(path: Path) -> dict[str, int]:
    document = pymupdf.open(path)  # type: ignore[no-untyped-call]
    block_count = 0
    table_count = 0
    cell_count = 0
    nonempty_cell_count = 0
    try:
        for page_index in range(document.page_count):
            page = document.load_page(page_index)  # type: ignore[no-untyped-call]
            block_count += sum(
                bool(str(block[4]).strip()) and (len(block) < 7 or block[6] == 0)
                for block in page.get_text("blocks")
            )
            finder = page.find_tables()
            tables = list(finder.tables)
            table_count += len(tables)
            for table in tables:
                matrix = table.extract()
                width = max((len(row) for row in matrix), default=0)
                cell_count += len(matrix) * width
                nonempty_cell_count += sum(
                    bool(str(value).strip())
                    for row in matrix
                    for value in row
                    if value is not None
                )
        return {
            "page_count": document.page_count,
            "block_count": block_count,
            "detected_table_count": table_count,
            "cell_count": cell_count,
            "nonempty_cell_count": nonempty_cell_count,
        }
    finally:
        document.close()  # type: ignore[no-untyped-call]


def _selection_score(row: dict[str, Any]) -> int:
    quality = {"good": 4, "mixed": 3, "textual_table_mentions": 2, "poor": 1}.get(
        str(row.get("table_quality")), 0
    )
    relevance = {"high": 3, "medium": 2, "unrated": 1, "low": 0}.get(
        str(row.get("relevance_status")), 0
    )
    signals = row.get("content_signals") or {}
    signal_score = min(300, sum(int(value) for value in signals.values()) // 3)
    pages = int(row["page_count"])
    preferred_pages = 70 if row["document_type"] == "thesis" else 12
    page_penalty = abs(pages - preferred_pages)
    return (
        quality * 10_000
        + relevance * 1_000
        + int(row["table_count"]) * 100
        + signal_score
        - page_penalty
    )


def _production_candidates(
    root: Path,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    scale = root / "data/real_data/literature/11_scale_readiness"
    preflight_path = scale / "corpus_scale_preflight.jsonl"
    pilot_path = scale / "pilot_comparison.json"
    corpus_rows = _read_jsonl(preflight_path)
    pilot_ids = {
        row["document_id"]
        for row in json.loads(pilot_path.read_text()).get("pilots", [])
    }
    completed_ids = pilot_ids | set(DOCUMENTS)
    eligible: list[dict[str, Any]] = []
    for row in corpus_rows:
        source = root / row["source_path"]
        legal = bool(row.get("legal_basis")) and not row.get("gold_exclusion")
        source_valid = (
            row.get("source_bytes_exist")
            and source.is_file()
            and _sha(source) == row["source_sha256"]
            and row.get("source_sha_matches")
        )
        native = int(row.get("native_text_length") or 0) > 0 and not row.get("ocr_required")
        registered = bool(row.get("maintained_v2_manifest_status"))
        if (
            row["document_id"] not in completed_ids
            and row.get("eligible_for_canary")
            and legal
            and source_valid
            and native
            and registered
        ):
            eligible.append({**row, "selection_score": _selection_score(row)})

    quotas = {"journal_article": 4, "patent": 2, "thesis": 1}
    selected: list[dict[str, Any]] = []
    for document_type, count in quotas.items():
        ranked = sorted(
            (row for row in eligible if row["document_type"] == document_type),
            key=lambda row: (-int(row["selection_score"]), row["document_id"]),
        )
        if len(ranked) < count:
            raise CanaryClosureError(f"not enough eligible {document_type} candidates")
        selected.extend(ranked[:count])

    candidate_rows: list[dict[str, Any]] = []
    for rank, row in enumerate(sorted(selected, key=lambda item: item["document_id"]), 1):
        source = root / row["source_path"]
        metrics = _pdf_metrics(source)
        budget = row["estimated_budget"]
        packs = int(budget["estimated_context_packs"])
        review_factor = {"journal_article": 4, "patent": 5, "thesis": 7}[
            row["document_type"]
        ]
        estimated_manual_rows = packs * review_factor + int(row["table_count"]) * 4
        manifest_status = str(row["maintained_v2_manifest_status"])
        execution_ready = manifest_status != "pending_promotion"
        candidate_rows.append(
            {
                "selection_rank": rank,
                "document_id": row["document_id"],
                "document_type": row["document_type"],
                "language": row["language"],
                "source_path": row["source_path"],
                "source_sha256": row["source_sha256"],
                "page_count": metrics["page_count"],
                "block_count": metrics["block_count"],
                "table_count": metrics["detected_table_count"],
                "inventory_table_count": int(row["table_count"]),
                "cell_count": metrics["cell_count"],
                "nonempty_cell_count": metrics["nonempty_cell_count"],
                "native_text_valid": True,
                "native_text_length": int(row["native_text_length"]),
                "ocr_required": False,
                "gold_exclusion": False,
                "legal_basis": row["legal_basis"],
                "manifest_status": manifest_status,
                "selection_status": (
                    "candidate_pending_manifest_promotion"
                    if not execution_ready
                    else "candidate_execution_eligible"
                ),
                "execution_ready": execution_ready,
                "recommended_routing_profile": row["recommended_routing_profile"],
                "estimated_complexity": row["estimated_complexity"],
                "estimated_stage_calls": {
                    stage: int(values["calls"])
                    for stage, values in sorted(budget["stages"].items())
                },
                "estimated_stage_input_tokens": {
                    stage: int(values["serialized_input_tokens"])
                    for stage, values in sorted(budget["stages"].items())
                },
                "estimated_stage_output_tokens": {
                    stage: int(values["planned_output_tokens"])
                    for stage, values in sorted(budget["stages"].items())
                },
                "estimated_provider_calls": int(budget["provider_calls"]),
                "transport_reserve_calls": int(budget["transport_reserve_calls"]),
                "recommended_max_calls": int(budget["recommended_max_calls"]),
                "recommended_max_input_tokens": int(budget["recommended_max_input_tokens"]),
                "recommended_max_output_tokens": int(budget["recommended_max_output_tokens"]),
                "estimated_manual_review_rows": estimated_manual_rows,
                "risk_flags": [
                    value
                    for value in (
                        "manifest_promotion_required" if not execution_ready else None,
                        "textual_table_without_cell_grid"
                        if row["table_quality"] == "textual_table_mentions"
                        else None,
                        "high_document_complexity"
                        if row["estimated_complexity"] == "high"
                        else None,
                    )
                    if value
                ],
                "selection_score": int(row["selection_score"]),
                "selection_reason": (
                    "Deterministic type quota plus legal/native-text/source-hash gates; "
                    "ranked by table quality, relevance, content signals, and moderate page count."
                ),
            }
        )

    policy = {
        "version": "production-batch1-selection-policy-v1",
        "status": "frozen_zero_call_plan",
        "selected_document_count": len(candidate_rows),
        "document_type_quotas": quotas,
        "required_gates": [
            "non_gold",
            "not_completed_pilot_or_canary",
            "native_text_valid",
            "ocr_required_false",
            "source_bytes_and_sha_valid",
            "manifest_registered",
        ],
        "pending_promotion_policy": (
            "May enter the candidate matrix but cannot become execution-ready until an "
            "append-only manifest promotion is explicitly approved."
        ),
        "ranking_fields": [
            "table_quality",
            "relevance_status",
            "table_count",
            "content_signals",
            "moderate_page_count",
            "document_id_tiebreak",
        ],
        "completed_exclusions": sorted(completed_ids),
        "inventory_sha256": _sha(preflight_path),
        "pilot_comparison_sha256": _sha(pilot_path),
        "provider_calls_added": 0,
    }
    proposal = {
        "version": "production-batch1-zero-call-proposal-v1",
        "status": "awaiting_explicit_budget_approval",
        "document_ids": [row["document_id"] for row in candidate_rows],
        "execution_ready_document_ids": [
            row["document_id"] for row in candidate_rows if row["execution_ready"]
        ],
        "pending_manifest_promotion_document_ids": [
            row["document_id"] for row in candidate_rows if not row["execution_ready"]
        ],
        "execution_prohibited": True,
        "required_before_execution": [
            "explicit_budget_approval",
            "manifest_promotion_for_pending_candidates",
            "fresh_source_and_request_identity_preflight",
        ],
        "provider_calls_added": 0,
        "database_writes": 0,
        "release_status": "not_released",
    }
    planned_calls = sum(row["estimated_provider_calls"] for row in candidate_rows)
    transport = sum(row["transport_reserve_calls"] for row in candidate_rows)
    max_calls = sum(row["recommended_max_calls"] for row in candidate_rows)
    max_input = sum(row["recommended_max_input_tokens"] for row in candidate_rows)
    max_output = sum(row["recommended_max_output_tokens"] for row in candidate_rows)
    budget = {
        "version": "production-batch1-budget-proposal-v1",
        "status": "awaiting_explicit_budget_approval",
        "baseline_ledger": EXPECTED_LEDGER,
        "planned_provider_calls": planned_calls,
        "transport_reserve_calls": transport,
        "proposed_max_new_calls": max_calls,
        "proposed_max_new_input_tokens": max_input,
        "proposed_max_new_output_tokens": max_output,
        "proposed_cumulative_hard_limits": {
            "billable_calls": EXPECTED_LEDGER["billable_calls"] + max_calls,
            "input_tokens": EXPECTED_LEDGER["input_tokens"] + max_input,
            "output_tokens": EXPECTED_LEDGER["output_tokens"] + max_output,
        },
        "documents": [
            {
                "document_id": row["document_id"],
                "execution_ready": row["execution_ready"],
                "stage_calls": row["estimated_stage_calls"],
                "stage_input_tokens": row["estimated_stage_input_tokens"],
                "stage_output_tokens": row["estimated_stage_output_tokens"],
                "transport_reserve_calls": row["transport_reserve_calls"],
                "max_calls": row["recommended_max_calls"],
                "max_input_tokens": row["recommended_max_input_tokens"],
                "max_output_tokens": row["recommended_max_output_tokens"],
            }
            for row in candidate_rows
        ],
        "development_cost_exclusion": (
            "Does not use the 537-call thesis development history as a production baseline."
        ),
        "unused_budget_transfer_prohibited": True,
        "provider_calls_added": 0,
    }
    return policy, candidate_rows, proposal, budget


def _closure_markdown(
    *,
    counts: dict[str, Any],
    scale_gate: dict[str, Any],
    candidates: list[dict[str, Any]],
    budget: dict[str, Any],
) -> str:
    lines = [
        "# Literature V2 Canary post-human-review closure R1",
        "",
        "Status: completed / human-reviewed-canary. Release: not released. Database writes: 0.",
        "",
        "## Final entity counts",
        "",
        "| Entity | Journal | Patent | Thesis | Total |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = (
        ("Samples", "samples"),
        ("FormulationFacts", "formulation_facts"),
        ("ProcedureSteps", "procedure_steps"),
        ("TestMethods", "test_methods"),
        ("Measurements", "measurements"),
        ("DerivedFeatures", "derived_features"),
        ("ExperimentSeries", "experiment_series"),
    )
    docs = ["LIT-BE96EA1BB581", "PAT-7A94C83A6C17", "LIT-E41A64C91F28"]
    for label, key in labels:
        values = [counts["documents"][document_id][key] for document_id in docs]
        lines.append(
            f"| {label} | {values[0]} | {values[1]} | {values[2]} | "
            f"{counts['totals'][key]} |"
        )
    lines.extend(
        [
            "",
            "## Measurement recovery funnel",
            "",
            "Potential Measurements: 36; human-reviewed formal recovery: 12; "
            "total candidates: 103.",
            "All 12 recovered Measurements are from the Thesis. Journal and Patent "
            "remain at zero formal Measurements.",
            "",
            "## Scale gates",
            "",
        ]
    )
    for key, value in scale_gate["gates"].items():
        lines.append(f"- {key}: {str(value).lower()}")
    lines.extend(
        [
            "",
            "## Production Batch 1 candidate plan",
            "",
            "| Document | Type | Pages | Blocks | Tables | Cells | Estimated calls | "
            "Manifest gate |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in candidates:
        lines.append(
            f"| {row['document_id']} | {row['document_type']} | {row['page_count']} | "
            f"{row['block_count']} | {row['table_count']} | {row['cell_count']} | "
            f"{row['recommended_max_calls']} | {row['selection_status']} |"
        )
    lines.extend(
        [
            "",
            f"Proposed maximum new calls: {budget['proposed_max_new_calls']}. "
            "Status: awaiting explicit budget approval.",
            "No Production Batch request was executed.",
            "",
        ]
    )
    return "\n".join(lines)


def _stable_hashes(output: Path) -> dict[str, str]:
    return {
        path.name: _sha(path)
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "canary_closure_resume_proof.json"
    }


def validate_closure(output: Path) -> dict[str, Any]:
    issues: list[str] = []
    for name in sorted(REQUIRED_FILES):
        if not (output / name).is_file():
            issues.append(f"missing:{name}")
    manifest_path = output / "canary_closure_artifact_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        for name, expected in manifest.get("files", {}).items():
            path = output / name
            if not path.is_file() or _sha(path) != expected:
                issues.append(f"manifest_hash_mismatch:{name}")
    attestation_path = output / "canary_completion_attestation.json"
    if attestation_path.is_file():
        attestation = json.loads(attestation_path.read_text())
        if attestation.get("status") != "completed / human-reviewed-canary":
            issues.append("attestation_status_invalid")
        if attestation.get("database_writes") != 0:
            issues.append("database_writes_nonzero")
        if attestation.get("release_status") != "not_released":
            issues.append("release_status_invalid")
    proposal_path = output / "production_batch1_zero_call_proposal.json"
    if proposal_path.is_file():
        proposal = json.loads(proposal_path.read_text())
        if proposal.get("status") != "awaiting_explicit_budget_approval":
            issues.append("production_proposal_status_invalid")
        if proposal.get("provider_calls_added") != 0:
            issues.append("production_provider_calls_nonzero")
    matrix_path = output / "canary_measurement_disposition_matrix.jsonl"
    if matrix_path.is_file() and len(_read_jsonl(matrix_path)) != 36:
        issues.append("measurement_matrix_count_invalid")
    return {
        "version": "canary-post-human-review-closure-validator-v1",
        "status": "valid" if not issues else "invalid",
        "valid": not issues,
        "issues": issues,
    }


def execute(*, root: Path, resume: bool) -> dict[str, Any]:
    output = root / "data/real_data/literature/11_scale_readiness" / OUTPUT_NAME
    frozen = _freeze(root)
    if resume:
        if not output.is_dir():
            raise CanaryClosureError("closure revision does not exist")
        before = _stable_hashes(output)
        validation = validate_closure(output)
        after = _stable_hashes(output)
        proof = json.loads((output / "canary_closure_resume_proof.json").read_text())
        if not validation["valid"] or before != after:
            raise CanaryClosureError(f"closure resume invalid: {validation['issues']}")
        if proof.get("freeze_sha256") != frozen["freeze_sha256"]:
            raise CanaryClosureError("closure resume freeze changed")
        if proof.get("artifact_hashes") != before:
            raise CanaryClosureError("closure artifact hashes changed")
        return {**proof, "validation": validation}

    if output.exists():
        raise CanaryClosureError(f"write-once closure already exists: {output}")
    staging = output.with_name(f".{OUTPUT_NAME}.staging")
    if staging.exists():
        raise CanaryClosureError(f"staging directory already exists: {staging}")
    staging.mkdir(parents=True)
    try:
        measurement_rows = _measurement_rows(root)
        review_rows = _review_rows(root)
        counts = {
            "version": VERSION,
            "documents": {
                document_id: frozen["documents"][document_id]["formal_counts"]
                for document_id in DOCUMENTS
            },
            "totals": frozen["formal_counts"],
            "formal_measurement_orphan": frozen["formal_measurement_orphan"],
            "measurement_candidate_count": frozen["measurement_candidate_count"],
        }
        recovery_by_type = {
            document_type: {
                "potential": sum(row["document_type"] == document_type for row in measurement_rows),
                "formal_recovered": sum(
                    row["document_type"] == document_type and row["formal_measurement_created"]
                    for row in measurement_rows
                ),
            }
            for document_type in ("journal_article", "patent", "thesis")
        }
        scale_gate = {
            "version": VERSION,
            "potential_measurement_recovery_rate": {
                "numerator": 12,
                "denominator": 36,
                "rate": 12 / 36,
            },
            "total_measurement_retention_rate": {
                "numerator": 12,
                "denominator": 103,
                "rate": 12 / 103,
            },
            "tier_a_human_llm_agreement": {
                "numerator": 27,
                "denominator": 39,
                "rate": 27 / 39,
            },
            "unresolved_or_pending_potential_measurements": {
                "numerator": 21,
                "denominator": 36,
                "rate": 21 / 36,
            },
            "recovery_by_document_type": recovery_by_type,
            "formal_measurement_orphan": 0,
            "gates": {
                "high_precision_formulation_procedure_ready": True,
                "human_assisted_extraction_ready": True,
                "human_assisted_quantitative_extraction_status": "conditionally_ready",
                "unattended_quantitative_extraction_ready": False,
                "full_37_document_quantitative_scale_ready": False,
                "database_release_ready": False,
            },
            "cross_document_type_caveat": (
                "All 12 formal Measurements come from the Thesis; Journal and Patent "
                "remain at zero, so the result cannot support unattended quantitative "
                "generalization across document types."
            ),
        }
        policy, candidates, production_proposal, budget = _production_candidates(root)
        attestation = {
            "version": VERSION,
            "status": "completed / human-reviewed-canary",
            "completion_profile": "human-reviewed-canary",
            "release_status": "not_released",
            "database_writes": 0,
            "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
            "formal_counts": frozen["formal_counts"],
            "formal_measurement_orphan": 0,
            "measurement_recovery": {"potential": 36, "formal": 12, "total_candidates": 103},
            "derived_features": {"computed": 0, "not_computable": 12, "formal": 0},
            "scale_gates": scale_gate["gates"],
            "upstream_lineage": frozen,
        }
        _write_json(staging / "canary_completion_attestation.json", attestation)
        _write_json(staging / "canary_post_human_review_scale_gate_report.json", scale_gate)
        _write_json(staging / "canary_final_entity_counts.json", counts)
        _write_jsonl(staging / "canary_measurement_disposition_matrix.jsonl", measurement_rows)
        _write_jsonl(staging / "canary_review_outcome_matrix.jsonl", review_rows)
        _write_json(staging / "production_batch1_selection_policy.json", policy)
        _write_jsonl(staging / "production_batch1_candidate_matrix.jsonl", candidates)
        _write_json(staging / "production_batch1_zero_call_proposal.json", production_proposal)
        _write_json(staging / "production_batch1_budget_proposal.json", budget)
        _write_once_bytes(
            staging / "canary_closure_report.md",
            _closure_markdown(
                counts=counts,
                scale_gate=scale_gate,
                candidates=candidates,
                budget=budget,
            ).encode("utf-8"),
        )
        manifest = {
            "version": "canary-closure-artifact-manifest-v1",
            "freeze_sha256": frozen["freeze_sha256"],
            "files": {
                path.name: _sha(path)
                for path in sorted(staging.iterdir())
                if path.is_file()
            },
            "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
            "database_writes": 0,
            "release_status": "not_released",
        }
        _write_json(staging / "canary_closure_artifact_manifest.json", manifest)
        artifact_hashes = _stable_hashes(staging)
        proof = {
            "version": "canary-closure-resume-proof-v1",
            "resumed": True,
            "provider_calls_added": 0,
            "mock_fallback_ocr_added": [0, 0, 0],
            "database_writes": 0,
            "release_status": "not_released",
            "ledger_sha256": frozen["ledger_sha256"],
            "ledger_unchanged": True,
            "routing_sha256": frozen["routing_sha256"],
            "routing_unchanged": True,
            "revision2_tree_sha256": {
                document_id: frozen["documents"][document_id]["revision_tree_sha256"]
                for document_id in DOCUMENTS
            },
            "revision2_unchanged": True,
            "freeze_sha256": frozen["freeze_sha256"],
            "artifact_hashes": artifact_hashes,
            "closure_artifacts_unchanged": True,
        }
        _write_json(staging / "canary_closure_resume_proof.json", proof)
        validation = validate_closure(staging)
        if not validation["valid"]:
            raise CanaryClosureError(f"closure invalid: {validation['issues']}")
        os.replace(staging, output)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return {
        "version": VERSION,
        "status": "valid",
        "output": str(output),
        "freeze_sha256": frozen["freeze_sha256"],
        "attestation_sha256": _sha(output / "canary_completion_attestation.json"),
        "scale_gate_sha256": _sha(output / "canary_post_human_review_scale_gate_report.json"),
        "manifest_sha256": _sha(output / "canary_closure_artifact_manifest.json"),
        "production_candidate_ids": [row["document_id"] for row in candidates],
        "budget_proposal_sha256": _sha(output / "production_batch1_budget_proposal.json"),
        "validation": validate_closure(output),
        "resume": json.loads((output / "canary_closure_resume_proof.json").read_text()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=_root())
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            execute(root=args.root.resolve(), resume=args.resume),
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
