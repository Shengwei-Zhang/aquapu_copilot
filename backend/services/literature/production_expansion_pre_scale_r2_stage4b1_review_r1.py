"""Suggestion-only Stage 4B-1 review for the pre-scale R2 expansion set.

The implementation reuses the hardened Stage 4B-1 executor while binding it
to the six active pre-scale Stage 3B/3C/4A revisions.  Only Measurement
dependencies with an existing canonical Sample option are sent to DeepSeek.
All provider output remains advisory and human-review columns stay immutable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.services.literature import (
    production_expansion_r2_stage4b1_review_r1 as implementation,
)
from backend.services.literature.production_batch1_wave1_lit839_stage3b_deterministic_r1 import (
    _tree_hash,
)
from backend.services.literature.production_expansion_pre_scale_r2_stage4a_r1 import (
    DELIVERY_DIRECTORY as STAGE4A_DELIVERY_DIRECTORY,
)
from backend.services.literature.production_expansion_pre_scale_r2_stage4a_r1 import (
    DOCUMENTS,
    STAGE3B_REVISION,
    STAGE3C_REVISION,
)
from backend.services.literature.production_expansion_pre_scale_r2_stage4a_r1 import (
    VERSION as STAGE4A_REVISION,
)
from backend.services.literature.production_expansion_pre_scale_r2_stage4a_r1 import (
    _preflight as stage4a_preflight,
)
from backend.services.literature.stage3c_pipeline import validate_stage3c_artifact_set

VERSION = "production-expansion-pre-scale-r2-stage4b1-high-impact-review-r1"
PROMPT_VERSION = "production-expansion-pre-scale-r2-high-impact-review-v1"
SCHEMA_VERSION = "production-expansion-pre-scale-r2-high-impact-review-schema-v1"
VALIDATOR_VERSION = "production-expansion-pre-scale-r2-high-impact-review-validator-v1"
PLAN_REL = (
    "data/real_data/literature/11_scale_readiness/production-expansion-pre-scale-r2/"
    "stage3b-zero-call-plan-r1"
)
STAGE3B_RUN_REL = (
    "data/real_data/literature/11_scale_readiness/production-expansion-pre-scale-r2/"
    "stage3b-execution-r1"
)
OUTPUT_REL = (
    "data/real_data/literature/11_scale_readiness/"
    "production-expansion-pre-scale-r2-stage4b1-high-impact-review-r1"
)
DELIVERY_DIRECTORY = (
    "outputs/019f89bd-a2bb-77b2-95fe-eb10d43f6327/"
    "production-expansion-pre-scale-r2-stage4b1-high-impact-review-r1"
)
BASELINE = {
    "billable_calls": 163,
    "input_tokens": 1_307_717,
    "output_tokens": 267_862,
}
HARD_LIMITS = {
    "billable_calls": 175,
    "input_tokens": 1_800_000,
    "output_tokens": 400_000,
}
ELIGIBLE_MEASUREMENT_DISPOSITIONS = {
    "sample_link_required",
    "method_link_required",
    "both_links_required",
}


class PreScaleStage4B1Error(RuntimeError):
    """A frozen input or suggestion-only review gate failed."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise PreScaleStage4B1Error(f"expected JSON object: {path}")
    return cast(dict[str, Any], value)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _paths(settings: Settings) -> dict[str, Path]:
    output = settings.project_root / OUTPUT_REL
    stage3b_run = settings.project_root / STAGE3B_RUN_REL
    return {
        "output": output,
        "plan": settings.project_root / PLAN_REL,
        "stage3b_run": stage3b_run,
        "stage3a_run": settings.project_root / PLAN_REL,
        "ledger": stage3b_run / "stage3b_aggregate_ledger.json",
        "routing": output / "routing/routing_usage.csv",
        "run_lock": output / "run.lock",
        "stage3a_docs": settings.literature_v2_stage3a_root / "real",
        "stage3b_docs": settings.literature_v2_stage3b_root / "real",
        "stage3c_docs": settings.literature_v2_stage3c_root / "real",
        "stage4a_docs": settings.literature_v2_stage4a_root / "real",
        "delivery": settings.project_root / STAGE4A_DELIVERY_DIRECTORY,
    }


def _verify_inputs(
    settings: Settings,
    paths: dict[str, Path],
    *,
    allow_checkpoint_ledger_growth: bool = False,
) -> dict[str, Any]:
    frozen_path = paths["output"] / "stage4b1_input_freeze_manifest.json"
    frozen_existing = _json(frozen_path) if frozen_path.is_file() else None
    ledger = cast(
        dict[str, int], _json(paths["ledger"]).get("cumulative_usage")
    )
    if not allow_checkpoint_ledger_growth and ledger != BASELINE:
        raise PreScaleStage4B1Error(f"ledger changed: {ledger}")
    if allow_checkpoint_ledger_growth:
        checkpoint = _json(paths["output"] / "execution_checkpoint.json")
        if ledger != checkpoint.get("ledger_after"):
            raise PreScaleStage4B1Error("ledger does not match Stage4B-1 checkpoint")
        if any(int(ledger[key]) > HARD_LIMITS[key] for key in HARD_LIMITS):
            raise PreScaleStage4B1Error("Stage4B-1 hard budget exceeded")
    if paths["run_lock"].exists():
        raise PreScaleStage4B1Error("Stage4B-1 run.lock exists")

    stage4a_preflight_sha = (
        str(frozen_existing["stage4a_preflight_sha256"])
        if allow_checkpoint_ledger_growth and frozen_existing is not None
        else canonical_request_payload_hash(stage4a_preflight(settings))
    )
    documents: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        stage3b_active = (
            paths["stage3b_docs"]
            / document_id
            / "revisions"
            / STAGE3B_REVISION
            / "active_artifacts"
        )
        stage3c_active = (
            paths["stage3c_docs"]
            / document_id
            / "revisions"
            / STAGE3C_REVISION
            / "active_artifacts"
        )
        stage4a_active = (
            paths["stage4a_docs"]
            / document_id
            / "revisions"
            / STAGE4A_REVISION
            / "active_artifacts"
        )
        if not validate_stage3c_artifact_set(stage3c_active).get("valid"):
            raise PreScaleStage4B1Error(f"{document_id}: Stage3C invalid")
        validation = _json(stage4a_active / "workbook_validation.json")
        workbook = stage4a_active / "review_workbook.xlsx"
        delivery = paths["delivery"] / f"{document_id}_stage4a_review.xlsx"
        recorded = validation.get("workbook_sha256") or (
            validation.get("workbook_manifest") or {}
        ).get("workbook_sha256")
        if not validation.get("valid") or (recorded and recorded != _sha(workbook)):
            raise PreScaleStage4B1Error(f"{document_id}: Stage4A invalid")
        if _sha(delivery) != _sha(workbook):
            raise PreScaleStage4B1Error(f"{document_id}: delivery workbook changed")
        documents[document_id] = {
            "stage3b_artifact_set_sha256": _tree_hash(stage3b_active),
            "stage3c_artifact_set_sha256": _tree_hash(stage3c_active),
            "stage4a_artifact_set_sha256": _tree_hash(stage4a_active),
            "source_workbook": str(delivery),
            "source_workbook_sha256": _sha(delivery),
            "stage4a_workbook_validation_sha256": _sha(
                stage4a_active / "workbook_validation.json"
            ),
        }

    relation_results = sorted((paths["stage3b_run"] / "relation_results").glob("*.json"))
    if len(relation_results) != 34:
        raise PreScaleStage4B1Error("Stage3B relation result count changed")
    manifest = {
        "version": f"{VERSION}-input-freeze-v1",
        "stage4a_preflight_sha256": stage4a_preflight_sha,
        "documents": documents,
        "relation_packs_sha256": _sha(paths["plan"] / "stage3b_relation_packs.jsonl"),
        "measurement_matrix_sha256": _sha(
            paths["plan"] / "stage3b_measurement_linkage_matrix.jsonl"
        ),
        "relation_results_sha256": canonical_request_payload_hash(
            [{"path": path.name, "sha256": _sha(path)} for path in relation_results]
        ),
        "stage3b_report_sha256": _sha(
            paths["stage3b_run"] / "canary_stage3b_execution_report.json"
        ),
        "stage3b_checkpoint_sha256": _sha(
            paths["stage3b_run"] / "stage3b_execution_checkpoint.json"
        ),
        "ledger_baseline": BASELINE,
        "ledger_sha256": (
            str(frozen_existing["ledger_sha256"])
            if allow_checkpoint_ledger_growth and frozen_existing is not None
            else _sha(paths["ledger"])
        ),
        "stage3b_routing_tree_sha256": _tree_hash(paths["stage3b_run"] / "routing"),
        "provider_mock_fallback_ocr_before": [163, 0, 0, 0],
        "run_lock": False,
    }
    manifest["input_freeze_sha256"] = canonical_request_payload_hash(manifest)
    if (
        allow_checkpoint_ledger_growth
        and frozen_existing is not None
        and manifest != frozen_existing
    ):
        raise PreScaleStage4B1Error("non-ledger frozen input changed")
    return manifest


def _formal_options(
    paths: dict[str, Path], document_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    package = _json(
        paths["stage3b_docs"]
        / document_id
        / "revisions"
        / STAGE3B_REVISION
        / "active_artifacts/resolved_document_package.json"
    )
    samples = [
        {
            "sample_id": row["sample_id"],
            "sample_code": row.get("sample_code"),
            "sample_name": row.get("canonical_sample_name") or row.get("display_name"),
            "identity_evidence_ids": row.get("identity_evidence_ids") or [],
        }
        for row in package.get("samples") or []
    ]
    methods = [
        {
            "test_method_id": row["test_method_id"],
            "property_code": row.get("canonical_property_code"),
            "conditioning_state": row.get("conditioning_state"),
            "conditioning_medium": row.get("conditioning_medium"),
            "conditioning_duration": row.get("conditioning_duration"),
            "substrate_pair": row.get("substrate_pair") or [],
            "test_rate": row.get("test_rate"),
            "peel_angle": row.get("peel_angle"),
            "temperature": row.get("test_temperature"),
            "standard": row.get("standard_canonical") or row.get("standard"),
            "instrument": row.get("instrument"),
            "evidence_ids": row.get("evidence_ids") or [],
        }
        for row in package.get("test_methods") or []
    ]
    return samples, methods


def _canonical_evidence_projection(
    pack: dict[str, Any], candidate_ids: set[str]
) -> list[dict[str, Any]]:
    requested: set[str] = set()
    for candidate in pack.get("candidate_projections") or []:
        if str(candidate.get("candidate_id")) in candidate_ids or str(
            candidate.get("candidate_type")
        ) == "test_method":
            requested.update(str(value) for value in candidate.get("evidence_ids") or [])
    selected: dict[str, dict[str, Any]] = {}
    for evidence in pack.get("evidence_projection") or []:
        evidence_id = str(evidence.get("evidence_id"))
        if evidence_id not in requested:
            continue
        identity = str(evidence.get("quote_sha256") or evidence_id)
        selected.setdefault(identity, evidence)
    return sorted(selected.values(), key=lambda row: str(row.get("evidence_id")))


def _decision_matrix(
    paths: dict[str, Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    packs = _jsonl(paths["plan"] / "stage3b_relation_packs.jsonl")
    measurement_rows = _jsonl(paths["plan"] / "stage3b_measurement_linkage_matrix.jsonl")
    pack_by_candidate: dict[str, dict[str, Any]] = {}
    result_by_pack = {
        str(row["pack_id"]): row
        for row in (
            _json(path)
            for path in sorted((paths["stage3b_run"] / "relation_results").glob("*.json"))
        )
    }
    for pack in packs:
        if pack.get("pack_kind") != "measurement_linkage":
            continue
        for candidate_id in pack.get("target_candidate_ids") or []:
            pack_by_candidate[str(candidate_id)] = pack

    candidates: dict[str, dict[str, dict[str, Any]]] = {}
    for document_id in DOCUMENTS:
        candidate_path = paths["stage3a_docs"] / document_id / "extraction_candidates.jsonl"
        candidates[document_id] = {
            str(row["candidate_id"]): row for row in _jsonl(candidate_path)
        }

    matrix: list[dict[str, Any]] = []
    provider_targets: list[dict[str, Any]] = []
    for measurement in measurement_rows:
        if measurement.get("disposition") not in ELIGIBLE_MEASUREMENT_DISPOSITIONS:
            continue
        document_id = str(measurement["document_id"])
        candidate_id = str(measurement["candidate_id"])
        candidate_pack = pack_by_candidate.get(candidate_id)
        if candidate_pack is None:
            raise PreScaleStage4B1Error(f"missing Measurement pack: {candidate_id}")
        pack = candidate_pack
        samples, methods = _formal_options(paths, document_id)
        candidate = candidates[document_id][candidate_id]
        property_code = candidate.get("canonical_field_code") or (
            candidate.get("raw_payload") or {}
        ).get("canonical_property_code")
        compatible_methods = [
            row for row in methods if not property_code or row.get("property_code") == property_code
        ]
        evidence_projection = _canonical_evidence_projection(pack, {candidate_id})
        allowed_evidence_ids = [str(row["evidence_id"]) for row in evidence_projection]
        sample_ids = sorted(str(row["sample_id"]) for row in samples)
        method_ids = sorted(str(row["test_method_id"]) for row in compatible_methods)
        provider_eligible = bool(sample_ids and allowed_evidence_ids)
        decision_id = "PRE-SCALE-R2-REVIEW-" + hashlib.sha256(
            f"{document_id}|{pack['pack_id']}|{candidate_id}".encode()
        ).hexdigest()[:20].upper()
        result = result_by_pack[str(pack["pack_id"])]
        row = {
            "decision_id": decision_id,
            "document_id": document_id,
            "pack_id": pack["pack_id"],
            "pack_kind": pack["pack_kind"],
            "candidate_id": candidate_id,
            "stage3b_terminal_status": result.get("terminal_status"),
            "downstream_impacted_measurement_count": 1,
            "tier": "A",
            "provider_disposition": (
                "provider_required"
                if provider_eligible
                else "deterministic_defer_no_canonical_sample_or_evidence"
            ),
        }
        matrix.append(row)
        if not provider_eligible:
            continue
        allowed_target_ids = [*sample_ids, *method_ids]
        provider_targets.append(
            {
                **row,
                "candidate": {
                    "candidate_id": candidate_id,
                    "candidate_type": candidate.get("candidate_type"),
                    "canonical_field_code": property_code,
                    "validation_status": candidate.get("validation_status"),
                    "issue_codes": candidate.get("issue_codes") or [],
                    "raw_payload": candidate.get("raw_payload") or {},
                    "header_path": candidate.get("header_path") or [],
                    "table_id": candidate.get("table_id"),
                    "stage2_context_unresolved": bool(
                        candidate.get("stage2_context_unresolved")
                    ),
                    "source_scope": candidate.get("source_scope"),
                },
                "evidence_whitelist": evidence_projection,
                "allowed_evidence_ids": allowed_evidence_ids,
                "allowed_target_ids": allowed_target_ids,
                "allowed_samples": samples,
                "allowed_test_methods": compatible_methods,
                "existing_stage3b_suggestions": result.get("canonical_suggestions") or [],
                "measurement_dependency_disposition": measurement.get("disposition"),
                "constraints": {
                    "suggestion_only": True,
                    "human_confirmation_required": True,
                    "formal_entity_creation_forbidden": True,
                    "cross_document_relation_forbidden": True,
                    "missing_table_fact_creation_forbidden": True,
                },
            }
        )
    def key(row: dict[str, Any]) -> tuple[str, str, str]:
        return (
            str(row["document_id"]),
            str(row["pack_id"]),
            str(row["candidate_id"]),
        )

    return sorted(matrix, key=key), sorted(provider_targets, key=key)


def _configure() -> None:
    dynamic = cast(Any, implementation)
    implementation.VERSION = VERSION
    implementation.PROMPT_VERSION = PROMPT_VERSION
    implementation.SCHEMA_VERSION = SCHEMA_VERSION
    implementation.VALIDATOR_VERSION = VALIDATOR_VERSION
    implementation.OUTPUT_REL = OUTPUT_REL
    dynamic.DOCUMENTS = DOCUMENTS
    implementation.STAGE3B_EXECUTION_REVISION = STAGE3B_REVISION
    implementation.STAGE3A_REVISION = "root-active-artifacts"
    dynamic.STAGE3C_REVISION = STAGE3C_REVISION
    dynamic.STAGE4A_REVISION = STAGE4A_REVISION
    dynamic.DELIVERY_DIRECTORY = STAGE4A_DELIVERY_DIRECTORY
    implementation.BASELINE = BASELINE
    implementation.HARD_LIMITS = HARD_LIMITS
    implementation.MAX_FORMAL_BATCHES = 6
    implementation.MAX_TRANSPORT_RETRIES = 4
    implementation.ELIGIBLE_MEASUREMENT_DISPOSITIONS = ELIGIBLE_MEASUREMENT_DISPOSITIONS
    implementation._paths = _paths
    implementation._verify_inputs = _verify_inputs
    implementation._formal_options = _formal_options
    implementation._decision_matrix = _decision_matrix
    implementation.finalize = finalize


def finalize(project_root: Path) -> dict[str, Any]:
    settings = Settings(project_root=project_root)
    paths = _paths(settings)
    frozen = _verify_inputs(settings, paths, allow_checkpoint_ledger_growth=True)
    matrix = _jsonl(paths["output"] / "high_impact_decision_matrix.jsonl")
    targets = cast(
        list[dict[str, Any]],
        json.loads((paths["output"] / "llm_review_targets.json").read_text()),
    )
    checkpoint = _json(paths["output"] / "execution_checkpoint.json")
    suggestions = [
        checkpoint["suggestions"][row["decision_id"]]
        for row in matrix
        if row["provider_disposition"] == "provider_required"
    ]
    for row in matrix:
        if row["provider_disposition"] == "provider_required":
            continue
        suggestions.append(
            {
                "suggestion_id": "LLMSUG-"
                + hashlib.sha256(row["decision_id"].encode()).hexdigest()[:16].upper(),
                "document_id": row["document_id"],
                "decision_id": row["decision_id"],
                "pack_id": row["pack_id"],
                "candidate_id": row["candidate_id"],
                "llm_suggested_decision": "keep_unresolved",
                "suggested_target_ids": [],
                "suggested_evidence_ids": [],
                "confidence": 0,
                "reason": "No canonical Sample/evidence option exists; no provider call was made.",
                "review_priority": "high",
                "llm_status": "defer_to_human",
                "python_validation_errors": ["no_canonical_sample_or_evidence_option"],
                "human_accepted": False,
                "formal_package_mutated": False,
            }
        )
    suggestions.sort(key=lambda row: (row["document_id"], row["decision_id"]))
    issues = [
        {
            "document_id": row["document_id"],
            "decision_id": row["decision_id"],
            "candidate_id": row["candidate_id"],
            "llm_status": row["llm_status"],
            "errors": row["python_validation_errors"],
        }
        for row in suggestions
        if row["llm_status"] != "llm_validated_provisional"
    ]
    ledger = cast(dict[str, int], _json(paths["ledger"])["cumulative_usage"])
    status_counts = Counter(row["llm_status"] for row in suggestions)
    decision_counts = Counter(row["llm_suggested_decision"] for row in suggestions)
    projection = {
        "version": f"{VERSION}-unlock-projection-v1",
        "potential_measurement_count": len(matrix),
        "provider_review_target_count": sum(
            row["provider_disposition"] == "provider_required" for row in matrix
        ),
        "deterministic_defer_count": sum(
            row["provider_disposition"] != "provider_required" for row in matrix
        ),
        "provisional_unlock_upper_bound": sum(
            next(
                item["downstream_impacted_measurement_count"]
                for item in matrix
                if item["decision_id"] == row["decision_id"]
            )
            for row in suggestions
            if row["llm_status"] == "llm_validated_provisional"
        ),
        "formal_entities_created": 0,
        "human_confirmation_required": True,
    }
    implementation._write_jsonl(paths["output"] / "llm_review_suggestions.jsonl", suggestions)
    implementation._write_jsonl(paths["output"] / "llm_review_issues.jsonl", issues)
    implementation._write_json(paths["output"] / "dependency_unlock_projection.json", projection)
    report = {
        "version": VERSION,
        "status": "suggestions_complete_awaiting_human_review",
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "provider_target_count": projection["provider_review_target_count"],
        "deterministic_defer_count": projection["deterministic_defer_count"],
        "provider_batch_count": len(checkpoint["completed_batches"])
        + len(checkpoint["failed_batches"]),
        "successful_batches": len(checkpoint["completed_batches"]),
        "failed_batches": len(checkpoint["failed_batches"]),
        "suggested_decision_counts": dict(decision_counts),
        "validator_status_counts": dict(status_counts),
        "cache_hits": checkpoint["cache_hits"],
        "transport_retry_count": checkpoint["transport_retry_count"],
        "structured_repair_count": 0,
        "usage_added": {key: ledger[key] - BASELINE[key] for key in BASELINE},
        "ledger_final": ledger,
        "provider_mock_fallback_ocr_added": [
            ledger["billable_calls"] - BASELINE["billable_calls"],
            0,
            0,
            0,
        ],
        "formal_package_mutated": False,
        "human_columns_mutated": False,
        "dependency_unlock_projection": projection,
    }
    implementation._write_json(paths["output"] / "llm_review_report.json", report)

    evidence_by_id = {
        str(evidence["evidence_id"]): evidence
        for target in targets
        for evidence in target.get("evidence_whitelist") or []
    }
    candidate_rows: dict[str, dict[str, Any]] = {}
    for document_id in DOCUMENTS:
        candidate_rows.update(
            {
                str(row["candidate_id"]): row
                for row in _jsonl(
                    paths["stage3a_docs"] / document_id / "extraction_candidates.jsonl"
                )
            }
        )
    suggestion_by_decision = {row["decision_id"]: row for row in suggestions}
    review_rows: list[dict[str, Any]] = []
    for row in matrix:
        candidate = candidate_rows.get(str(row["candidate_id"])) or {}
        raw_payload = candidate.get("raw_payload") or {}
        suggestion = suggestion_by_decision[row["decision_id"]]
        suggestion_evidence = [
            evidence_by_id[evidence_id]
            for evidence_id in suggestion["suggested_evidence_ids"]
            if evidence_id in evidence_by_id
        ]
        candidate_evidence = list(
            dict.fromkeys(
                [
                    *(candidate.get("evidence_ids") or []),
                    *(candidate.get("cell_evidence_ids") or []),
                    *(candidate.get("row_header_evidence_ids") or []),
                    *(candidate.get("column_header_evidence_ids") or []),
                ]
            )
        )
        review_rows.append(
            {
                **row,
                "canonical_field_code": candidate.get("canonical_field_code"),
                "raw_value": raw_payload.get("raw_value"),
                "raw_unit": raw_payload.get("raw_unit"),
                "table_id": candidate.get("table_id"),
                "header_path": candidate.get("header_path") or [],
                "evidence_ids": candidate_evidence,
                "candidate_evidence_count": len(set(candidate_evidence)),
                "source_quote": " | ".join(
                    str(item.get("exact_text") or "") for item in suggestion_evidence
                ),
                "canonical_locator": [
                    item.get("canonical_locator") or {} for item in suggestion_evidence
                ],
                "llm_status": suggestion["llm_status"],
                "llm_suggested_decision": suggestion["llm_suggested_decision"],
                "llm_suggested_target_ids": suggestion["suggested_target_ids"],
                "llm_suggested_evidence_ids": suggestion["suggested_evidence_ids"],
                "llm_confidence": suggestion["confidence"],
                "llm_reason": suggestion["reason"],
                "llm_review_priority": suggestion["review_priority"],
                "llm_python_validation_errors": suggestion["python_validation_errors"],
                "evidence_projection": suggestion_evidence,
                "review_decision": "",
                "corrected_target_ids": "",
                "replacement_evidence_ids": "",
                "reviewer_comment": "",
            }
        )
    implementation._write_json(
        paths["output"] / "workbook_suggestion_payload.json",
        {
            "version": f"{VERSION}-workbook-payload-v1",
            "matrix": matrix,
            "suggestions": suggestions,
            "review_rows": review_rows,
            "report": report,
        },
    )
    return report


def write_workbook_config(project_root: Path) -> dict[str, Any]:
    settings = Settings(project_root=project_root)
    paths = _paths(settings)
    proposal = _json(paths["output"] / "llm_review_request_plan.json")
    frozen = _json(paths["output"] / "stage4b1_input_freeze_manifest.json")
    revision = VERSION
    delivery = settings.project_root / DELIVERY_DIRECTORY
    workbooks: list[dict[str, Any]] = []
    for document_id in DOCUMENTS:
        root = (
            settings.literature_v2_stage4b_root
            / "real"
            / document_id
            / "revisions"
            / revision
        )
        source = paths["delivery"] / f"{document_id}_stage4a_review.xlsx"
        workbooks.append(
            {
                "document_id": document_id,
                "source_workbook": str(source),
                "source_sha256": _sha(source),
                "output_workbook": str(root / f"{document_id}_stage4b1_suggestions.xlsx"),
                "delivery_workbook": str(
                    delivery / f"{document_id}_stage4b1_suggestions.xlsx"
                ),
                "preview_dir": str(root / "previews"),
                "validation_path": str(root / "workbook_validation.json"),
            }
        )
    config = {
        "version": f"{VERSION}-workbook-builder-config-v1",
        "payload_path": str(paths["output"] / "workbook_suggestion_payload.json"),
        "report_path": str(paths["output"] / "llm_review_report.json"),
        "proposal_sha256": _sha(paths["output"] / "llm_review_request_plan.json"),
        "request_set_sha256": proposal["request_set_sha256"],
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "workbooks": workbooks,
    }
    implementation._write_once(paths["output"] / "workbook_builder_config.json", config)
    return config


def complete_workbooks(project_root: Path) -> dict[str, Any]:
    settings = Settings(project_root=project_root)
    paths = _paths(settings)
    report = _json(paths["output"] / "llm_review_report.json")
    config = _json(paths["output"] / "workbook_builder_config.json")
    workbook_results: dict[str, Any] = {}
    for entry in config["workbooks"]:
        document_id = str(entry["document_id"])
        validation = _json(Path(entry["validation_path"]))
        workbook = Path(entry["output_workbook"])
        delivery = Path(entry["delivery_workbook"])
        if not validation.get("valid"):
            raise PreScaleStage4B1Error(f"{document_id}: suggestion workbook invalid")
        if validation.get("output_workbook_sha256") != _sha(workbook):
            raise PreScaleStage4B1Error(f"{document_id}: suggestion workbook changed")
        if _sha(delivery) != _sha(workbook):
            raise PreScaleStage4B1Error(f"{document_id}: delivery workbook changed")
        workbook_results[document_id] = validation
    report["workbook_revision"] = VERSION
    report["workbooks"] = workbook_results
    report["artifact_validation"] = "valid"
    implementation._write_json(paths["output"] / "llm_review_report.json", report)
    stable = {
        "ledger_sha256": _sha(paths["ledger"]),
        "routing_sha256": _sha(paths["routing"]),
        "checkpoint_sha256": _sha(paths["output"] / "execution_checkpoint.json"),
        "suggestions_sha256": _sha(paths["output"] / "llm_review_suggestions.jsonl"),
        "issues_sha256": _sha(paths["output"] / "llm_review_issues.jsonl"),
        "report_sha256": _sha(paths["output"] / "llm_review_report.json"),
        "workbooks": {
            document_id: validation["output_workbook_sha256"]
            for document_id, validation in workbook_results.items()
        },
    }
    manifest = {
        "version": f"{VERSION}-artifact-manifest-v1",
        "status": "valid",
        "request_set_sha256": _json(paths["output"] / "llm_review_request_plan.json")[
            "request_set_sha256"
        ],
        "files": {
            path.name: _sha(path)
            for path in sorted(paths["output"].iterdir())
            if path.is_file() and path.name not in {"artifact_manifest.json", "resume_proof.json"}
        },
        "workbooks": workbook_results,
        "formal_package_mutated": False,
        "human_columns_mutated": False,
    }
    implementation._write_json(paths["output"] / "artifact_manifest.json", manifest)
    before = {
        **stable,
        "artifact_manifest_sha256": _sha(paths["output"] / "artifact_manifest.json"),
    }
    resumed = implementation.execute(project_root)
    after = {
        "ledger_sha256": _sha(paths["ledger"]),
        "routing_sha256": _sha(paths["routing"]),
        "checkpoint_sha256": _sha(paths["output"] / "execution_checkpoint.json"),
        "suggestions_sha256": _sha(paths["output"] / "llm_review_suggestions.jsonl"),
        "issues_sha256": _sha(paths["output"] / "llm_review_issues.jsonl"),
        "report_sha256": _sha(paths["output"] / "llm_review_report.json"),
        "workbooks": before["workbooks"],
        "artifact_manifest_sha256": _sha(paths["output"] / "artifact_manifest.json"),
    }
    proof = {
        "version": f"{VERSION}-resume-proof-v1",
        "resumed": resumed.get("resumed") is True,
        "provider_calls_added": resumed.get("resume_provider_calls_added"),
        "unchanged": before == after,
        "before": before,
        "after": after,
    }
    if not (proof["resumed"] and proof["provider_calls_added"] == 0 and proof["unchanged"]):
        raise PreScaleStage4B1Error("Stage4B-1 resume proof failed")
    implementation._write_json(paths["output"] / "resume_proof.json", proof)
    return {**report, "resume_proof": proof}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--write-workbook-config", action="store_true")
    parser.add_argument("--complete-workbooks", action="store_true")
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    _configure()
    if args.write_workbook_config:
        result = write_workbook_config(project_root)
    elif args.complete_workbooks:
        result = complete_workbooks(project_root)
    elif args.plan_only:
        result = implementation.plan(project_root)
    else:
        result = implementation.execute(project_root)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
