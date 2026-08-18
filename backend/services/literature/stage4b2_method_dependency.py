"""Stage 4B-2 dependency-consistency remediation for the thesis pilot.

The workflow is append-only.  It never mutates Stage 4B-1 decisions or upstream
packages.  Python first performs exact/compatible TestMethod identity analysis;
only no-candidate or ambiguous rows are eligible for bounded DeepSeek advice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from openpyxl import load_workbook
from pydantic import BaseModel, Field

from backend.core.config import Settings
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.domain.unified_extraction_schemas import (
    DocumentPackage,
    TestMethod,
    document_package_from_canonical_payload,
)
from backend.llm.budget import BudgetedRoutedProvider
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing import create_routed_executor
from backend.llm.routing.executor import (
    _with_response_schema,
    build_provider_request,
    estimate_serialized_request_tokens,
)
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.task_types import TaskType
from backend.services.literature.provider_raw_capture import (
    RawCaptureContext,
    RawCapturingRoutedProvider,
)

DOCUMENT_ID = "THS-EF260825E03E"
VERSION = "stage4b2-method-dependency-r1"
CONTRACT_VERSION = "stage4b2-method-dependency-overlay-v1"
PROMPT_VERSION = "literature-stage4b2-method-dependency-v1"
SCHEMA_VERSION = "literature-stage4b2-method-dependency-v1|validator-v1"
MAX_CALLS = 560
MAX_INPUT = 12_000_000
MAX_OUTPUT = 3_000_000
MAX_NEW_CALLS = 8
BASELINE = {
    "provider_calls": 534,
    "input_tokens": 9_330_052,
    "output_tokens": 1_946_022,
}

REPO_ROOT = Path(__file__).resolve().parents[3]
STAGE4_ROOT = (
    REPO_ROOT
    / "data/real_data/literature/10_stage4b1/documents/real"
    / DOCUMENT_ID
)
ROUNDTRIP_DIR = STAGE4_ROOT / "revisions/stage4b1-human-roundtrip-r1"
TARGETED_DIR = STAGE4_ROOT / "revisions/stage4b1-targeted-review-r2"
REVISION_DIR = STAGE4_ROOT / "revisions" / VERSION
STAGE3B_RUN = (
    REPO_ROOT
    / "data/real_data/literature/05_stage3b/documents/real"
    / DOCUMENT_ID
    / "revisions/stage3b-run-r4"
)
STAGE3B_DIR = STAGE3B_RUN / "active_artifacts_revision2"
STAGE3C_DIR = (
    REPO_ROOT
    / "data/real_data/literature/07_stage3c/documents/real"
    / DOCUMENT_ID
    / "revisions/stage3c-deterministic-r1"
)
LEDGER_PATH = STAGE4_ROOT / "billable_budget_ledger.json"
HUMAN_WORKBOOK = (
    REPO_ROOT
    / "outputs/019f89bd-a2bb-77b2-95fe-eb10d43f6327"
    / f"{DOCUMENT_ID}_stage4b1_human_review.xlsx"
)
REFERENCE_WORKBOOK = TARGETED_DIR / "review_workbook_llm_suggestions.xlsx"
OUTPUT_WORKBOOK = (
    REPO_ROOT
    / "outputs/019f89bd-a2bb-77b2-95fe-eb10d43f6327"
    / f"{DOCUMENT_ID}_stage4b2_method_dependency_review.xlsx"
)
RUN_LOCK = STAGE4_ROOT / "stage4b2.run.lock"

IDENTITY_FIELDS = (
    "canonical_property_code",
    "conditioning_state",
    "conditioning_medium",
    "conditioning_duration",
    "substrate_pair",
    "test_rate",
    "peel_angle",
    "temperature",
    "standard",
    "value_basis",
)
RESOLUTION_DECISIONS = {
    "relink_method",
    "restore_test_method",
    "reject_measurement",
    "defer",
}
METHOD_REJECTION_REASONS = {
    "duplicate_merge",
    "invalid_method",
    "unsupported",
    "other",
}
MEASUREMENT_ADDITIVE_REVIEW_FIELDS = ("corrected_test_method_id",)
TEST_METHOD_ADDITIVE_REVIEW_FIELDS = (
    "replacement_test_method_id",
    "method_rejection_reason",
)


class MethodDependencySuggestion(BaseModel):
    measurement_id: str
    suggested_resolution: Literal[
        "relink_method", "restore_original_method", "unresolved"
    ]
    selected_test_method_id: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str = Field(max_length=800)
    confidence: float = Field(ge=0, le=1)


class MethodDependencySuggestionBatch(BaseModel):
    items: list[MethodDependencySuggestion] = Field(default_factory=list)


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _atomic_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _canonical_bytes(payload)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        with suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def _write_once(path: Path, payload: Any) -> None:
    data = _canonical_bytes(payload)
    if path.is_file():
        if path.read_bytes() != data:
            mismatch = path.with_name(
                f"{path.stem}.mismatch-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
                f"{path.suffix}"
            )
            _atomic_write(mismatch, payload)
            raise RuntimeError(f"write-once artifact mismatch: {path}")
        return
    _atomic_write(path, payload)


def _write_jsonl(path: Path, rows: list[Any]) -> None:
    data = b"".join(
        _canonical_bytes(
            row.model_dump(mode="json") if hasattr(row, "model_dump") else row
        )
        for row in rows
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        with suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _package(path: Path) -> DocumentPackage:
    return document_package_from_canonical_payload(_read_json(path))


def _ledger() -> dict[str, int]:
    payload = cast(dict[str, Any], _read_json(LEDGER_PATH))
    return {
        "provider_calls": int(payload.get("provider_calls") or 0),
        "input_tokens": int(payload.get("input_tokens") or 0),
        "output_tokens": int(payload.get("output_tokens") or 0),
    }


def _input_paths() -> dict[str, Path]:
    return {
        "reviewed_package": ROUNDTRIP_DIR / "reviewed_document_package.json",
        "decision_report": ROUNDTRIP_DIR / "decision_report.json",
        "reconciliation_report": ROUNDTRIP_DIR / "reconciliation_report.json",
        "review_decisions": ROUNDTRIP_DIR / "review_decisions.jsonl",
        "post_review_quarantine": ROUNDTRIP_DIR / "post_review_quarantine.jsonl",
        "stage4b1_targeted_workbook": REFERENCE_WORKBOOK,
        "stage4b1_human_workbook": HUMAN_WORKBOOK,
        "stage3b_report": STAGE3B_RUN
        / "stage3b_r4_consolidated_reconciliation_report_revision2.json",
        "stage3b_checkpoint": STAGE3B_RUN
        / "stage3b_r4_final_checkpoint_revision2.json",
        "stage3b_package": STAGE3B_DIR / "resolved_document_package.json",
        "stage3c_package": STAGE3C_DIR / "normalized_document_package.json",
        "stage3c_report": STAGE3C_DIR / "stage3c_report.json",
        "stage3c_checkpoint": STAGE3C_DIR / "stage3c_checkpoint.json",
        "stage4b1_suggestions": TARGETED_DIR / "llm_review_suggestions.jsonl",
        "ledger": LEDGER_PATH,
    }


def _freeze_inputs(*, require_baseline: bool = True) -> dict[str, Any]:
    paths = _input_paths()
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise RuntimeError(f"Stage4B-2 frozen input missing: {missing}")
    ledger = _ledger()
    if require_baseline and ledger != BASELINE:
        raise RuntimeError(f"Stage4B-2 ledger baseline mismatch: {ledger}")
    hashes = {
        name: {
            "path": str(path.relative_to(REPO_ROOT)),
            "sha256": _sha_file(path),
        }
        for name, path in sorted(paths.items())
    }
    expected = {
        "stage3b_report": "49cf5642f4c21032408722abf0cf86cd9a6ac5b1d0b685a303131fcb6e62c522",
        "stage3b_checkpoint": "8e64f296510075c57e243cd13cedd206209b7089ebbe244787926c51baee6f8a",
        "stage3c_report": "5f1929e40ec8fa3f97194ccb59a04c141c85e83114e157067d7e3bd4676bb683",
        "stage3c_checkpoint": "02dfda9ffe4d8824eac9a37f61d5e6eaac006a7ed022ca1ba23099c16f058f80",
    }
    mismatches = {
        name: {"actual": hashes[name]["sha256"], "expected": expected_sha}
        for name, expected_sha in expected.items()
        if hashes[name]["sha256"] != expected_sha
    }
    if mismatches:
        raise RuntimeError(f"Stage4B-2 upstream hash mismatch: {mismatches}")
    return {
        "version": f"{VERSION}-input-snapshot-v1",
        "document_id": DOCUMENT_ID,
        "ledger": ledger,
        "files": hashes,
        "snapshot_sha256": _sha_bytes(_canonical_bytes(hashes)),
        "provider_calls": 0,
    }


def _evidence_index() -> dict[str, dict[str, Any]]:
    workbook = load_workbook(HUMAN_WORKBOOK, read_only=False, data_only=True)
    sheet = workbook["Evidence_Index"]
    headers = {
        str(cell.value): index
        for index, cell in enumerate(sheet[1], start=1)
        if cell.value
    }
    rows: dict[str, dict[str, Any]] = {}
    for row_index in range(2, sheet.max_row + 1):
        payload = {
            name: sheet.cell(row_index, column).value
            for name, column in headers.items()
        }
        evidence_id = str(payload.get("evidence_id") or "").strip()
        if evidence_id:
            rows[evidence_id] = payload
    if len(rows) != 750:
        raise RuntimeError(f"Evidence_Index coverage changed: {len(rows)} != 750")
    return rows


def _decision_maps() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    rows = _read_jsonl(ROUNDTRIP_DIR / "review_decisions.jsonl")
    return (
        {str(row["entity_id"]): row for row in rows},
        {str(row["entity_id"]): str(row["review_decision"]) for row in rows},
    )


def _enum_value(value: Any) -> Any:
    return value.value if hasattr(value, "value") else value


def _normalized_scalar(value: Any) -> str | float | None:
    value = _enum_value(value)
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = " ".join(str(value).strip().lower().split())
    if text in {"", "none", "unknown", "not specified", "not_specified"}:
        return None
    return text


def _normalized_list(values: list[Any] | None) -> list[str]:
    return sorted(
        {
            str(value).strip().lower()
            for value in (values or [])
            if str(value).strip()
        }
    )


def _method_identity(method: TestMethod, *, value_basis: str) -> dict[str, Any]:
    temperature = method.test_temperature
    if temperature is None:
        temperature = method.temperature_c
    standard = method.standard_canonical or method.standard
    return {
        "canonical_property_code": _normalized_scalar(method.canonical_property_code),
        "property": method.property_name,
        "conditioning_state": _normalized_scalar(method.conditioning_state),
        "conditioning_medium": _normalized_scalar(method.conditioning_medium),
        "conditioning_duration": _normalized_scalar(method.conditioning_duration),
        "substrate_pair": _normalized_list(method.substrate_pair),
        "test_rate": _normalized_scalar(method.test_rate),
        "peel_angle": _normalized_scalar(method.peel_angle),
        "temperature": _normalized_scalar(temperature),
        "standard": _normalized_scalar(standard),
        "value_basis": _normalized_scalar(value_basis),
        "evidence_ids": list(method.evidence_ids),
    }


def _identity_comparison(
    original: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    exact = True
    compatible = True
    for field in IDENTITY_FIELDS:
        left = original.get(field)
        right = candidate.get(field)
        matches = left == right
        unspecified_original = left in (None, [], "")
        conflict = not matches and not unspecified_original
        fields[field] = {
            "original": left,
            "candidate": right,
            "match": matches,
            "original_unspecified": unspecified_original,
            "conflict": conflict,
        }
        exact = exact and matches
        compatible = compatible and not conflict
    return {
        "fields": fields,
        "exact": exact,
        "compatible": compatible,
        "matching_fields": [name for name, item in fields.items() if item["match"]],
        "different_fields": [name for name, item in fields.items() if not item["match"]],
        "conflicting_fields": [name for name, item in fields.items() if item["conflict"]],
    }


def _evidence_projection(
    evidence_ids: list[str],
    catalog: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "evidence_id": evidence_id,
            "source_quote": catalog[evidence_id].get("source_quote"),
            "page": catalog[evidence_id].get("page"),
            "table_id": catalog[evidence_id].get("table_id"),
            "cell_ref": catalog[evidence_id].get("cell_ref"),
            "header_path": catalog[evidence_id].get("header_path"),
            "locator_type": catalog[evidence_id].get("locator_type"),
        }
        for evidence_id in evidence_ids
        if evidence_id in catalog
    ]


def build_conflict_matrix() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    original = _package(STAGE3C_DIR / "normalized_document_package.json")
    reviewed = _package(ROUNDTRIP_DIR / "reviewed_document_package.json")
    decision_rows, decision_values = _decision_maps()
    evidence = _evidence_index()
    original_methods = {item.test_method_id: item for item in original.test_methods}
    accepted_methods = list(reviewed.test_methods)
    stage3c_features = original.derived_features

    rows: list[dict[str, Any]] = []
    for measurement in original.measurements:
        if decision_values.get(measurement.measurement_id) != "accept":
            continue
        original_method_id = str(measurement.test_method_id or "")
        if decision_values.get(original_method_id) != "reject":
            continue
        method = original_methods[original_method_id]
        value_basis = str(_enum_value(measurement.value_basis))
        original_identity = _method_identity(method, value_basis=value_basis)
        candidate_rows: list[dict[str, Any]] = []
        for candidate in accepted_methods:
            identity = _method_identity(candidate, value_basis=value_basis)
            comparison = _identity_comparison(original_identity, identity)
            candidate_rows.append(
                {
                    "test_method_id": candidate.test_method_id,
                    "identity": identity,
                    "comparison": comparison,
                    "method_evidence": _evidence_projection(
                        candidate.evidence_ids, evidence
                    ),
                }
            )
        exact = [item for item in candidate_rows if item["comparison"]["exact"]]
        compatible = [
            item for item in candidate_rows if item["comparison"]["compatible"]
        ]
        if len(exact) == 1:
            classification = "exact_match"
            python_suggestion = exact[0]["test_method_id"]
        elif len(exact) > 1 or len(compatible) > 1:
            classification = "ambiguous"
            python_suggestion = None
        elif len(compatible) == 1:
            classification = "unique_compatible"
            python_suggestion = None
        else:
            classification = "no_candidate"
            python_suggestion = None
        sample_decision = decision_values.get(measurement.sample_id, "missing")
        direct_features = [
            feature.feature_id
            for feature in stage3c_features
            if measurement.measurement_id in feature.input_fact_ids
            or measurement.measurement_id in feature.input_procedure_step_ids
        ]
        sample_features = [
            feature.feature_id
            for feature in stage3c_features
            if feature.sample_id == measurement.sample_id
        ]
        rows.append(
            {
                "measurement_id": measurement.measurement_id,
                "property_code": measurement.canonical_property_code,
                "property_name": measurement.property_name,
                "raw_value": measurement.raw_value,
                "raw_unit": measurement.raw_unit,
                "normalized_value": measurement.normalized_value,
                "normalized_unit": measurement.normalized_unit,
                "value_basis": value_basis,
                "sample_id": measurement.sample_id,
                "sample_human_decision": sample_decision,
                "measurement_human_decision": "accept",
                "original_test_method_id": original_method_id,
                "original_method_human_decision": "reject",
                "original_method_reviewer_comment": decision_rows[
                    original_method_id
                ].get("reviewer_comment"),
                "original_method_identity": original_identity,
                "measurement_evidence_ids": list(measurement.evidence_ids),
                "measurement_evidence": _evidence_projection(
                    list(measurement.evidence_ids), evidence
                ),
                "original_method_evidence_ids": list(method.evidence_ids),
                "original_method_evidence": _evidence_projection(
                    list(method.evidence_ids), evidence
                ),
                "accepted_test_method_candidates": candidate_rows,
                "classification": classification,
                "exact_replacement_suggestion": python_suggestion,
                "unique_compatible_candidate_id": (
                    compatible[0]["test_method_id"]
                    if classification == "unique_compatible"
                    else None
                ),
                "requires_llm": classification in {"ambiguous", "no_candidate"},
                "downstream_derived_feature_impact": {
                    "direct_input_feature_ids": direct_features,
                    "direct_input_feature_count": len(direct_features),
                    "same_sample_feature_ids": sample_features,
                    "same_sample_feature_count": len(sample_features),
                    "method_relink_changes_formula_inputs": bool(direct_features),
                },
                "current_disposition": "quarantined_dependency",
                "dependency_issue_code": "human_decision_dependency_conflict",
            }
        )
    rows.sort(key=lambda item: item["measurement_id"])
    if len(rows) != 16:
        raise RuntimeError(f"Expected 16 dependency conflicts, found {len(rows)}")
    summary = {
        "total_conflicts": len(rows),
        "classification_counts": dict(
            Counter(str(item["classification"]) for item in rows)
        ),
        "provider_required_count": sum(bool(item["requires_llm"]) for item in rows),
        "exact_replacement_suggestion_count": sum(
            bool(item["exact_replacement_suggestion"]) for item in rows
        ),
    }
    return rows, summary


def validate_dependency_consistency(
    *,
    matrix: list[dict[str, Any]],
    overlay_rows: list[dict[str, Any]] | None = None,
    method_overlay_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Hard gate for human-accepted Measurements referencing rejected methods."""

    resolutions = {
        str(row.get("measurement_id")): row for row in (overlay_rows or [])
    }
    method_resolutions = {
        str(row.get("test_method_id")): row
        for row in (method_overlay_rows or [])
    }
    issues: list[dict[str, Any]] = []
    original = _package(STAGE3C_DIR / "normalized_document_package.json")
    accepted_method_ids = {
        item.test_method_id
        for item in _package(
            ROUNDTRIP_DIR / "reviewed_document_package.json"
        ).test_methods
    }
    original_method_ids = {item.test_method_id for item in original.test_methods}
    evidence_ids = set(_evidence_index())
    for item in matrix:
        measurement_id = str(item["measurement_id"])
        overlay = resolutions.get(measurement_id) or {}
        decision = str(overlay.get("resolution_decision") or "").strip()
        replacement = str(
            overlay.get("corrected_test_method_id")
            or overlay.get("replacement_test_method_id")
            or ""
        ).strip()
        replacement_evidence = [
            str(value) for value in (overlay.get("replacement_evidence_ids") or [])
        ]
        resolved = False
        original_method_id = str(item["original_test_method_id"])
        method_overlay = method_resolutions.get(original_method_id) or {}
        method_replacement = str(
            method_overlay.get("replacement_test_method_id") or ""
        ).strip()
        method_rejection_reason = str(
            method_overlay.get("method_rejection_reason") or ""
        ).strip()
        if method_overlay and method_rejection_reason not in METHOD_REJECTION_REASONS:
            issues.append(
                {
                    "issue_code": "invalid_method_rejection_reason",
                    "test_method_id": original_method_id,
                    "method_rejection_reason": method_rejection_reason or None,
                }
            )
        if not decision and replacement:
            decision = "relink_method"
        if decision == "relink_method":
            resolved = bool(replacement and replacement in accepted_method_ids)
            if not resolved:
                issues.append(
                    {
                        "issue_code": "invalid_replacement_test_method_id",
                        "measurement_id": measurement_id,
                        "replacement_test_method_id": replacement or None,
                    }
                )
        elif decision == "restore_test_method":
            resolved = (
                replacement == item["original_test_method_id"]
                and replacement in original_method_ids
                and bool(replacement_evidence)
                and set(replacement_evidence) <= evidence_ids
            )
            if not resolved:
                issues.append(
                    {
                        "issue_code": "restore_test_method_evidence_required",
                        "measurement_id": measurement_id,
                    }
                )
        elif decision in {"reject_measurement", "defer"}:
            resolved = True
        elif decision:
            issues.append(
                {
                    "issue_code": "invalid_resolution_decision",
                    "measurement_id": measurement_id,
                    "resolution_decision": decision,
                }
            )
        elif (
            method_replacement
            and method_replacement in accepted_method_ids
            and method_rejection_reason in METHOD_REJECTION_REASONS
        ):
            resolved = True
        if not resolved:
            issues.append(
                {
                    "issue_code": "human_decision_dependency_conflict",
                    "measurement_id": measurement_id,
                    "measurement_human_decision": "accept",
                    "original_test_method_id": item["original_test_method_id"],
                    "original_method_human_decision": "reject",
                }
            )
    return {
        "version": f"{CONTRACT_VERSION}-dependency-gate",
        "valid": not issues,
        "status": "valid" if not issues else "blocked",
        "conflict_count": sum(
            item["issue_code"] == "human_decision_dependency_conflict"
            for item in issues
        ),
        "issues": issues,
    }


def additive_review_contract() -> dict[str, Any]:
    """Describe the append-only fields and the dependency gate for round two."""

    return {
        "version": CONTRACT_VERSION,
        "document_id": DOCUMENT_ID,
        "append_only": True,
        "existing_human_decisions_mutable": False,
        "entity_extensions": {
            "Measurements": {
                "fields": list(MEASUREMENT_ADDITIVE_REVIEW_FIELDS),
                "semantics": {
                    "corrected_test_method_id": (
                        "Human-selected accepted TestMethod replacement."
                    )
                },
            },
            "Test_Methods": {
                "fields": list(TEST_METHOD_ADDITIVE_REVIEW_FIELDS),
                "method_rejection_reason_allowed": sorted(
                    METHOD_REJECTION_REASONS
                ),
            },
        },
        "round2_overlay_fields": [
            "resolution_decision",
            "replacement_test_method_id",
            "replacement_evidence_ids",
            "reviewer_comment",
        ],
        "round2_resolution_decisions": sorted(RESOLUTION_DECISIONS),
        "hard_gate_issue_code": "human_decision_dependency_conflict",
        "hard_gate_resolution_paths": [
            "Measurement.corrected_test_method_id is a valid accepted method",
            (
                "Rejected TestMethod.replacement_test_method_id is a valid "
                "accepted method with a valid method_rejection_reason"
            ),
            "Measurement is explicitly reject_measurement or defer",
        ],
        "automatic_quarantine_closes_conflict": False,
        "llm_suggestions_are_human_decisions": False,
    }


def _context(batch_id: str, estimate: int) -> TaskContext:
    return TaskContext(
        task_type=TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS,
        complexity=TaskComplexity.COMPLEX,
        document_id=DOCUMENT_ID,
        input_token_estimate=max(500, estimate),
        has_ambiguous_fields=True,
        has_multiple_candidate_links=True,
        risk_level=RiskLevel.HIGH,
        human_review_required=True,
        metadata={
            "batch_id": batch_id,
            "stage4b2_version": VERSION,
            "explicit_reasoning_effort": "medium",
            "max_output_tokens_override": 6000,
            "strict_no_recovery": True,
        },
    )


def _llm_target(item: dict[str, Any]) -> dict[str, Any]:
    evidence_catalog = _evidence_index()
    allowed_ids: list[str] = []
    allowed_ids.extend(item["measurement_evidence_ids"])
    allowed_ids.extend(item["original_method_evidence_ids"][:4])
    for candidate in item["accepted_test_method_candidates"]:
        allowed_ids.extend(candidate["identity"]["evidence_ids"][:2])
    allowed_ids = list(dict.fromkeys(allowed_ids))
    accepted = [
        {
            "test_method_id": candidate["test_method_id"],
            "identity": {
                key: value
                for key, value in candidate["identity"].items()
                if key != "evidence_ids"
            },
            "comparison": {
                "matching_fields": candidate["comparison"]["matching_fields"],
                "different_fields": candidate["comparison"]["different_fields"],
                "conflicting_fields": candidate["comparison"]["conflicting_fields"],
            },
        }
        for candidate in item["accepted_test_method_candidates"]
    ]
    return {
        "measurement_id": item["measurement_id"],
        "measurement": {
            "property_code": item["property_code"],
            "raw_value": item["raw_value"],
            "raw_unit": item["raw_unit"],
            "normalized_value": item["normalized_value"],
            "normalized_unit": item["normalized_unit"],
            "value_basis": item["value_basis"],
            "sample_id": item["sample_id"],
            "evidence_ids": item["measurement_evidence_ids"],
        },
        "original_rejected_method": {
            "test_method_id": item["original_test_method_id"],
            "identity": {
                key: value
                for key, value in item["original_method_identity"].items()
                if key != "evidence_ids"
            },
            "human_decision": "reject",
            "reviewer_comment": item["original_method_reviewer_comment"],
        },
        "accepted_method_options": accepted,
        "allowed_method_ids": [
            candidate["test_method_id"]
            for candidate in item["accepted_test_method_candidates"]
        ],
        "allowed_original_method_id": item["original_test_method_id"],
        "evidence_whitelist": _evidence_projection(allowed_ids, evidence_catalog),
        "allowed_evidence_ids": allowed_ids,
    }


def _messages(targets: list[dict[str, Any]]) -> list[dict[str, str]]:
    system = (
        "You are an evidence-bound TestMethod dependency reviewer. "
        "For each Measurement, choose only an accepted method from allowed_method_ids, "
        "restore_original_method, or unresolved. Do not create methods, samples, "
        "properties, evidence, values, or units. Do not change any human decision. "
        "Evidence IDs must come from each target's explicit whitelist."
    )
    user = {
        "document_id": DOCUMENT_ID,
        "task": "Suggest a second-round method dependency resolution.",
        "allowed_resolutions": [
            "relink_method",
            "restore_original_method",
            "unresolved",
        ],
        "targets": targets,
    }
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": json.dumps(user, ensure_ascii=False, sort_keys=True),
        },
    ]


def build_execution_proposal(matrix: list[dict[str, Any]]) -> dict[str, Any]:
    settings = Settings().model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            "deepseek_routing_cache_dir": REVISION_DIR / "cache",
            "deepseek_routing_usage_path": REVISION_DIR / "routing_usage.csv",
            "deepseek_max_retries": 0,
            "deepseek_repair_retries": 0,
        }
    )
    executor = create_routed_executor(settings, provider=MockLLMClient())
    provider_items = [item for item in matrix if item["requires_llm"]]
    batches: list[dict[str, Any]] = []
    for index in range(0, len(provider_items), 8):
        batch_items = provider_items[index : index + 8]
        batch_id = f"STAGE4B2-METHOD-{index // 8 + 1:02d}"
        targets = [_llm_target(item) for item in batch_items]
        messages = _messages(targets)
        context = _context(batch_id, 500)
        decision = executor.router.route(context)
        if (
            decision.model_tier.value != "pro"
            or decision.thinking_mode.value != "enabled"
            or decision.reasoning_effort != "medium"
        ):
            raise RuntimeError(f"Unexpected Stage4B-2 route: {decision}")
        request = build_provider_request(
            decision,
            _with_response_schema(messages, MethodDependencySuggestionBatch),
        )
        serialized = estimate_serialized_request_tokens(request)
        if serialized >= 45_000:
            raise RuntimeError(f"Stage4B-2 request too large: {serialized}")
        cache_key = executor.resolve_cache_key(
            context=context,
            messages=messages,
            prompt_version=PROMPT_VERSION,
            schema_version=SCHEMA_VERSION,
        )
        batches.append(
            {
                "batch_id": batch_id,
                "measurement_ids": [
                    item["measurement_id"] for item in batch_items
                ],
                "target_count": len(batch_items),
                "messages": messages,
                "route": TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS.value,
                "model_tier": "pro",
                "thinking": "medium",
                "canonical_request_sha256": _sha_bytes(_canonical_bytes(request)),
                "cache_key": cache_key,
                "serialized_input_tokens": serialized,
                "configured_max_output_tokens": decision.max_output_tokens,
                "worst_case_json_tokens": min(6000, 650 * len(batch_items)),
            }
        )
    if len(batches) > MAX_NEW_CALLS:
        raise RuntimeError("Stage4B-2 provider call plan exceeds eight calls")
    return {
        "version": f"{VERSION}-execution-proposal-v1",
        "document_id": DOCUMENT_ID,
        "provider_required_measurement_ids": [
            item["measurement_id"] for item in provider_items
        ],
        "provider_required_count": len(provider_items),
        "batch_count": len(batches),
        "route_distribution": {"pro_medium": len(batches)},
        "exact_serialized_input_tokens": sum(
            int(batch["serialized_input_tokens"]) for batch in batches
        ),
        "max_new_provider_calls": MAX_NEW_CALLS,
        "cumulative_hard_limits": {
            "provider_calls": MAX_CALLS,
            "input_tokens": MAX_INPUT,
            "output_tokens": MAX_OUTPUT,
        },
        "batches": batches,
    }


def plan() -> dict[str, Any]:
    snapshot = _freeze_inputs()
    matrix, summary = build_conflict_matrix()
    proposal = build_execution_proposal(matrix)
    gate = validate_dependency_consistency(matrix=matrix)
    REVISION_DIR.mkdir(parents=True, exist_ok=True)
    _write_once(REVISION_DIR / "stage4b2_input_snapshot.json", snapshot)
    _write_jsonl(REVISION_DIR / "method_dependency_conflict_matrix.jsonl", matrix)
    _write_once(REVISION_DIR / "method_dependency_conflict_summary.json", summary)
    _write_once(
        REVISION_DIR / "method_dependency_execution_proposal.json", proposal
    )
    _write_once(REVISION_DIR / "dependency_consistency_gate.json", gate)
    _write_once(
        REVISION_DIR / "stage4b2_additive_review_contract.json",
        additive_review_contract(),
    )
    return {
        "status": "planned",
        "provider_calls": 0,
        "input_snapshot_sha256": _sha_file(
            REVISION_DIR / "stage4b2_input_snapshot.json"
        ),
        "matrix_sha256": _sha_file(
            REVISION_DIR / "method_dependency_conflict_matrix.jsonl"
        ),
        "proposal_sha256": _sha_file(
            REVISION_DIR / "method_dependency_execution_proposal.json"
        ),
        "summary": summary,
        "proposal": {
            "batch_count": proposal["batch_count"],
            "route_distribution": proposal["route_distribution"],
            "serialized_input_tokens": proposal["exact_serialized_input_tokens"],
        },
    }


def _update_ledger(delta: dict[str, int]) -> dict[str, int]:
    current = cast(dict[str, Any], _read_json(LEDGER_PATH))
    updated = {
        **current,
        "provider_calls": int(current.get("provider_calls") or 0)
        + int(delta["billable_calls"]),
        "input_tokens": int(current.get("input_tokens") or 0)
        + int(delta["input_tokens"]),
        "output_tokens": int(current.get("output_tokens") or 0)
        + int(delta["output_tokens"]),
    }
    if (
        updated["provider_calls"] > MAX_CALLS
        or updated["input_tokens"] > MAX_INPUT
        or updated["output_tokens"] > MAX_OUTPUT
    ):
        raise RuntimeError("Stage4B-2 cumulative budget exceeded")
    _atomic_write(LEDGER_PATH, updated)
    return {
        "provider_calls": int(updated["provider_calls"]),
        "input_tokens": int(updated["input_tokens"]),
        "output_tokens": int(updated["output_tokens"]),
    }


def _validate_llm_suggestion(
    suggestion: MethodDependencySuggestion,
    target: dict[str, Any],
) -> dict[str, Any]:
    allowed_methods = set(target["allowed_method_ids"])
    original_method = str(target["allowed_original_method_id"])
    allowed_evidence = set(target["allowed_evidence_ids"])
    errors: list[str] = []
    if suggestion.suggested_resolution == "relink_method":
        if suggestion.selected_test_method_id not in allowed_methods:
            errors.append("selected_method_not_in_accepted_whitelist")
    elif suggestion.suggested_resolution == "restore_original_method":
        if suggestion.selected_test_method_id not in {None, original_method}:
            errors.append("restore_method_id_mismatch")
    elif suggestion.selected_test_method_id is not None:
        errors.append("unresolved_must_not_select_method")
    if not set(suggestion.evidence_ids) <= allowed_evidence:
        errors.append("evidence_outside_whitelist")
    return {
        **suggestion.model_dump(mode="json"),
        "llm_status": (
            "llm_suggested" if not errors else "rejected_by_validator"
        ),
        "python_validation_errors": errors,
        "human_decision_modified": False,
    }


def execute() -> dict[str, Any]:
    if not (
        REVISION_DIR / "method_dependency_execution_proposal.json"
    ).is_file():
        plan()
    proposal = cast(
        dict[str, Any],
        _read_json(REVISION_DIR / "method_dependency_execution_proposal.json"),
    )
    snapshot = _freeze_inputs(require_baseline=False)
    frozen_snapshot = _read_json(REVISION_DIR / "stage4b2_input_snapshot.json")
    structural_mismatches = {
        name: {
            "frozen": frozen_snapshot["files"][name]["sha256"],
            "current": snapshot["files"][name]["sha256"],
        }
        for name in frozen_snapshot["files"]
        if name != "ledger"
        and frozen_snapshot["files"][name]["sha256"]
        != snapshot["files"][name]["sha256"]
    }
    if structural_mismatches:
        raise RuntimeError(
            f"Stage4B-2 frozen input changed before provider call: {structural_mismatches}"
        )
    if RUN_LOCK.exists():
        raise RuntimeError("Concurrent Stage4B-2 execution rejected")
    _atomic_write(
        RUN_LOCK,
        {"document_id": DOCUMENT_ID, "pid": os.getpid(), "version": VERSION},
    )
    checkpoint_path = REVISION_DIR / "stage4b2_execution_checkpoint.json"
    checkpoint: dict[str, Any] = (
        cast(dict[str, Any], _read_json(checkpoint_path))
        if checkpoint_path.is_file()
        else {
            "version": f"{VERSION}-checkpoint-v1",
            "proposal_sha256": _sha_file(
                REVISION_DIR / "method_dependency_execution_proposal.json"
            ),
            "completed_batches": {},
            "failed_batches": {},
            "suggestions": {},
            "provider_attempts": 0,
        }
    )
    current = _ledger()
    expected = cast(dict[str, int], checkpoint.get("ledger_after") or BASELINE)
    if current != expected:
        RUN_LOCK.unlink(missing_ok=True)
        raise RuntimeError(f"Stage4B-2 ledger changed outside checkpoint: {current}")
    settings = Settings().model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            "deepseek_routing_cache_dir": REVISION_DIR / "cache",
            "deepseek_routing_usage_path": REVISION_DIR / "routing_usage.csv",
            "deepseek_max_retries": 0,
            "deepseek_repair_retries": 0,
        }
    )
    raw = RawCapturingRoutedProvider(
        DeepSeekClient(settings, MockLLMClient()),
        capture_root=REVISION_DIR / "raw_provider_responses",
        forbidden_secrets=(settings.deepseek_api_key or "",),
    )
    budgeted = BudgetedRoutedProvider(
        raw,
        RealAPIBudget(
            max_billable_calls=min(
                MAX_NEW_CALLS - int(checkpoint["provider_attempts"]),
                MAX_CALLS - current["provider_calls"],
            ),
            max_input_tokens=MAX_INPUT - current["input_tokens"],
            max_output_tokens=MAX_OUTPUT - current["output_tokens"],
        ),
    )
    executor = create_routed_executor(settings, provider=budgeted)
    previous = budgeted.snapshot()
    try:
        for batch in cast(list[dict[str, Any]], proposal["batches"]):
            batch_id = str(batch["batch_id"])
            if batch_id in checkpoint["completed_batches"]:
                continue
            targets = {
                str(item["measurement_id"]): item
                for item in json.loads(batch["messages"][1]["content"])["targets"]
            }
            context = _context(
                batch_id, int(batch["serialized_input_tokens"])
            )
            decision = executor.router.route(context)
            request = build_provider_request(
                decision,
                _with_response_schema(
                    batch["messages"], MethodDependencySuggestionBatch
                ),
            )
            if _sha_bytes(_canonical_bytes(request)) != batch[
                "canonical_request_sha256"
            ]:
                raise RuntimeError(f"Stage4B-2 request hash changed: {batch_id}")
            cache_key = executor.resolve_cache_key(
                context=context,
                messages=batch["messages"],
                prompt_version=PROMPT_VERSION,
                schema_version=SCHEMA_VERSION,
            )
            if cache_key != batch["cache_key"]:
                raise RuntimeError(f"Stage4B-2 cache key changed: {batch_id}")
            raw.bind(
                RawCaptureContext(
                    document_id=DOCUMENT_ID,
                    execution_unit_id=batch_id,
                    attempt_id=f"{batch_id}-attempt-1",
                    canonical_request_sha256=batch[
                        "canonical_request_sha256"
                    ],
                    cache_key=cache_key,
                    provider="deepseek",
                    model=str(decision.model_name),
                    route={
                        "task_type": batch["route"],
                        "model_tier": decision.model_tier.value,
                    },
                    thinking={
                        "mode": decision.thinking_mode.value,
                        "reasoning_effort": decision.reasoning_effort,
                    },
                )
            )
            try:
                result = executor.execute(
                    context=context,
                    messages=batch["messages"],
                    response_model=MethodDependencySuggestionBatch,
                    prompt_version=PROMPT_VERSION,
                    schema_version=SCHEMA_VERSION,
                    allow_model_fallback=False,
                )
                parsed = MethodDependencySuggestionBatch.model_validate(
                    result.parsed_result
                )
                returned = [item.measurement_id for item in parsed.items]
                if (
                    len(returned) != len(set(returned))
                    or set(returned) != set(batch["measurement_ids"])
                ):
                    raise ValueError("Stage4B-2 measurement coverage mismatch")
                validated = [
                    _validate_llm_suggestion(
                        item, targets[item.measurement_id]
                    )
                    for item in parsed.items
                ]
                for item in validated:
                    checkpoint["suggestions"][item["measurement_id"]] = item
                checkpoint["completed_batches"][batch_id] = {
                    "measurement_ids": batch["measurement_ids"],
                    "raw_capture": raw.last_capture,
                    "cache_hit": result.cache_hit,
                    "result_sha256": _sha_bytes(_canonical_bytes(validated)),
                }
                checkpoint["failed_batches"].pop(batch_id, None)
            except Exception as exc:  # noqa: BLE001
                checkpoint["failed_batches"][batch_id] = {
                    "measurement_ids": batch["measurement_ids"],
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:1000],
                    "raw_capture": raw.last_capture,
                }
                for measurement_id in batch["measurement_ids"]:
                    checkpoint["suggestions"][measurement_id] = {
                        "measurement_id": measurement_id,
                        "suggested_resolution": "unresolved",
                        "selected_test_method_id": None,
                        "evidence_ids": [],
                        "reason": f"Provider batch failed: {type(exc).__name__}",
                        "confidence": 0.0,
                        "llm_status": "unresolved",
                        "python_validation_errors": [str(exc)[:500]],
                        "human_decision_modified": False,
                    }
            snapshot_after = budgeted.snapshot()
            delta = {
                key: int(snapshot_after[key]) - int(previous[key])
                for key in ("billable_calls", "input_tokens", "output_tokens")
            }
            ledger_after = _update_ledger(delta)
            checkpoint["provider_attempts"] += delta["billable_calls"]
            checkpoint["ledger_after"] = ledger_after
            checkpoint["last_batch_id"] = batch_id
            _atomic_write(checkpoint_path, checkpoint)
            previous = snapshot_after
        checkpoint["completed"] = True
        _atomic_write(checkpoint_path, checkpoint)
    finally:
        RUN_LOCK.unlink(missing_ok=True)
    _write_jsonl(
        REVISION_DIR / "llm_method_dependency_suggestions.jsonl",
        list(checkpoint["suggestions"].values()),
    )
    return {
        "status": "completed",
        "provider_attempts": checkpoint["provider_attempts"],
        "completed_batches": len(checkpoint["completed_batches"]),
        "failed_batches": len(checkpoint["failed_batches"]),
        "ledger": checkpoint["ledger_after"],
        "suggestion_count": len(checkpoint["suggestions"]),
    }


def build_workbook_payload() -> dict[str, Any]:
    _write_once(
        REVISION_DIR / "stage4b2_additive_review_contract.json",
        additive_review_contract(),
    )
    matrix = _read_jsonl(REVISION_DIR / "method_dependency_conflict_matrix.jsonl")
    suggestions = {
        str(item["measurement_id"]): item
        for item in (
            _read_jsonl(REVISION_DIR / "llm_method_dependency_suggestions.jsonl")
            if (
                REVISION_DIR / "llm_method_dependency_suggestions.jsonl"
            ).is_file()
            else []
        )
    }
    catalog = _evidence_index()
    reviewed = _package(ROUNDTRIP_DIR / "reviewed_document_package.json")
    accepted_methods = [
        {
            "test_method_id": method.test_method_id,
            "property_code": method.canonical_property_code,
            "property_name": method.property_name,
            "conditioning_state": str(_enum_value(method.conditioning_state)),
            "conditioning_medium": method.conditioning_medium,
            "conditioning_duration": method.conditioning_duration,
            "substrate_pair": "; ".join(method.substrate_pair),
            "test_rate": method.test_rate,
            "peel_angle": method.peel_angle,
            "temperature": method.test_temperature or method.temperature_c,
            "standard": method.standard_canonical or method.standard,
            "evidence_ids": ";".join(method.evidence_ids),
            "human_decision": "accept",
        }
        for method in reviewed.test_methods
    ]
    rows: list[dict[str, Any]] = []
    required_evidence_ids: set[str] = set()
    for item in matrix:
        required_evidence_ids.update(item["measurement_evidence_ids"])
        required_evidence_ids.update(item["original_method_evidence_ids"])
        for candidate in item["accepted_test_method_candidates"]:
            required_evidence_ids.update(candidate["identity"]["evidence_ids"])
        llm = suggestions.get(item["measurement_id"]) or {}
        rows.append(
            {
                "measurement_id": item["measurement_id"],
                "property_code": item["property_code"],
                "raw_value": item["raw_value"],
                "raw_unit": item["raw_unit"],
                "normalized_value": item["normalized_value"],
                "normalized_unit": item["normalized_unit"],
                "sample_id": item["sample_id"],
                "sample_human_decision": item["sample_human_decision"],
                "measurement_human_decision_round1": "accept",
                "original_test_method_id": item["original_test_method_id"],
                "original_method_human_decision_round1": "reject",
                "original_method_reviewer_comment": item[
                    "original_method_reviewer_comment"
                ],
                "original_method_identity": json.dumps(
                    {
                        key: value
                        for key, value in item[
                            "original_method_identity"
                        ].items()
                        if key != "evidence_ids"
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "measurement_evidence_ids": ";".join(
                    item["measurement_evidence_ids"]
                ),
                "original_method_evidence_ids": ";".join(
                    item["original_method_evidence_ids"]
                ),
                "python_classification": item["classification"],
                "python_exact_replacement_suggestion": item[
                    "exact_replacement_suggestion"
                ],
                "python_unique_compatible_candidate": item[
                    "unique_compatible_candidate_id"
                ],
                "candidate_comparison_summary": json.dumps(
                    [
                        {
                            "test_method_id": candidate["test_method_id"],
                            "matching_fields": candidate["comparison"][
                                "matching_fields"
                            ],
                            "different_fields": candidate["comparison"][
                                "different_fields"
                            ],
                            "conflicting_fields": candidate["comparison"][
                                "conflicting_fields"
                            ],
                        }
                        for candidate in item["accepted_test_method_candidates"]
                    ],
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "llm_suggested_resolution": llm.get(
                    "suggested_resolution"
                ),
                "llm_suggested_test_method_id": llm.get(
                    "selected_test_method_id"
                ),
                "llm_suggested_evidence_ids": ";".join(
                    llm.get("evidence_ids") or []
                ),
                "llm_reason": llm.get("reason"),
                "llm_confidence": llm.get("confidence"),
                "llm_status": llm.get("llm_status"),
                "downstream_derived_feature_impact": (
                    f"direct={item['downstream_derived_feature_impact']['direct_input_feature_count']};"
                    f"same_sample={item['downstream_derived_feature_impact']['same_sample_feature_count']};"
                    "no formula input changes"
                ),
                "dependency_issue_code": "human_decision_dependency_conflict",
                "resolution_decision": None,
                "replacement_test_method_id": None,
                "replacement_evidence_ids": None,
                "reviewer_comment": None,
            }
        )
    evidence_rows = [
        {
            key: catalog[evidence_id].get(key)
            for key in (
                "evidence_id",
                "document_id",
                "page",
                "table_id",
                "cell_ref",
                "header_path",
                "source_quote",
                "locator_type",
                "parse_method",
                "index_status",
            )
        }
        for evidence_id in sorted(required_evidence_ids)
        if evidence_id in catalog
    ]
    snapshot = _read_json(REVISION_DIR / "stage4b2_input_snapshot.json")
    proposal = _read_json(
        REVISION_DIR / "method_dependency_execution_proposal.json"
    )
    payload = {
        "version": f"{VERSION}-workbook-payload-v1",
        "document_id": DOCUMENT_ID,
        "conflicts": rows,
        "accepted_methods": accepted_methods,
        "evidence_index": evidence_rows,
        "manifest": {
            "document_id": DOCUMENT_ID,
            "revision": VERSION,
            "input_snapshot_sha256": _sha_file(
                REVISION_DIR / "stage4b2_input_snapshot.json"
            ),
            "conflict_matrix_sha256": _sha_file(
                REVISION_DIR / "method_dependency_conflict_matrix.jsonl"
            ),
            "execution_proposal_sha256": _sha_file(
                REVISION_DIR / "method_dependency_execution_proposal.json"
            ),
            "additive_review_contract_sha256": _sha_file(
                REVISION_DIR / "stage4b2_additive_review_contract.json"
            ),
            "stage4b1_reviewed_package_sha256": snapshot["files"][
                "reviewed_package"
            ]["sha256"],
            "stage4b1_decision_report_sha256": snapshot["files"][
                "decision_report"
            ]["sha256"],
            "stage4b1_reconciliation_report_sha256": snapshot["files"][
                "reconciliation_report"
            ]["sha256"],
            "stage3b_report_sha256": snapshot["files"]["stage3b_report"][
                "sha256"
            ],
            "stage3c_report_sha256": snapshot["files"]["stage3c_report"][
                "sha256"
            ],
            "ledger_before": BASELINE,
            "ledger_after_suggestions": _ledger(),
            "provider_batch_count": proposal["batch_count"],
            "human_overlay_imported": False,
            "prior_human_decisions_mutated": False,
            "contract_version": CONTRACT_VERSION,
        },
    }
    _atomic_write(REVISION_DIR / "stage4b2_workbook_payload.json", payload)
    impact = {
        "version": f"{VERSION}-impact-report-v1",
        "document_id": DOCUMENT_ID,
        "conflict_count": 16,
        "classification_counts": dict(
            Counter(item["classification"] for item in matrix)
        ),
        "llm_suggestion_counts": dict(
            Counter(
                str(item.get("suggested_resolution") or "none")
                for item in suggestions.values()
            )
        ),
        "formal_measurements_before_stage4b2": 0,
        "formal_measurements_after_stage4b2": 0,
        "stage4b2_decisions_imported": 0,
        "direct_derived_feature_impacts": sum(
            item["downstream_derived_feature_impact"][
                "direct_input_feature_count"
            ]
            for item in matrix
        ),
        "same_sample_derived_features_flagged": len(
            {
                feature_id
                for item in matrix
                for feature_id in item["downstream_derived_feature_impact"][
                    "same_sample_feature_ids"
                ]
            }
        ),
        "human_decisions_mutated": False,
        "dependency_gate": validate_dependency_consistency(matrix=matrix),
        "provider_calls_added": _ledger()["provider_calls"]
        - BASELINE["provider_calls"],
        "provider_batches_completed": len(
            _read_json(
                REVISION_DIR / "stage4b2_execution_checkpoint.json"
            ).get("completed_batches", {})
        ),
        "transport_recovery_attempts": max(
            0,
            _ledger()["provider_calls"]
            - BASELINE["provider_calls"]
            - int(proposal["batch_count"]),
        ),
        "raw_capture_success_count": len(
            list((REVISION_DIR / "raw_provider_responses").glob("*/*.json"))
        ),
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
    }
    _atomic_write(REVISION_DIR / "stage4b2_impact_report.json", impact)
    return payload


def validate_workbook(path: Path = OUTPUT_WORKBOOK) -> dict[str, Any]:
    payload = _read_json(REVISION_DIR / "stage4b2_workbook_payload.json")
    workbook = load_workbook(path, read_only=False, data_only=False)
    issues: list[dict[str, Any]] = []
    expected_sheets = {
        "Review_Summary",
        "Method_Dependency_Review",
        "Accepted_Methods",
        "Evidence_Index",
        "__Manifest",
    }
    if set(workbook.sheetnames) != expected_sheets:
        issues.append(
            {
                "issue_code": "sheet_set_mismatch",
                "actual": workbook.sheetnames,
                "expected": sorted(expected_sheets),
            }
        )
    sheet = workbook["Method_Dependency_Review"]
    headers = {
        str(cell.value): index
        for index, cell in enumerate(sheet[1], start=1)
        if cell.value
    }
    if sheet.max_row - 1 != 16:
        issues.append(
            {
                "issue_code": "conflict_row_count_mismatch",
                "actual": sheet.max_row - 1,
            }
        )
    human_columns = (
        "resolution_decision",
        "replacement_test_method_id",
        "replacement_evidence_ids",
        "reviewer_comment",
    )
    for row_index in range(2, sheet.max_row + 1):
        for column in human_columns:
            if sheet.cell(row_index, headers[column]).value not in (None, ""):
                issues.append(
                    {
                        "issue_code": "stage4b2_human_column_not_blank",
                        "cell": sheet.cell(row_index, headers[column]).coordinate,
                    }
                )
    manifest_sheet = workbook["__Manifest"]
    manifest_values = {
        str(manifest_sheet.cell(row, 1).value): manifest_sheet.cell(row, 2).value
        for row in range(2, manifest_sheet.max_row + 1)
    }
    for key, expected in payload["manifest"].items():
        actual = manifest_values.get(key)
        expected_text = (
            json.dumps(
                expected,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            if isinstance(expected, (dict, list))
            else expected
        )
        if actual != expected_text:
            issues.append(
                {
                    "issue_code": "manifest_value_mismatch",
                    "key": key,
                    "actual": actual,
                    "expected": expected_text,
                }
            )
    evidence_sheet = workbook["Evidence_Index"]
    if evidence_sheet.max_row - 1 != len(payload["evidence_index"]):
        issues.append({"issue_code": "evidence_index_row_count_mismatch"})
    return {
        "version": f"{VERSION}-workbook-validation-v1",
        "document_id": DOCUMENT_ID,
        "valid": not issues,
        "status": "valid" if not issues else "invalid",
        "workbook_path": str(path),
        "workbook_sha256": _sha_file(path),
        "conflict_rows": sheet.max_row - 1,
        "evidence_rows": evidence_sheet.max_row - 1,
        "human_fields_blank": not any(
            item["issue_code"] == "stage4b2_human_column_not_blank"
            for item in issues
        ),
        "prior_human_decisions_read_only": True,
        "issues": issues,
        "provider_calls": 0,
    }


def _write_validation_artifacts(validation: dict[str, Any]) -> dict[str, Any]:
    validation_path = REVISION_DIR / "stage4b2_workbook_validation.json"
    _atomic_write(validation_path, validation)
    manifest = {
        "version": f"{VERSION}-artifact-manifest-v1",
        "document_id": DOCUMENT_ID,
        "status": "valid" if validation["valid"] else "invalid",
        "append_only": True,
        "human_overlay_imported": False,
        "prior_human_decisions_mutated": False,
        "inputs": {
            "stage4b2_input_snapshot_sha256": _sha_file(
                REVISION_DIR / "stage4b2_input_snapshot.json"
            ),
            "conflict_matrix_sha256": _sha_file(
                REVISION_DIR / "method_dependency_conflict_matrix.jsonl"
            ),
            "execution_proposal_sha256": _sha_file(
                REVISION_DIR / "method_dependency_execution_proposal.json"
            ),
            "additive_contract_sha256": _sha_file(
                REVISION_DIR / "stage4b2_additive_review_contract.json"
            ),
        },
        "outputs": {
            "suggestions_sha256": _sha_file(
                REVISION_DIR / "llm_method_dependency_suggestions.jsonl"
            ),
            "workbook_payload_sha256": _sha_file(
                REVISION_DIR / "stage4b2_workbook_payload.json"
            ),
            "impact_report_sha256": _sha_file(
                REVISION_DIR / "stage4b2_impact_report.json"
            ),
            "workbook_sha256": validation["workbook_sha256"],
            "workbook_validation_sha256": _sha_file(validation_path),
        },
        "ledger": _ledger(),
        "provider_calls_added": _ledger()["provider_calls"]
        - BASELINE["provider_calls"],
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
    }
    _atomic_write(REVISION_DIR / "stage4b2_artifact_manifest.json", manifest)
    return manifest


def finalize() -> dict[str, Any]:
    payload = build_workbook_payload()
    return {
        "status": "payload_ready",
        "payload_path": str(REVISION_DIR / "stage4b2_workbook_payload.json"),
        "conflict_count": len(payload["conflicts"]),
        "evidence_count": len(payload["evidence_index"]),
        "provider_calls_added": _ledger()["provider_calls"]
        - BASELINE["provider_calls"],
    }


def resume() -> dict[str, Any]:
    before_ledger = _sha_file(LEDGER_PATH)
    files = [
        REVISION_DIR / "stage4b2_input_snapshot.json",
        REVISION_DIR / "method_dependency_conflict_matrix.jsonl",
        REVISION_DIR / "method_dependency_execution_proposal.json",
        REVISION_DIR / "stage4b2_workbook_payload.json",
        REVISION_DIR / "stage4b2_impact_report.json",
        REVISION_DIR / "stage4b2_workbook_validation.json",
        REVISION_DIR / "stage4b2_artifact_manifest.json",
        OUTPUT_WORKBOOK,
    ]
    before = {str(path): _sha_file(path) for path in files}
    validation = validate_workbook()
    after = {str(path): _sha_file(path) for path in files}
    proof = {
        "version": f"{VERSION}-resume-proof-v1",
        "document_id": DOCUMENT_ID,
        "resumed": validation["valid"],
        "provider_calls_added": 0,
        "ledger_sha_unchanged": before_ledger == _sha_file(LEDGER_PATH),
        "artifact_hashes_unchanged": before == after,
        "workbook_validation_valid": validation["valid"],
    }
    _atomic_write(REVISION_DIR / "stage4b2_resume_proof.json", proof)
    return proof


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=("plan", "execute", "finalize", "validate", "resume"),
    )
    args = parser.parse_args()
    if args.command == "plan":
        result = plan()
    elif args.command == "execute":
        result = execute()
    elif args.command == "finalize":
        result = finalize()
    elif args.command == "validate":
        result = validate_workbook()
        _write_validation_artifacts(result)
    else:
        result = resume()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    if result.get("valid") is False or result.get("resumed") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
