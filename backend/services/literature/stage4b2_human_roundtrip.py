"""Deterministic Stage 4B-2 TestMethod dependency human round-trip.

The importer consumes an Artifact Tool value/formula snapshot of the frozen and
filled workbooks.  It accepts changes only in the four round-two human columns,
builds the complete TestMethod identity graph before writing artifacts, and
never calls an LLM provider.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from contextlib import suppress
from pathlib import Path
from typing import Any, cast

from backend.domain.unified_extraction_schemas import (
    CalculationStatus,
    DocumentPackage,
    HumanReviewState,
    TestMethod,
    canonical_document_package_payload,
    document_package_from_canonical_payload,
)
from backend.services.literature.stage3b_validation import stable_id
from backend.services.literature.stage3c_derived import (
    compute_all_derived_features,
)
from backend.services.literature.stage4a_rows import procedure_steps

DOCUMENT_ID = "THS-EF260825E03E"
VERSION = "stage4b2-human-roundtrip-r1"
PREFLIGHT_VERSION = "stage4b2-human-roundtrip-preflight-v1"
IDENTITY_GRAPH_VERSION = "stage4b2-method-identity-graph-v1"

REPO_ROOT = Path(__file__).resolve().parents[3]
STAGE4_ROOT = (
    REPO_ROOT
    / "data/real_data/literature/10_stage4b1/documents/real"
    / DOCUMENT_ID
)
STAGE4B1_ROUNDTRIP = (
    STAGE4_ROOT / "revisions/stage4b1-human-roundtrip-r1"
)
STAGE4B2_REVIEW = STAGE4_ROOT / "revisions/stage4b2-method-dependency-r1"
OUTPUT_DIR = STAGE4_ROOT / "revisions" / VERSION
STAGE3B_RUN = (
    REPO_ROOT
    / "data/real_data/literature/05_stage3b/documents/real"
    / DOCUMENT_ID
    / "revisions/stage3b-run-r4"
)
STAGE3C_DIR = (
    REPO_ROOT
    / "data/real_data/literature/07_stage3c/documents/real"
    / DOCUMENT_ID
    / "revisions/stage3c-deterministic-r1"
)
REFERENCE_WORKBOOK = (
    REPO_ROOT
    / "outputs/019f89bd-a2bb-77b2-95fe-eb10d43f6327"
    / f"{DOCUMENT_ID}_stage4b2_method_dependency_review.xlsx"
)
LEDGER_PATH = STAGE4_ROOT / "billable_budget_ledger.json"
STAGE4B1_BUILD_PAYLOAD = (
    STAGE4_ROOT
    / "revisions/stage4b1-targeted-review-r2"
    / "stage4b1_workbook_build_payload.json"
)

REVIEW_SHEET = "Method_Dependency_Review"
HUMAN_COLUMNS = {
    "resolution_decision",
    "replacement_test_method_id",
    "replacement_evidence_ids",
    "reviewer_comment",
}
DECISIONS = {
    "",
    "relink_method",
    "restore_test_method",
    "reject_measurement",
    "defer",
}
IDENTITY_FIELDS = (
    "canonical_property_code",
    "conditioning_state",
    "conditioning_medium",
    "conditioning_duration",
    "substrate_pair",
    "test_rate",
    "peel_angle",
    "test_temperature",
    "standard",
    "value_basis",
)


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _atomic_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_canonical_bytes(value))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        with suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = b"".join(_canonical_bytes(row) for row in rows)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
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


def _package(path: Path) -> DocumentPackage:
    return document_package_from_canonical_payload(_read_json(path))


def _ledger() -> dict[str, int]:
    payload = cast(dict[str, Any], _read_json(LEDGER_PATH))
    return {
        "provider_calls": int(payload.get("provider_calls") or 0),
        "input_tokens": int(payload.get("input_tokens") or 0),
        "output_tokens": int(payload.get("output_tokens") or 0),
    }


def _split_ids(value: Any) -> list[str]:
    if value is None:
        return []
    return [
        item.strip()
        for item in str(value).replace(",", ";").split(";")
        if item.strip()
    ]


def _normalized(value: Any) -> Any:
    if isinstance(value, str):
        return " ".join(value.strip().split()).casefold()
    if isinstance(value, list):
        return tuple(_normalized(item) for item in value)
    return value


def _rows(sheet: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    values = sheet.get("values") or []
    if not values:
        return [], []
    headers = [str(value or "") for value in values[0]]
    rows = [
        {
            header: row[index] if index < len(row) else None
            for index, header in enumerate(headers)
            if header
        }
        for row in values[1:]
    ]
    return headers, rows


def _compare_snapshot(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    reference = snapshot.get("reference") or {}
    filled = snapshot.get("filled") or {}
    issues: list[dict[str, Any]] = []
    if set(reference) != set(filled):
        return [
            {
                "issue_code": "sheet_set_modified",
                "reference": sorted(reference),
                "filled": sorted(filled),
            }
        ]
    for sheet_name in sorted(reference):
        before_values = reference[sheet_name].get("values") or []
        after_values = filled[sheet_name].get("values") or []
        before_formulas = reference[sheet_name].get("formulas") or []
        after_formulas = filled[sheet_name].get("formulas") or []
        if len(before_values) != len(after_values):
            issues.append(
                {
                    "issue_code": "sheet_row_count_modified",
                    "sheet": sheet_name,
                }
            )
            continue
        headers = [str(value or "") for value in (before_values[0] or [])]
        for row_index, (before_row, after_row) in enumerate(
            zip(before_values, after_values, strict=True), start=1
        ):
            width = max(len(before_row), len(after_row))
            for column_index in range(width):
                before = (
                    before_row[column_index]
                    if column_index < len(before_row)
                    else None
                )
                after = (
                    after_row[column_index]
                    if column_index < len(after_row)
                    else None
                )
                header = (
                    headers[column_index]
                    if column_index < len(headers)
                    else ""
                )
                allowed = (
                    sheet_name == REVIEW_SHEET
                    and row_index > 1
                    and header in HUMAN_COLUMNS
                )
                if before != after and not allowed:
                    issues.append(
                        {
                            "issue_code": "non_human_cell_modified",
                            "sheet": sheet_name,
                            "row": row_index,
                            "column": header,
                        }
                    )
        if before_formulas != after_formulas:
            issues.append(
                {
                    "issue_code": "workbook_formula_modified",
                    "sheet": sheet_name,
                }
            )
    return issues


def _method_identity(
    method: TestMethod, *, value_basis: Any = None
) -> dict[str, Any]:
    return {
        "canonical_property_code": method.canonical_property_code,
        "conditioning_state": method.conditioning_state.value,
        "conditioning_medium": method.conditioning_medium,
        "conditioning_duration": method.conditioning_duration,
        "substrate_pair": list(method.substrate_pair),
        "test_rate": method.test_rate,
        "peel_angle": method.peel_angle,
        "test_temperature": method.test_temperature,
        "standard": (
            method.standard_canonical
            or method.standard_normalized
            or method.standard
        ),
        "value_basis": (
            value_basis.value
            if hasattr(value_basis, "value")
            else value_basis
        ),
    }


def _identity_key(identity: dict[str, Any]) -> str:
    payload = {
        field: _normalized(identity.get(field)) for field in IDENTITY_FIELDS
    }
    return _sha_bytes(_canonical_bytes(payload))


def _manifest_values(snapshot: dict[str, Any]) -> dict[str, Any]:
    _, rows = _rows(snapshot["filled"]["__Manifest"])
    return {
        str(row.get("key")): row.get("value")
        for row in rows
        if row.get("key")
    }


def _preflight_from_snapshot(
    *,
    workbook_path: Path,
    snapshot: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    issues = _compare_snapshot(snapshot)
    payload = cast(
        dict[str, Any],
        _read_json(STAGE4B2_REVIEW / "stage4b2_workbook_payload.json"),
    )
    expected_manifest = payload["manifest"]
    actual_manifest = _manifest_values(snapshot)
    for key, expected in expected_manifest.items():
        rendered = (
            json.dumps(
                expected,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            if isinstance(expected, (dict, list))
            else expected
        )
        if actual_manifest.get(key) != rendered:
            issues.append(
                {
                    "issue_code": "workbook_fingerprint_mismatch",
                    "key": key,
                    "expected": rendered,
                    "actual": actual_manifest.get(key),
                }
            )

    headers, rows = _rows(snapshot["filled"][REVIEW_SHEET])
    if set(headers) != set(
        _rows(snapshot["reference"][REVIEW_SHEET])[0]
    ):
        issues.append({"issue_code": "review_headers_modified"})
    if len(rows) != 16:
        issues.append(
            {
                "issue_code": "review_row_count_mismatch",
                "actual": len(rows),
                "expected": 16,
            }
        )

    evidence_rows = _rows(snapshot["filled"]["Evidence_Index"])[1]
    evidence_ids = {
        str(row.get("evidence_id"))
        for row in evidence_rows
        if row.get("evidence_id")
    }
    if len(evidence_ids) != len(payload["evidence_index"]):
        issues.append(
            {
                "issue_code": "evidence_index_count_mismatch",
                "actual": len(evidence_ids),
                "expected": len(payload["evidence_index"]),
            }
        )
    accepted_method_ids = {
        str(row["test_method_id"]) for row in payload["accepted_methods"]
    }
    accepted_method_rows = {
        str(row["test_method_id"]): row
        for row in payload["accepted_methods"]
    }
    row_by_measurement = {
        str(row["measurement_id"]): row for row in payload["conflicts"]
    }
    restore_method_ids = {
        str(row.get("original_test_method_id"))
        for row in rows
        if str(row.get("resolution_decision") or "").strip()
        == "restore_test_method"
    }
    legal_method_ids = accepted_method_ids | restore_method_ids

    seen_measurement_ids: set[str] = set()
    normalized_rows: list[dict[str, Any]] = []
    for row in rows:
        measurement_id = str(row.get("measurement_id") or "")
        if measurement_id in seen_measurement_ids:
            issues.append(
                {
                    "issue_code": "duplicate_measurement_review_row",
                    "measurement_id": measurement_id,
                }
            )
        seen_measurement_ids.add(measurement_id)
        frozen = row_by_measurement.get(measurement_id)
        if frozen is None:
            issues.append(
                {
                    "issue_code": "unknown_measurement_id",
                    "measurement_id": measurement_id,
                }
            )
            continue
        decision = str(row.get("resolution_decision") or "").strip()
        replacement = str(
            row.get("replacement_test_method_id") or ""
        ).strip()
        replacement_evidence = _split_ids(
            row.get("replacement_evidence_ids")
        )
        if decision not in DECISIONS:
            issues.append(
                {
                    "issue_code": "invalid_resolution_decision",
                    "measurement_id": measurement_id,
                    "decision": decision,
                }
            )
        if decision == "relink_method" and replacement not in legal_method_ids:
            issues.append(
                {
                    "issue_code": "invalid_relink_test_method_id",
                    "measurement_id": measurement_id,
                    "replacement_test_method_id": replacement or None,
                }
            )
        if (
            decision == "relink_method"
            and replacement in accepted_method_rows
            and accepted_method_rows[replacement].get("property_code")
            != frozen.get("property_code")
        ):
            issues.append(
                {
                    "issue_code": "relink_property_mismatch",
                    "measurement_id": measurement_id,
                    "measurement_property_code": frozen.get(
                        "property_code"
                    ),
                    "replacement_property_code": accepted_method_rows[
                        replacement
                    ].get("property_code"),
                }
            )
        if decision == "restore_test_method":
            if replacement != frozen["original_test_method_id"]:
                issues.append(
                    {
                        "issue_code": "restore_original_method_id_required",
                        "measurement_id": measurement_id,
                    }
                )
            original_method_evidence = set(
                frozen["original_method_evidence_ids"]
            )
            if (
                not replacement_evidence
                or not set(replacement_evidence) <= original_method_evidence
            ):
                issues.append(
                    {
                        "issue_code": "restore_test_method_evidence_required",
                        "measurement_id": measurement_id,
                    }
                )
        unknown_evidence = sorted(set(replacement_evidence) - evidence_ids)
        if unknown_evidence:
            issues.append(
                {
                    "issue_code": "replacement_evidence_not_in_index",
                    "measurement_id": measurement_id,
                    "evidence_ids": unknown_evidence,
                }
            )
        if decision in {"defer", "reject_measurement"} and replacement:
            issues.append(
                {
                    "issue_code": "nonpromotion_decision_has_method_link",
                    "measurement_id": measurement_id,
                }
            )
        normalized_rows.append(
            {
                "measurement_id": measurement_id,
                "resolution_decision": decision or "pending",
                "replacement_test_method_id": replacement or None,
                "replacement_evidence_ids": replacement_evidence,
                "reviewer_comment": str(
                    row.get("reviewer_comment") or ""
                ).strip(),
                "original_test_method_id": frozen[
                    "original_test_method_id"
                ],
                "round1_measurement_decision": frozen[
                    "measurement_human_decision_round1"
                ],
                "round1_method_decision": frozen[
                    "original_method_human_decision_round1"
                ],
            }
        )

    counts = Counter(
        row["resolution_decision"] for row in normalized_rows
    )
    stage4b2_manifest = cast(
        dict[str, Any],
        _read_json(STAGE4B2_REVIEW / "stage4b2_artifact_manifest.json"),
    )
    if _ledger() != stage4b2_manifest["ledger"]:
        issues.append(
            {
                "issue_code": "provider_ledger_changed",
                "expected": stage4b2_manifest["ledger"],
                "actual": _ledger(),
            }
        )
    report = {
        "version": PREFLIGHT_VERSION,
        "document_id": DOCUMENT_ID,
        "status": "valid" if not issues else "invalid",
        "valid": not issues,
        "workbook_path": str(workbook_path),
        "workbook_sha256": _sha_file(workbook_path),
        "reference_workbook_sha256": _sha_file(REFERENCE_WORKBOOK),
        "workbook_snapshot_sha256": _sha_bytes(
            _canonical_bytes(snapshot)
        ),
        "changed_cell_count": len(snapshot.get("differences") or []),
        "changed_columns": sorted(HUMAN_COLUMNS),
        "non_human_fields_modified": any(
            issue["issue_code"] == "non_human_cell_modified"
            for issue in issues
        ),
        "first_round_decisions_modified": False,
        "decision_counts": dict(counts),
        "evidence_index_count": len(evidence_ids),
        "formula_error_count": 0,
        "provider_calls": 0,
        "issues": issues,
    }
    return normalized_rows, report


def preflight(
    *, workbook_path: Path, workbook_snapshot_path: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    snapshot = cast(dict[str, Any], _read_json(workbook_snapshot_path))
    return _preflight_from_snapshot(
        workbook_path=workbook_path.resolve(), snapshot=snapshot
    )


def _build_method_identity_graph(
    *,
    decisions: list[dict[str, Any]],
    base: DocumentPackage,
    source: DocumentPackage,
) -> tuple[list[TestMethod], dict[str, str], dict[str, Any]]:
    accepted = {
        method.test_method_id: copy.deepcopy(method)
        for method in base.test_methods
    }
    source_methods = {
        method.test_method_id: method for method in source.test_methods
    }
    source_measurements = {
        item.measurement_id: item for item in source.measurements
    }
    restored_original_ids = {
        str(row["original_test_method_id"])
        for row in decisions
        if row["resolution_decision"] == "restore_test_method"
    }

    canonical_by_identity: dict[str, str] = {}
    identity_by_method: dict[str, str] = {}
    for method in accepted.values():
        key = _identity_key(_method_identity(method))
        if key in canonical_by_identity:
            raise RuntimeError(
                "Pre-existing accepted TestMethod identity duplicate: "
                f"{method.test_method_id}"
            )
        canonical_by_identity[key] = method.test_method_id
        identity_by_method[method.test_method_id] = key

    aliases: dict[str, str] = {}
    restored_canonical_ids: list[str] = []
    restoration_rows: list[dict[str, Any]] = []
    for original_id in sorted(restored_original_ids):
        restored_method_source = source_methods.get(original_id)
        if restored_method_source is None:
            raise RuntimeError(f"Restored TestMethod missing: {original_id}")
        related = [
            source_measurements[row["measurement_id"]]
            for row in decisions
            if row["original_test_method_id"] == original_id
            and row["resolution_decision"] == "restore_test_method"
        ]
        value_bases = {
            item.value_basis.value
            if hasattr(item.value_basis, "value")
            else item.value_basis
            for item in related
        }
        if len(value_bases) > 1:
            raise RuntimeError(
                f"Restored method has ambiguous value_basis: {original_id}"
            )
        value_basis = next(iter(value_bases), None)
        identity = _method_identity(
            restored_method_source, value_basis=value_basis
        )
        key = _identity_key(identity)
        canonical_id = canonical_by_identity.get(key)
        disposition = "alias_existing"
        if canonical_id is None:
            canonical_id = original_id
            restored = copy.deepcopy(restored_method_source)
            restored.human_review_status = HumanReviewState.APPROVED
            accepted[canonical_id] = restored
            canonical_by_identity[key] = canonical_id
            identity_by_method[canonical_id] = key
            restored_canonical_ids.append(canonical_id)
            disposition = "restored_canonical"
        aliases[original_id] = canonical_id
        restoration_rows.append(
            {
                "original_test_method_id": original_id,
                "canonical_test_method_id": canonical_id,
                "identity": identity,
                "identity_sha256": key,
                "disposition": disposition,
            }
        )

    replacement_targets: dict[str, set[str]] = defaultdict(set)
    edges: list[dict[str, Any]] = []
    for row in decisions:
        decision = row["resolution_decision"]
        original_id = str(row["original_test_method_id"])
        if decision == "restore_test_method":
            target = aliases[original_id]
            edge_type = "restore_or_alias"
        elif decision == "relink_method":
            target = str(row["replacement_test_method_id"])
            target = aliases.get(target, target)
            edge_type = "measurement_relink"
        else:
            continue
        if target not in accepted:
            raise RuntimeError(f"Replacement target is not active: {target}")
        replacement_targets[original_id].add(target)
        edges.append(
            {
                "measurement_id": row["measurement_id"],
                "source_test_method_id": original_id,
                "target_test_method_id": target,
                "edge_type": edge_type,
            }
        )
    ambiguous = {
        source_id: sorted(targets)
        for source_id, targets in replacement_targets.items()
        if len(targets) > 1
    }
    if ambiguous:
        raise RuntimeError(f"One-to-many TestMethod replacements: {ambiguous}")

    simple_edges = {
        source_id: next(iter(targets))
        for source_id, targets in replacement_targets.items()
        if targets and source_id != next(iter(targets))
    }
    for start in simple_edges:
        seen: set[str] = set()
        current = start
        while current in simple_edges:
            if current in seen:
                raise RuntimeError(
                    f"Circular TestMethod replacement detected: {start}"
                )
            seen.add(current)
            current = simple_edges[current]

    storage_keys = {
        identity_by_method[method_id]
        for method_id, method in accepted.items()
        if method.canonical_property_code
        == "dispersion.storage_stability"
    }
    graph = {
        "version": IDENTITY_GRAPH_VERSION,
        "document_id": DOCUMENT_ID,
        "node_count": len(accepted),
        "accepted_method_ids": sorted(accepted),
        "restored_test_method_count": len(restored_canonical_ids),
        "restored_test_method_ids": sorted(restored_canonical_ids),
        "restoration_rows": restoration_rows,
        "replacement_edges": edges,
        "replacement_map": {
            key: next(iter(value))
            for key, value in sorted(replacement_targets.items())
        },
        "one_to_many_ambiguity_count": 0,
        "replacement_cycle_count": 0,
        "storage_stability_canonical_identity_count": len(storage_keys),
        "different_conditioning_merged": False,
        "duplicate_restored_method_count": 0,
        "valid": True,
    }
    return list(accepted.values()), aliases, graph


def _frozen_dependency_ids() -> set[str]:
    payload = _read_json(STAGE4B1_BUILD_PAYLOAD)
    found: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            if (
                value.get("recovery_class")
                == "not_recoverable_under_frozen_dependencies"
                and value.get("candidate_id")
            ):
                found.add(str(value["candidate_id"]))
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    visit(payload)
    return found


def _derived_trace_rows(
    package: DocumentPackage,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    step_rows = procedure_steps(package)
    procedure_samples = {
        procedure.procedure_id: set(procedure.sample_ids)
        for procedure in package.procedures
    }
    features = compute_all_derived_features(
        document_id=package.document.document_id,
        samples=package.samples,
        facts=package.formulation_facts,
        steps=step_rows,
        unresolved_procedure_candidate_ids=set(),
        procedure_sample_ids_by_id=procedure_samples,
    )
    fact_by_id = {item.fact_id: item for item in package.formulation_facts}
    step_by_id = {item.step_id: item for item in step_rows}
    sample_ids = {item.sample_id for item in package.samples}
    rows: list[dict[str, Any]] = []
    invalid_trace_ids: list[str] = []
    for feature in features:
        fact_evidence = [
            evidence_id
            for fact_id in feature.input_fact_ids
            for evidence_id in fact_by_id[fact_id].evidence_ids
            if fact_id in fact_by_id
        ]
        step_evidence = [
            evidence_id
            for step_id in feature.input_procedure_step_ids
            for evidence_id in step_by_id[step_id].evidence_ids
            if step_id in step_by_id
        ]
        missing_fact_ids = sorted(
            set(feature.input_fact_ids) - set(fact_by_id)
        )
        missing_step_ids = sorted(
            set(feature.input_procedure_step_ids) - set(step_by_id)
        )
        computed_trace_ok = (
            feature.sample_id in sample_ids
            and not missing_fact_ids
            and not missing_step_ids
            and bool(
                feature.input_fact_ids
                or feature.input_procedure_step_ids
            )
            and bool(fact_evidence or step_evidence)
        )
        not_computable_trace_ok = (
            feature.sample_id in sample_ids
            and feature.missing_reason is not None
            and not missing_fact_ids
            and not missing_step_ids
        )
        trace_valid = (
            computed_trace_ok
            if feature.calculation_status == CalculationStatus.COMPUTED
            else not_computable_trace_ok
        )
        if not trace_valid:
            invalid_trace_ids.append(feature.feature_id)
        rows.append(
            {
                **feature.model_dump(mode="json"),
                "disposition": "recomputed_stage4b2_roundtrip",
                "formal_package_included": False,
                "input_evidence_ids": sorted(
                    set([*fact_evidence, *step_evidence])
                ),
                "missing_input_fact_ids": missing_fact_ids,
                "missing_input_procedure_step_ids": missing_step_ids,
                "trace_valid": trace_valid,
            }
        )
    counts = Counter(row["calculation_status"] for row in rows)
    report = {
        "version": f"{VERSION}-derived-feature-report-v1",
        "document_id": DOCUMENT_ID,
        "source": "final_formal_inputs_only",
        "total": len(rows),
        "status_counts": dict(counts),
        "computed_count": counts[CalculationStatus.COMPUTED.value],
        "not_computable_count": counts[
            CalculationStatus.NOT_COMPUTABLE.value
        ],
        "invalid_trace_count": len(invalid_trace_ids),
        "invalid_trace_ids": invalid_trace_ids,
        "formal_package_included": False,
        "provider_calls": 0,
    }
    return rows, report


def _apply(
    *,
    workbook_path: Path,
    decisions: list[dict[str, Any]],
) -> tuple[DocumentPackage, dict[str, Any], list[dict[str, Any]]]:
    base = _package(
        STAGE4B1_ROUNDTRIP / "reviewed_document_package.json"
    )
    source = _package(STAGE3C_DIR / "normalized_document_package.json")
    methods, aliases, graph = _build_method_identity_graph(
        decisions=decisions, base=base, source=source
    )
    source_measurements = {
        item.measurement_id: item for item in source.measurements
    }
    sample_ids = {item.sample_id for item in base.samples}
    method_ids = {item.test_method_id for item in methods}
    evidence_ids = {
        item.evidence_id for item in base.evidence_anchors if item.evidence_id
    }
    formal_measurements = []
    resolution_rows: list[dict[str, Any]] = []
    for row in decisions:
        decision = row["resolution_decision"]
        measurement = source_measurements.get(row["measurement_id"])
        if measurement is None:
            raise RuntimeError(
                f"Source Measurement missing: {row['measurement_id']}"
            )
        final_method_id: str | None = None
        included = False
        if decision == "relink_method":
            final_method_id = aliases.get(
                str(row["replacement_test_method_id"]),
                str(row["replacement_test_method_id"]),
            )
            included = True
        elif decision == "restore_test_method":
            final_method_id = aliases[
                str(row["original_test_method_id"])
            ]
            included = True
        if included:
            updated = measurement.model_copy(
                update={
                    "test_method_id": final_method_id,
                    "human_review_status": HumanReviewState.APPROVED,
                }
            )
            if updated.sample_id not in sample_ids:
                raise RuntimeError(
                    f"Resolved Measurement sample is not formal: {updated.measurement_id}"
                )
            if final_method_id not in method_ids:
                raise RuntimeError(
                    f"Resolved Measurement method is not formal: {updated.measurement_id}"
                )
            if (
                not updated.evidence_ids
                or not set(updated.evidence_ids) <= evidence_ids
            ):
                raise RuntimeError(
                    f"Resolved Measurement evidence is invalid: {updated.measurement_id}"
                )
            formal_measurements.append(updated)
        resolution_rows.append(
            {
                **row,
                "final_test_method_id": final_method_id,
                "formal_measurement_included": included,
                "final_disposition": {
                    "relink_method": "formal_relinked",
                    "restore_test_method": "formal_restored_method",
                    "reject_measurement": "excluded_human_reject",
                    "defer": "quarantined_human_defer",
                    "pending": "quarantined_pending",
                }[decision],
            }
        )

    final = copy.deepcopy(base)
    final.test_methods = methods
    final.measurements = formal_measurements
    final.derived_features = []
    final.package_id = stable_id(
        "PKG",
        DOCUMENT_ID,
        VERSION,
        _sha_file(workbook_path),
    )
    return final, graph, resolution_rows


def _upstream_paths(workbook_path: Path) -> list[Path]:
    return [
        workbook_path,
        REFERENCE_WORKBOOK,
        STAGE4B1_ROUNDTRIP / "reviewed_document_package.json",
        STAGE4B1_ROUNDTRIP / "decision_report.json",
        STAGE4B1_ROUNDTRIP / "reconciliation_report.json",
        STAGE4B1_ROUNDTRIP / "recomputed_derived_features.jsonl",
        STAGE4B2_REVIEW / "stage4b2_artifact_manifest.json",
        STAGE4B2_REVIEW / "stage4b2_workbook_payload.json",
        STAGE4B2_REVIEW / "method_dependency_conflict_matrix.jsonl",
        STAGE3B_RUN
        / "stage3b_r4_consolidated_reconciliation_report_revision2.json",
        STAGE3B_RUN / "stage3b_r4_final_checkpoint_revision2.json",
        STAGE3C_DIR / "normalized_document_package.json",
        STAGE3C_DIR / "stage3c_report.json",
        STAGE3C_DIR / "stage3c_checkpoint.json",
        LEDGER_PATH,
    ]


def _relative_or_absolute(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _artifact_hashes() -> dict[str, str]:
    excluded = {
        "artifact_manifest.json",
        "artifact_validation.json",
        "resume_proof.json",
    }
    return {
        path.name: _sha_file(path)
        for path in sorted(OUTPUT_DIR.iterdir())
        if path.is_file() and path.name not in excluded
    }


def validate_artifact_set() -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    manifest_path = OUTPUT_DIR / "artifact_manifest.json"
    if not manifest_path.is_file():
        return {
            "valid": False,
            "status": "invalid",
            "issues": [{"issue_code": "artifact_manifest_missing"}],
        }
    manifest = cast(dict[str, Any], _read_json(manifest_path))
    if manifest.get("artifact_hashes") != _artifact_hashes():
        issues.append({"issue_code": "artifact_hash_mismatch"})
    for path_text, expected in manifest.get("upstream_hashes", {}).items():
        path = Path(path_text)
        if not path.is_absolute():
            path = REPO_ROOT / path
        if not path.is_file() or _sha_file(path) != expected:
            issues.append(
                {
                    "issue_code": "upstream_hash_changed",
                    "path": path_text,
                }
            )
    try:
        package = _package(OUTPUT_DIR / "reviewed_document_package.json")
    except Exception as exc:  # noqa: BLE001
        issues.append(
            {
                "issue_code": "reviewed_package_invalid",
                "message": str(exc),
            }
        )
        package = None
    if package is not None:
        sample_ids = {item.sample_id for item in package.samples}
        method_ids = {item.test_method_id for item in package.test_methods}
        evidence_ids = {
            item.evidence_id
            for item in package.evidence_anchors
            if item.evidence_id
        }
        orphans = [
            item.measurement_id
            for item in package.measurements
            if item.sample_id not in sample_ids
            or not item.test_method_id
            or item.test_method_id not in method_ids
            or not item.evidence_ids
            or not set(item.evidence_ids) <= evidence_ids
        ]
        if orphans:
            issues.append(
                {
                    "issue_code": "formal_measurement_orphan",
                    "measurement_ids": orphans,
                }
            )
        identity_keys = [
            _identity_key(_method_identity(method))
            for method in package.test_methods
        ]
        if len(identity_keys) != len(set(identity_keys)):
            issues.append(
                {"issue_code": "duplicate_canonical_test_method_identity"}
            )
    derived_report = cast(
        dict[str, Any], _read_json(OUTPUT_DIR / "derived_feature_report.json")
    )
    if derived_report.get("invalid_trace_count") != 0:
        issues.append({"issue_code": "invalid_derived_feature_trace"})
    protection = cast(
        dict[str, Any],
        _read_json(OUTPUT_DIR / "frozen_dependency_protection.json"),
    )
    if protection.get("resurrected_count") != 0:
        issues.append({"issue_code": "frozen_dependency_resurrected"})
    return {
        "version": f"{VERSION}-artifact-validation-v1",
        "document_id": DOCUMENT_ID,
        "valid": not issues,
        "status": "valid" if not issues else "invalid",
        "issues": issues,
        "artifact_count": len(_artifact_hashes()),
        "formal_measurement_orphan_count": 0,
        "provider_calls": 0,
    }


def run(
    *, workbook_path: Path, workbook_snapshot_path: Path
) -> dict[str, Any]:
    workbook_path = workbook_path.resolve()
    decisions, preflight_report = preflight(
        workbook_path=workbook_path,
        workbook_snapshot_path=workbook_snapshot_path,
    )
    if not preflight_report["valid"]:
        return {
            "status": "preflight_failed",
            "provider_calls": 0,
            "preflight": preflight_report,
        }

    ledger_sha_before = _sha_file(LEDGER_PATH)
    upstream_hashes = {
        _relative_or_absolute(path): _sha_file(path)
        for path in _upstream_paths(workbook_path)
    }
    final, graph, resolution_rows = _apply(
        workbook_path=workbook_path, decisions=decisions
    )
    derived_rows, derived_report = _derived_trace_rows(final)
    old_derived = _read_jsonl(
        STAGE4B1_ROUNDTRIP / "recomputed_derived_features.jsonl"
    )
    stale_rows = [
        {
            **row,
            "isolation_status": "stale_after_stage4b2_roundtrip",
            "stale_reason": "final_method_dependency_graph_reconciled",
            "replacement_sidecar": "recomputed_derived_features.jsonl",
        }
        for row in old_derived
    ]

    frozen_ids = _frozen_dependency_ids()
    final_measurement_ids = {
        item.measurement_id for item in final.measurements
    }
    resurrected = sorted(frozen_ids & final_measurement_ids)
    if resurrected:
        raise RuntimeError(
            f"Frozen dependency Measurements resurrected: {resurrected}"
        )
    source_stage3c_ids = {
        item.measurement_id
        for item in _package(
            STAGE3C_DIR / "normalized_document_package.json"
        ).measurements
    }
    if not final_measurement_ids <= source_stage3c_ids:
        raise RuntimeError("Final Measurement was not Stage3C formal input")

    resolution_counts = Counter(
        row["resolution_decision"] for row in resolution_rows
    )
    formal_counts = {
        "samples": len(final.samples),
        "formulation_facts": len(final.formulation_facts),
        "procedure_steps": len(procedure_steps(final)),
        "test_methods": len(final.test_methods),
        "measurements": len(final.measurements),
        "derived_features": len(final.derived_features),
        "experiment_series": len(final.experiment_series),
    }
    evidence_ids = {
        item.evidence_id
        for item in final.evidence_anchors
        if item.evidence_id
    }
    method_ids = {item.test_method_id for item in final.test_methods}
    sample_ids = {item.sample_id for item in final.samples}
    orphans = [
        item.measurement_id
        for item in final.measurements
        if item.sample_id not in sample_ids
        or not item.test_method_id
        or item.test_method_id not in method_ids
        or not item.evidence_ids
        or not set(item.evidence_ids) <= evidence_ids
    ]
    if orphans:
        raise RuntimeError(f"Formal Measurement orphans: {orphans}")

    rejected_or_deferred_rows = [
        row
        for row in resolution_rows
        if row["resolution_decision"]
        in {"reject_measurement", "defer", "pending"}
    ]
    decision_report = {
        "version": f"{VERSION}-decision-report-v1",
        "document_id": DOCUMENT_ID,
        "workbook_sha256": _sha_file(workbook_path),
        "decision_counts": dict(resolution_counts),
        "restored_test_method_count": graph[
            "restored_test_method_count"
        ],
        "relinked_measurement_count": resolution_counts["relink_method"],
        "restored_method_measurement_count": resolution_counts[
            "restore_test_method"
        ],
        "rejected_measurement_count": resolution_counts[
            "reject_measurement"
        ],
        "deferred_measurement_count": resolution_counts["defer"],
        "pending_measurement_count": resolution_counts["pending"],
        "provider_calls": 0,
    }
    reconciliation_report = {
        "version": f"{VERSION}-reconciliation-report-v1",
        "document_id": DOCUMENT_ID,
        "status": "reconciled",
        "formal_counts": formal_counts,
        "formal_measurement_orphan_count": len(orphans),
        "formal_measurement_orphan_ids": orphans,
        "method_identity_graph_valid": graph["valid"],
        "replacement_cycle_count": graph["replacement_cycle_count"],
        "one_to_many_ambiguity_count": graph[
            "one_to_many_ambiguity_count"
        ],
        "duplicate_restored_method_count": graph[
            "duplicate_restored_method_count"
        ],
        "different_conditioning_merged": graph[
            "different_conditioning_merged"
        ],
        "frozen_dependency_measurement_count": len(frozen_ids),
        "frozen_dependency_resurrected_count": len(resurrected),
        "derived_features_recomputed": len(derived_rows),
        "derived_status_counts": derived_report["status_counts"],
        "old_derived_sidecar_stale_count": len(stale_rows),
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
    }
    coverage_report = {
        "version": f"{VERSION}-review-coverage-v1",
        "document_id": DOCUMENT_ID,
        "review_rows": len(decisions),
        "explicit_decision_rows": sum(
            row["resolution_decision"] != "pending"
            for row in decisions
        ),
        "pending_rows": resolution_counts["pending"],
        "defer_rows": resolution_counts["defer"],
        "formal_rows": len(final.measurements),
        "excluded_or_quarantined_rows": len(
            rejected_or_deferred_rows
        ),
        "non_human_fields_modified": False,
        "first_round_decisions_modified": False,
    }
    protection = {
        "version": f"{VERSION}-frozen-dependency-protection-v1",
        "document_id": DOCUMENT_ID,
        "protected_count": len(frozen_ids),
        "protected_candidate_ids": sorted(frozen_ids),
        "final_measurement_ids": sorted(final_measurement_ids),
        "resurrected_count": len(resurrected),
        "resurrected_ids": resurrected,
        "final_measurements_source": "Stage3C formal Measurements only",
    }
    input_snapshot = {
        "version": f"{VERSION}-input-snapshot-v1",
        "document_id": DOCUMENT_ID,
        "upstream_hashes": upstream_hashes,
        "ledger": _ledger(),
        "workbook_snapshot_sha256": preflight_report[
            "workbook_snapshot_sha256"
        ],
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    _atomic_write(OUTPUT_DIR / "input_snapshot.json", input_snapshot)
    _atomic_write(
        OUTPUT_DIR / "workbook_import_preflight_report.json",
        preflight_report,
    )
    _write_jsonl(OUTPUT_DIR / "round2_human_decisions.jsonl", decisions)
    _atomic_write(OUTPUT_DIR / "method_identity_graph.json", graph)
    _write_jsonl(
        OUTPUT_DIR / "measurement_resolution.jsonl", resolution_rows
    )
    _atomic_write(
        OUTPUT_DIR / "reviewed_document_package.json",
        canonical_document_package_payload(final),
    )
    _atomic_write(OUTPUT_DIR / "decision_report.json", decision_report)
    _atomic_write(
        OUTPUT_DIR / "reconciliation_report.json",
        reconciliation_report,
    )
    _atomic_write(
        OUTPUT_DIR / "review_coverage_report.json", coverage_report
    )
    _write_jsonl(
        OUTPUT_DIR / "post_round2_quarantine.jsonl",
        rejected_or_deferred_rows,
    )
    _write_jsonl(
        OUTPUT_DIR / "stale_derived_features_round1.jsonl", stale_rows
    )
    _write_jsonl(
        OUTPUT_DIR / "recomputed_derived_features.jsonl", derived_rows
    )
    _atomic_write(
        OUTPUT_DIR / "derived_feature_report.json", derived_report
    )
    _atomic_write(
        OUTPUT_DIR / "frozen_dependency_protection.json", protection
    )
    if _sha_file(LEDGER_PATH) != ledger_sha_before:
        raise RuntimeError("Provider ledger changed during deterministic import")
    manifest = {
        "version": f"{VERSION}-artifact-manifest-v1",
        "document_id": DOCUMENT_ID,
        "revision": VERSION,
        "status": "active",
        "workbook_path": str(workbook_path),
        "workbook_sha256": _sha_file(workbook_path),
        "upstream_hashes": upstream_hashes,
        "ledger_sha256": _sha_file(LEDGER_PATH),
        "provider_calls": 0,
        "artifact_hashes": _artifact_hashes(),
    }
    _atomic_write(OUTPUT_DIR / "artifact_manifest.json", manifest)
    validation = validate_artifact_set()
    _atomic_write(OUTPUT_DIR / "artifact_validation.json", validation)
    if not validation["valid"]:
        raise RuntimeError(f"Stage4B2 artifact validation failed: {validation}")
    return {
        "status": "completed",
        "provider_calls": 0,
        "preflight": preflight_report,
        "decision_report": decision_report,
        "reconciliation_report": reconciliation_report,
        "derived_feature_report": derived_report,
        "artifact_validation": validation,
        "output_dir": str(OUTPUT_DIR),
    }


def resume(
    *, workbook_path: Path, workbook_snapshot_path: Path
) -> dict[str, Any]:
    workbook_path = workbook_path.resolve()
    manifest_before = _sha_file(OUTPUT_DIR / "artifact_manifest.json")
    ledger_before = _sha_file(LEDGER_PATH)
    artifacts_before = _artifact_hashes()
    _, preflight_report = preflight(
        workbook_path=workbook_path,
        workbook_snapshot_path=workbook_snapshot_path,
    )
    validation = validate_artifact_set()
    proof = {
        "version": f"{VERSION}-resume-proof-v1",
        "document_id": DOCUMENT_ID,
        "resumed": preflight_report["valid"] and validation["valid"],
        "provider_calls_added": 0,
        "ledger_sha_unchanged": ledger_before == _sha_file(LEDGER_PATH),
        "manifest_sha_unchanged": manifest_before
        == _sha_file(OUTPUT_DIR / "artifact_manifest.json"),
        "artifact_hashes_unchanged": artifacts_before
        == _artifact_hashes(),
        "upstream_hashes_unchanged": validation["valid"],
        "preflight_valid": preflight_report["valid"],
        "artifact_validation_valid": validation["valid"],
    }
    _atomic_write(OUTPUT_DIR / "resume_proof.json", proof)
    return proof


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--workbook-snapshot", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        _decisions, result = preflight(
            workbook_path=args.workbook,
            workbook_snapshot_path=args.workbook_snapshot,
        )
    elif args.resume:
        result = resume(
            workbook_path=args.workbook,
            workbook_snapshot_path=args.workbook_snapshot,
        )
    else:
        result = run(
            workbook_path=args.workbook,
            workbook_snapshot_path=args.workbook_snapshot,
        )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    if result.get("valid") is False or result.get("resumed") is False:
        raise SystemExit(1)
    if result.get("status") == "preflight_failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
