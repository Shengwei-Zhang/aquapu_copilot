"""Final zero-provider preflight for the corrected Wave 1 Stage 2 R2 graph."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.services.literature.production_batch1_wave1_stage2_r2_execution import (
    APPROVED_CUMULATIVE_CAP,
    APPROVED_R2_CAP,
    EXPECTED_REQUEST_SET_SHA,
    EXPECTED_TEMPLATE_SET_SHA,
    _serialized_evidence_scope,
)
from backend.services.literature.production_batch1_wave1_stage2_r2_execution import (
    _preflight as _legacy_preflight,
)
from backend.services.literature.production_batch1_wave1_stage2_r2_identity_remediation import (
    OUTPUT_REL as IDENTITY_REL,
)
from backend.services.literature.production_batch1_wave1_stage2_remediation import (
    CURRENT_LEDGER,
    _hash_payload,
    _sha,
    write_once,
)

VERSION = "production-batch1-wave1-stage2-r2-execution-revision2-preflight"
OUTPUT_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_stage2_r2_execution_revision2_preflight"
)
EXPECTED_IDENTITY_SHA = {
    "artifact_manifest.json": "2ecd3aec588ce6620f387d154217366af86d4fd9d7609a794a827cc8afc740bf",
    "stage2_r2_budget_rebinding_proposal.json": (
        "532b38468f5b0e64d1b0a3d25c343d67d6f724046854a5eba57c84b9060662e6"
    ),
    "stage2_r2_corrected_execution_plan.json": (
        "ea4df7a9c5d2883cdb0c9d762b47b414cc559112e7449e83e4d658197431e2b7"
    ),
    "stage2_r2_corrected_execution_units.jsonl": (
        "0e47da4fa8624ad7bc7c9d7754290b8b9f899114d9f6d5dcecbeb39bac44b3bf"
    ),
    "stage2_r2_evidence_scope_correction_audit.json": (
        "971643845f0f9ef5876b7eab50af816de2324373d365e49aa42a087572dad65a"
    ),
    "stage2_r2_execution_identity_stability_proof.json": (
        "8f850340cde550e234cf76a8a90d1a3b895b54ecd83332621943c6a358d09e90"
    ),
    "stage2_r2_execution_identity_stop_report.json": (
        "e52526ece959054de075dfae9da5146f216e8264eea42eaf8736da7482588388"
    ),
    "stage2_r2_request_identity_migration.jsonl": (
        "f6efb69af000736602bd05418276f6eec8432dd13f20f894ea28acbe5102ba6a"
    ),
}
EXPECTED_CONTRACT_SET_SHA = "ea78811fd881e6549f49d3f6065aa7359a1dd21d215626e057725755ccc74a75"


class Revision2PreflightError(RuntimeError):
    """The corrected execution graph is not ready for explicit approval."""


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _canonical_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode() + b"\n"
        for row in rows
    )


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise Revision2PreflightError(f"expected JSON object: {path}")
    return value


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _corrected_contract_set(units: list[dict[str, Any]]) -> str:
    return _hash_payload(
        [
            {
                "execution_id": row["execution_id"],
                "request_sha256": row.get("canonical_request_sha256")
                or row.get("template_request_sha256"),
                "cache_key": row.get("cache_key") or row.get("template_cache_key"),
                "evidence_whitelist_sha256": _hash_payload(row.get("evidence_whitelist", [])),
            }
            for row in units
            if not row.get("python_only")
        ]
    )


def _preflight() -> dict[str, Any]:
    settings = Settings(project_root=_root())
    identity_root = settings.project_root / IDENTITY_REL
    identity_sha = {name: _sha(identity_root / name) for name in EXPECTED_IDENTITY_SHA}
    mismatches: list[dict[str, Any]] = [
        {"contract": f"identity:{name}", "expected": expected, "actual": identity_sha[name]}
        for name, expected in EXPECTED_IDENTITY_SHA.items()
        if identity_sha[name] != expected
    ]

    legacy = _legacy_preflight()
    if legacy["aggregate_mismatches"]:
        mismatches.extend(legacy["aggregate_mismatches"])
    expected_legacy_scope_mismatches = {
        "PB1-W1-S2R2-TABLE-55EAEB051DF2B7BFCD04",
        "PB1-W1-S2R2-TABLE-CDF6B0DBD19CC57452B7",
        "PB1-W1-S2R2-TABLE-7010401EA08C0E4312A3",
    }
    actual_legacy_scope_mismatches = {
        str(row["execution_id"])
        for row in legacy["unit_identity"]
        if not row["evidence_scope_match"]
    }
    if actual_legacy_scope_mismatches != expected_legacy_scope_mismatches:
        mismatches.append(
            {
                "contract": "legacy_scope_mismatch_lineage",
                "expected": sorted(expected_legacy_scope_mismatches),
                "actual": sorted(actual_legacy_scope_mismatches),
            }
        )
    for row in legacy["unit_identity"]:
        if not all(
            row[key]
            for key in (
                "request_sha_match",
                "cache_key_match",
                "route_match",
                "thinking_match",
                "input_lt_45000",
                "section_output_lte_4500",
            )
        ):
            mismatches.append(
                {"contract": f"legacy_request_identity:{row['execution_id']}", "actual": row}
            )

    plan = _load_json(identity_root / "stage2_r2_corrected_execution_plan.json")
    budget = _load_json(identity_root / "stage2_r2_budget_rebinding_proposal.json")
    units = _load_jsonl(identity_root / "stage2_r2_corrected_execution_units.jsonl")
    if plan.get("provider_ready_request_set_sha256") != EXPECTED_REQUEST_SET_SHA:
        mismatches.append({"contract": "provider_ready_request_set", "actual": plan})
    if plan.get("template_request_set_sha256") != EXPECTED_TEMPLATE_SET_SHA:
        mismatches.append({"contract": "template_request_set", "actual": plan})
    contract_set = _corrected_contract_set(units)
    if contract_set != EXPECTED_CONTRACT_SET_SHA:
        mismatches.append(
            {
                "contract": "corrected_execution_contract_set",
                "expected": EXPECTED_CONTRACT_SET_SHA,
                "actual": contract_set,
            }
        )
    if budget.get("current_ledger") != CURRENT_LEDGER:
        mismatches.append(
            {
                "contract": "ledger",
                "expected": CURRENT_LEDGER,
                "actual": budget.get("current_ledger"),
            }
        )
    if budget.get("approved_cumulative_hard_limits") != APPROVED_CUMULATIVE_CAP:
        mismatches.append({"contract": "cumulative_budget", "actual": budget})
    if budget.get("approved_r2_incremental_hard_limits") != APPROVED_R2_CAP:
        mismatches.append({"contract": "incremental_budget", "actual": budget})
    if budget.get("numeric_budget_changed") is not False:
        mismatches.append({"contract": "numeric_budget_unchanged", "actual": budget})

    legacy_by_id = {str(row["execution_id"]): row for row in legacy["unit_identity"]}
    identity_rows: list[dict[str, Any]] = []
    for unit in units:
        if unit.get("python_only"):
            continue
        execution_id = str(unit["execution_id"])
        legacy_row = legacy_by_id.get(execution_id)
        serialized_scope = _serialized_evidence_scope(unit)
        frozen_scope = {str(value) for value in unit.get("evidence_whitelist", [])}
        row = {
            "version": VERSION,
            "execution_id": execution_id,
            "document_id": unit["document_id"],
            "stage": unit["stage"],
            "provider_ready": bool(unit.get("provider_ready")),
            "request_sha_match": bool(legacy_row and legacy_row["request_sha_match"]),
            "cache_key_match": bool(legacy_row and legacy_row["cache_key_match"]),
            "route_match": bool(legacy_row and legacy_row["route_match"]),
            "thinking_match": bool(legacy_row and legacy_row["thinking_match"]),
            "targets_unchanged": bool(legacy_row and legacy_row["targets_unchanged"]),
            "serialized_input_tokens": legacy_row.get("serialized_input_tokens")
            if legacy_row
            else None,
            "input_lt_45000": bool(legacy_row and legacy_row["input_lt_45000"]),
            "section_output_lte_4500": bool(legacy_row and legacy_row["section_output_lte_4500"]),
            "serialized_evidence_count": len(serialized_scope),
            "frozen_evidence_whitelist_count": len(frozen_scope),
            "evidence_scope_match": serialized_scope == frozen_scope,
        }
        identity_rows.append(row)
        if not all(
            row[key]
            for key in (
                "request_sha_match",
                "cache_key_match",
                "route_match",
                "thinking_match",
                "targets_unchanged",
                "input_lt_45000",
                "section_output_lte_4500",
                "evidence_scope_match",
            )
        ):
            mismatches.append({"contract": f"corrected_unit:{execution_id}", "actual": row})

    status = "valid_awaiting_explicit_execution_approval" if not mismatches else "invalid"
    return {
        "version": VERSION,
        "status": status,
        "identity_artifact_sha256": identity_sha,
        "corrected_execution_contract_set_sha256": contract_set,
        "provider_ready_request_set_sha256": EXPECTED_REQUEST_SET_SHA,
        "template_request_set_sha256": EXPECTED_TEMPLATE_SET_SHA,
        "current_ledger": CURRENT_LEDGER,
        "approved_cumulative_hard_limits": APPROVED_CUMULATIVE_CAP,
        "approved_r2_incremental_hard_limits": APPROVED_R2_CAP,
        "unit_count": len(units),
        "provider_ready_unit_count": sum(bool(row.get("provider_ready")) for row in units),
        "conditional_template_count": sum(
            not row.get("provider_ready") and not row.get("python_only") for row in units
        ),
        "python_only_unit_count": sum(bool(row.get("python_only")) for row in units),
        "unit_identity": identity_rows,
        "mismatches": mismatches,
        "run_locks": legacy["run_locks"],
        "source_sha256": legacy["source_sha256"],
        "manifest_sha256": legacy["manifest_sha256"],
        "r1_tree_sha256": legacy["r1_tree_sha256"],
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "automatic_execution": False,
    }


def preflight() -> dict[str, Any]:
    settings = Settings(project_root=_root())
    output = settings.project_root / OUTPUT_REL
    report = _preflight()
    report_sha = write_once(output / "stage2_r2_revision2_preflight.json", _canonical_bytes(report))
    write_once(
        output / "stage2_r2_revision2_unit_identity.jsonl",
        _jsonl_bytes(report["unit_identity"]),
    )
    approval_request = {
        "version": VERSION,
        "status": report["status"],
        "approval_required": True,
        "corrected_execution_contract_set_sha256": EXPECTED_CONTRACT_SET_SHA,
        "provider_ready_request_set_sha256": EXPECTED_REQUEST_SET_SHA,
        "template_request_set_sha256": EXPECTED_TEMPLATE_SET_SHA,
        "budget_rebinding_proposal_sha256": EXPECTED_IDENTITY_SHA[
            "stage2_r2_budget_rebinding_proposal.json"
        ],
        "preflight_sha256": report_sha,
        "provider_calls": 0,
    }
    approval_sha = write_once(
        output / "stage2_r2_revision2_execution_approval_request.json",
        _canonical_bytes(approval_request),
    )
    files = {
        path.name: _sha(path)
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "artifact_manifest.json"
    }
    manifest_sha = write_once(
        output / "artifact_manifest.json",
        _canonical_bytes(
            {
                "version": VERSION,
                "status": report["status"],
                "files": files,
                "provider_calls": 0,
            }
        ),
    )
    return {
        "status": report["status"],
        "provider_calls": 0,
        "mismatch_count": len(report["mismatches"]),
        "corrected_execution_contract_set_sha256": EXPECTED_CONTRACT_SET_SHA,
        "preflight_sha256": report_sha,
        "approval_request_sha256": approval_sha,
        "artifact_manifest_sha256": manifest_sha,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight",))
    parser.parse_args()
    try:
        result = preflight()
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"].startswith("valid") else 2


if __name__ == "__main__":
    raise SystemExit(main())
