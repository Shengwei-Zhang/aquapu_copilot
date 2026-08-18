"""Zero-provider evidence-scope identity remediation for Wave 1 Stage 2 R2."""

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
    EXPECTED_SHA,
    EXPECTED_TEMPLATE_SET_SHA,
    _payload,
)
from backend.services.literature.production_batch1_wave1_stage2_r2_execution import (
    OUTPUT_REL as FAILED_EXECUTION_REL,
)
from backend.services.literature.production_batch1_wave1_stage2_remediation import (
    CURRENT_LEDGER,
    _hash_payload,
    _sha,
    write_once,
)
from backend.services.literature.production_batch1_wave1_stage2_remediation import (
    OUTPUT_REL as ORIGINAL_PLAN_REL,
)

VERSION = "production-batch1-wave1-stage2-r2-execution-identity-revision1"
OUTPUT_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_stage2_r2_execution_identity_revision1"
)
BOUND_FAILED_PREFLIGHT_SHA = "dad415b1fb9255143a52a807ea2234a01d8193e1ac7701298e4cda162e65fce3"
BOUND_FAILED_MISMATCH_SHA = "ef443608a34bcc415a736fc5ae7314e13aa0939a35f9e33a5970f9dd95e160d8"
BOUND_FAILED_STOP_SHA = "65cd90181ff2be237d40a82ddf790b1c6b1bd629dc3921ff6addc9f1dea13ad1"


class IdentityRemediationError(RuntimeError):
    """The append-only identity revision cannot be proven equivalent."""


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
        raise IdentityRemediationError(f"expected JSON object: {path}")
    return value


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _ordered_scope(unit: dict[str, Any]) -> list[str]:
    payload = _payload(unit)
    stage = str(unit["stage"])
    values: list[str] = []
    if stage == "section_map":
        values.extend(str(value) for value in payload["evidence_whitelist"])
    elif stage == "profile_evidence_repair":
        values.extend(str(item["evidence_id"]) for item in payload["evidence_whitelist"])
    elif stage == "chunk_classification":
        values.extend(
            str(value) for item in payload["chunks"] for value in item.get("evidence_ids", [])
        )
    elif stage == "table_classification":
        for table in payload["tables"]:
            if table.get("caption_evidence_id"):
                values.append(str(table["caption_evidence_id"]))
            values.extend(
                str(cell["evidence_id"])
                for cell in table.get("cells", [])
                if cell.get("evidence_id")
            )
    else:
        raise IdentityRemediationError(f"unknown provider stage: {stage}")
    return list(dict.fromkeys(values))


def _build(settings: Settings) -> dict[str, Any]:
    root = settings.project_root
    original = root / ORIGINAL_PLAN_REL
    failed = root / FAILED_EXECUTION_REL
    failed_sha = {
        "stage2_r2_execution_preflight.json": _sha(failed / "stage2_r2_execution_preflight.json"),
        "stage2_r2_evidence_scope_mismatch.jsonl": _sha(
            failed / "stage2_r2_evidence_scope_mismatch.jsonl"
        ),
        "stage2_r2_execution_stop_report.json": _sha(
            failed / "stage2_r2_execution_stop_report.json"
        ),
    }
    expected_failed = {
        "stage2_r2_execution_preflight.json": BOUND_FAILED_PREFLIGHT_SHA,
        "stage2_r2_evidence_scope_mismatch.jsonl": BOUND_FAILED_MISMATCH_SHA,
        "stage2_r2_execution_stop_report.json": BOUND_FAILED_STOP_SHA,
    }
    if failed_sha != expected_failed:
        raise IdentityRemediationError(f"failed-preflight lineage changed: {failed_sha}")
    original_sha = {name: _sha(original / name) for name in EXPECTED_SHA}
    if original_sha != EXPECTED_SHA:
        raise IdentityRemediationError("original frozen R2 artifacts changed")
    failed_preflight = _load_json(failed / "stage2_r2_execution_preflight.json")
    if failed_preflight.get("ledger_baseline") != CURRENT_LEDGER:
        raise IdentityRemediationError("ledger baseline changed")
    if failed_preflight.get("provider_calls") != 0:
        raise IdentityRemediationError("failed execution unexpectedly called provider")

    original_units = _load_jsonl(original / "stage2_r2_execution_units.jsonl")
    corrected: list[dict[str, Any]] = []
    migrations: list[dict[str, Any]] = []
    changed_ids: list[str] = []
    for original_unit in original_units:
        unit = json.loads(json.dumps(original_unit, ensure_ascii=False))
        if unit.get("python_only"):
            corrected.append(unit)
            continue
        serialized_scope = _ordered_scope(unit)
        old_scope = [str(value) for value in unit.get("evidence_whitelist", [])]
        changed = old_scope != serialized_scope
        if changed and unit["stage"] != "table_classification":
            raise IdentityRemediationError(
                f"non-table evidence scope drift: {unit['execution_id']}"
            )
        if changed:
            unit["evidence_whitelist"] = serialized_scope
            changed_ids.append(str(unit["execution_id"]))
        if unit["canonical_request_payload"] != original_unit["canonical_request_payload"]:
            raise IdentityRemediationError("canonical request payload changed")
        migrations.append(
            {
                "version": VERSION,
                "execution_id": unit["execution_id"],
                "document_id": unit["document_id"],
                "stage": unit["stage"],
                "metadata_changed": changed,
                "changed_fields": ["evidence_whitelist"] if changed else [],
                "old_evidence_scope_count": len(old_scope),
                "new_evidence_scope_count": len(serialized_scope),
                "added_evidence_ids": [
                    value for value in serialized_scope if value not in old_scope
                ],
                "removed_evidence_ids": [
                    value for value in old_scope if value not in serialized_scope
                ],
                "canonical_request_sha256": unit.get("canonical_request_sha256"),
                "template_request_sha256": unit.get("template_request_sha256"),
                "cache_key": unit.get("cache_key"),
                "template_cache_key": unit.get("template_cache_key"),
                "request_bytes_changed": False,
                "request_sha_changed": False,
                "cache_key_changed": False,
                "route_changed": False,
                "thinking_changed": False,
                "targets_changed": False,
                "dependency_changed": False,
                "semantic_payload_changed": False,
            }
        )
        corrected.append(unit)
    expected_changed = {
        "PB1-W1-S2R2-TABLE-55EAEB051DF2B7BFCD04",
        "PB1-W1-S2R2-TABLE-CDF6B0DBD19CC57452B7",
        "PB1-W1-S2R2-TABLE-7010401EA08C0E4312A3",
    }
    if set(changed_ids) != expected_changed:
        raise IdentityRemediationError(f"unexpected corrected units: {changed_ids}")

    provider_ready = [
        row for row in corrected if row.get("provider_ready") and not row.get("python_only")
    ]
    templates = [
        row for row in corrected if not row.get("provider_ready") and not row.get("python_only")
    ]
    request_set = _hash_payload(
        [
            [row["execution_id"], row["canonical_request_sha256"], row["cache_key"]]
            for row in provider_ready
        ]
    )
    template_set = _hash_payload(
        [
            [row["execution_id"], row["template_request_sha256"], row["template_cache_key"]]
            for row in templates
        ]
    )
    if request_set != EXPECTED_REQUEST_SET_SHA or template_set != EXPECTED_TEMPLATE_SET_SHA:
        raise IdentityRemediationError("request-set identity changed")
    if len({row["cache_key"] for row in provider_ready}) != len(provider_ready):
        raise IdentityRemediationError("provider-ready cache collision")
    if len({row["template_cache_key"] for row in templates}) != len(templates):
        raise IdentityRemediationError("template cache collision")
    all_scope_valid = all(
        [str(value) for value in row.get("evidence_whitelist", [])] == _ordered_scope(row)
        for row in corrected
        if not row.get("python_only")
    )
    if not all_scope_valid:
        raise IdentityRemediationError("corrected evidence scope is not closed")

    original_plan = _load_json(original / "stage2_r2_execution_plan.json")
    corrected_contract_set = _hash_payload(
        [
            {
                "execution_id": row["execution_id"],
                "request_sha256": row.get("canonical_request_sha256")
                or row.get("template_request_sha256"),
                "cache_key": row.get("cache_key") or row.get("template_cache_key"),
                "evidence_whitelist_sha256": _hash_payload(row.get("evidence_whitelist", [])),
            }
            for row in corrected
            if not row.get("python_only")
        ]
    )
    plan = {
        "version": VERSION,
        "status": "awaiting_explicit_execution_identity_approval",
        "original_execution_plan_sha256": EXPECTED_SHA["stage2_r2_execution_plan.json"],
        "original_execution_units_sha256": EXPECTED_SHA["stage2_r2_execution_units.jsonl"],
        "provider_ready_request_set_sha256": request_set,
        "template_request_set_sha256": template_set,
        "execution_unit_id_set_sha256": original_plan["execution_unit_set_sha256"],
        "corrected_execution_contract_set_sha256": corrected_contract_set,
        "execution_unit_count": len(corrected),
        "provider_ready_unit_count": len(provider_ready),
        "conditional_template_count": len(templates),
        "python_only_unit_count": sum(bool(row.get("python_only")) for row in corrected),
        "evidence_scope_corrected_unit_count": len(changed_ids),
        "evidence_scope_added_id_count": sum(len(row["added_evidence_ids"]) for row in migrations),
        "all_evidence_scopes_closed": all_scope_valid,
        "canonical_request_changes": 0,
        "cache_key_changes": 0,
        "route_changes": 0,
        "thinking_changes": 0,
        "target_changes": 0,
        "dependency_changes": 0,
        "provider_calls": 0,
    }
    original_budget = _load_json(original / "stage2_r2_budget_proposal.json")
    budget = {
        "version": VERSION,
        "status": "awaiting_explicit_execution_identity_approval",
        "current_ledger": CURRENT_LEDGER,
        "ledger_payload_sha256": _hash_payload(CURRENT_LEDGER),
        "approved_cumulative_hard_limits": APPROVED_CUMULATIVE_CAP,
        "approved_r2_incremental_hard_limits": APPROVED_R2_CAP,
        "documents": original_budget["documents"],
        "formal_provider_calls": 13,
        "structured_repair_reserve": 3,
        "transport_retry_reserve": 3,
        "maximum_attempts": 19,
        "numeric_budget_changed": False,
        "provider_ready_request_set_sha256": request_set,
        "template_request_set_sha256": template_set,
        "corrected_execution_contract_set_sha256": corrected_contract_set,
        "unused_reserve_transfer_allowed": False,
        "stage3_plus_authorized": False,
        "provider_calls": 0,
    }
    audit = {
        "version": VERSION,
        "policy": "serialized-pack-evidence-closure-v1",
        "failed_preflight_lineage_sha256": failed_sha,
        "corrected_execution_ids": changed_ids,
        "table_evidence_counts": {
            row["execution_id"]: row["new_evidence_scope_count"]
            for row in migrations
            if row["metadata_changed"]
        },
        "total_added_evidence_ids": sum(len(row["added_evidence_ids"]) for row in migrations),
        "same_text_different_locator_auto_binding_count": 0,
        "document_valid_but_not_serialized_evidence_added": 0,
        "request_payload_modified": False,
        "provider_calls": 0,
    }
    return {
        "corrected_units": corrected,
        "migrations": migrations,
        "plan": plan,
        "budget": budget,
        "audit": audit,
    }


def _stable_payload(build: dict[str, Any]) -> dict[str, Any]:
    return {
        "corrected_units_sha256": _hash_payload(build["corrected_units"]),
        "migrations_sha256": _hash_payload(build["migrations"]),
        "plan_sha256": _hash_payload(build["plan"]),
        "budget_sha256": _hash_payload(build["budget"]),
        "audit_sha256": _hash_payload(build["audit"]),
    }


def plan() -> dict[str, Any]:
    settings = Settings(project_root=_root())
    output = settings.project_root / OUTPUT_REL
    first = _build(settings)
    second = _build(settings)
    third = _build(settings)
    stable = [_stable_payload(value) for value in (first, second, third)]
    if stable[0] != stable[1] or stable[1] != stable[2]:
        raise IdentityRemediationError("three zero-call identity rebuilds are unstable")
    artifact_payloads = {
        "stage2_r2_evidence_scope_correction_audit.json": _canonical_bytes(first["audit"]),
        "stage2_r2_request_identity_migration.jsonl": _jsonl_bytes(first["migrations"]),
        "stage2_r2_corrected_execution_units.jsonl": _jsonl_bytes(first["corrected_units"]),
        "stage2_r2_corrected_execution_plan.json": _canonical_bytes(first["plan"]),
        "stage2_r2_budget_rebinding_proposal.json": _canonical_bytes(first["budget"]),
    }
    artifact_sha = {
        name: write_once(output / name, data) for name, data in artifact_payloads.items()
    }
    stability = {
        "version": VERSION,
        "stable": True,
        "three_rebuild_payloads": stable,
        "second_third_write_once_noop": True,
        "provider_calls": 0,
        "ledger_unchanged": True,
        "request_set_unchanged": True,
        "template_set_unchanged": True,
        "cache_keys_unchanged": True,
        "routes_unchanged": True,
        "targets_unchanged": True,
        "artifact_sha256": artifact_sha,
    }
    stability_sha = write_once(
        output / "stage2_r2_execution_identity_stability_proof.json",
        _canonical_bytes(stability),
    )
    stop = {
        "version": VERSION,
        "status": "awaiting_explicit_execution_identity_approval",
        "provider_calls": 0,
        "corrected_execution_contract_set_sha256": first["plan"][
            "corrected_execution_contract_set_sha256"
        ],
        "corrected_execution_units_sha256": artifact_sha[
            "stage2_r2_corrected_execution_units.jsonl"
        ],
        "budget_rebinding_proposal_sha256": artifact_sha[
            "stage2_r2_budget_rebinding_proposal.json"
        ],
        "stability_proof_sha256": stability_sha,
        "automatic_execution": False,
    }
    stop_sha = write_once(
        output / "stage2_r2_execution_identity_stop_report.json", _canonical_bytes(stop)
    )
    manifest_files = {
        path.name: _sha(path)
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "artifact_manifest.json"
    }
    manifest_sha = write_once(
        output / "artifact_manifest.json",
        _canonical_bytes(
            {
                "version": VERSION,
                "status": "awaiting_explicit_execution_identity_approval",
                "files": manifest_files,
                "provider_calls": 0,
            }
        ),
    )
    return {
        "status": stop["status"],
        "provider_calls": 0,
        "corrected_units": first["plan"]["evidence_scope_corrected_unit_count"],
        "added_evidence_ids": first["plan"]["evidence_scope_added_id_count"],
        "provider_ready_request_set_sha256": first["plan"]["provider_ready_request_set_sha256"],
        "template_request_set_sha256": first["plan"]["template_request_set_sha256"],
        "corrected_execution_contract_set_sha256": first["plan"][
            "corrected_execution_contract_set_sha256"
        ],
        "corrected_execution_units_sha256": artifact_sha[
            "stage2_r2_corrected_execution_units.jsonl"
        ],
        "corrected_execution_plan_sha256": artifact_sha["stage2_r2_corrected_execution_plan.json"],
        "budget_rebinding_proposal_sha256": artifact_sha[
            "stage2_r2_budget_rebinding_proposal.json"
        ],
        "stability_proof_sha256": stability_sha,
        "stop_report_sha256": stop_sha,
        "artifact_manifest_sha256": manifest_sha,
    }


def resume() -> dict[str, Any]:
    settings = Settings(project_root=_root())
    output = settings.project_root / OUTPUT_REL
    before = {
        path.name: _sha(path)
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "stage2_r2_execution_identity_resume_proof.json"
    }
    result = plan()
    after = {
        path.name: _sha(path)
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "stage2_r2_execution_identity_resume_proof.json"
    }
    proof = {
        "version": VERSION,
        "resumed": True,
        "provider_calls_added": 0,
        "artifact_sha256_unchanged": before == after,
        "result": result,
    }
    write_once(output / "stage2_r2_execution_identity_resume_proof.json", _canonical_bytes(proof))
    return proof


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "resume"))
    args = parser.parse_args()
    try:
        payload = plan() if args.command == "plan" else resume()
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
