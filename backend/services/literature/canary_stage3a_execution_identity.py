"""Zero-provider remediation for Canary Stage 3A request identities."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    ProcedureExtractionResponse,
    SampleFormulationExtractionResponse,
    TestMeasurementExtractionResponse,
)
from backend.domain.literature_v2 import CandidateContextPack
from backend.llm.routing.executor import (
    REQUEST_PAYLOAD_HASH_VERSION,
    RoutedExecutor,
    _payload_hash,
    _with_response_schema,
    build_provider_request,
    canonical_request_payload_bytes,
    canonical_request_payload_hash,
)
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.canary_stage2_remediation import NoProviderCallsAllowed
from backend.services.literature.canary_stage3a_extraction_preflight import (
    APPROVED_SHA256,
    STABLE_REPLAN_SHA256,
)
from backend.services.literature.canary_stage3a_planner import (
    AGGREGATE_BASELINE,
    DOCUMENT_ORDER,
    CanaryStage3APlanningRouter,
    _freeze_stage2,
)

VERSION = "canary-stage3a-execution-identity-r1"
MIGRATION_POLICY = REQUEST_PAYLOAD_HASH_VERSION
PLAN_ROOT_REL = "data/real_data/literature/11_scale_readiness/canary_stage3a_plan_r1"
FAILURE_ROOT_REL = "data/real_data/literature/11_scale_readiness/canary_stage3a_extraction_r1"
OUTPUT_ROOT_REL = (
    "data/real_data/literature/11_scale_readiness/"
    "canary_stage3a_execution_identity_r1"
)
STAGE2_LEDGER_REL = (
    "data/real_data/literature/11_scale_readiness/canary_stage2_execution_r2/"
    "canary_stage2_r2_aggregate_ledger.json"
)
STAGE2_LEDGER_SHA256 = (
    "3c9bbaf13ed9834e6fb5d78c06b9afdbc27a81ec6dc19585b474f478841d6392"
)
FAILURE_EVIDENCE_SHA256 = {
    "canary_stage3a_extraction_preflight_report.json": (
        "ff998c2248d1be8fa662ccce21fa8fd252190e172fbc0c75bd961891b0bcbc4a"
    ),
    "canary_stage3a_extraction_request_identity_mismatch.jsonl": (
        "d17d7a118414a311579162685c852fb70cd51ec7af4c91473dd4129706dfd286"
    ),
    "canary_stage3a_extraction_budget_approval.json": (
        "8f022e0c5bd865258bb5c37b4510dc6b2361477c53affbc677e7039abe5fa3bd"
    ),
}
UNCHANGED_IDENTITY_FIELDS = (
    "execution_id",
    "document_id",
    "task_type",
    "task_family",
    "target_ids",
    "context_pack_ids",
    "evidence_whitelist",
    "table_whitelist",
    "prompt_version",
    "schema_version",
    "routing_version",
    "model",
    "model_tier",
    "thinking",
    "reasoning_effort",
    "cache_key",
)


class CanaryStage3AIdentityError(RuntimeError):
    """The frozen request graph cannot be migrated without semantic change."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _artifact_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _artifact_sha(value: Any) -> str:
    return hashlib.sha256(_artifact_bytes(value)).hexdigest()


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(_artifact_bytes(row) for row in rows)


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_once_bytes(path: Path, content: bytes) -> str:
    if path.is_file():
        if path.read_bytes() != content:
            raise CanaryStage3AIdentityError(f"write-once artifact changed: {path}")
    else:
        _atomic_write(path, content)
    return _sha(path)


def _write_once(path: Path, value: Any) -> str:
    return _write_once_bytes(path, _artifact_bytes(value))


def _legacy_planner_payload_bytes(payload: Any) -> bytes:
    """Reproduce the frozen planner's historical single-LF request bytes."""

    return canonical_request_payload_bytes(payload) + b"\n"


def strict_single_lf_equivalence(legacy_bytes: bytes, executor_bytes: bytes) -> dict[str, Any]:
    """Prove exact equality after removing exactly one terminal LF byte."""

    errors: list[str] = []
    if legacy_bytes.endswith(b"\r\n"):
        errors.append("legacy_has_crlf")
    if legacy_bytes.endswith(b"\n\n"):
        errors.append("legacy_has_multiple_trailing_lf")
    if not legacy_bytes.endswith(b"\n"):
        errors.append("legacy_missing_terminal_lf")
    if executor_bytes.endswith(b"\n"):
        errors.append("executor_has_terminal_lf")
    if legacy_bytes != executor_bytes + b"\n":
        errors.append("bytes_differ_beyond_single_terminal_lf")
    parsed_equal = False
    try:
        parsed_equal = json.loads(legacy_bytes) == json.loads(executor_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError):
        errors.append("json_parse_failed")
    if not parsed_equal:
        errors.append("parsed_json_not_equal")
    return {
        "eligible": not errors,
        "errors": sorted(set(errors)),
        "removed_byte_hex": "0a" if not errors else None,
        "parsed_json_semantically_equal": parsed_equal,
        "legacy_byte_length": len(legacy_bytes),
        "executor_byte_length": len(executor_bytes),
    }


def identity_changes(original: dict[str, Any], rebuilt: dict[str, Any]) -> list[str]:
    """Return frozen semantic/cache fields changed by a proposed migration."""

    return [
        field
        for field in UNCHANGED_IDENTITY_FIELDS
        if original.get(field) != rebuilt.get(field)
    ]


def _response_model(task_family: str) -> type[Any]:
    if task_family == "sample_formulation":
        return SampleFormulationExtractionResponse
    if task_family == "procedure":
        return ProcedureExtractionResponse
    return TestMeasurementExtractionResponse


def _runtime_request(
    *,
    settings: Settings,
    unit: dict[str, Any],
    artifacts: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    packs = {
        row["context_pack_id"]: CandidateContextPack.model_validate(row)
        for row in artifacts["candidate_context_packs"]
    }
    selected = [packs[pack_id] for pack_id in unit["context_pack_ids"]]
    context = TaskContext(
        task_type=TaskType(unit["task_type"]),
        document_id=unit["document_id"],
        document_type=str(artifacts["document_profile"]["document_type"]),
        complexity=(
            TaskComplexity.COMPLEX
            if unit["route_class"] == "semantic_ambiguity"
            else TaskComplexity.SIMPLE
        ),
        risk_level=(
            RiskLevel.MEDIUM
            if unit["route_class"] == "semantic_ambiguity"
            else RiskLevel.LOW
        ),
        input_token_estimate=sum(pack.token_estimate for pack in selected),
        has_ambiguous_fields=unit["route_class"] == "semantic_ambiguity",
        has_cross_table_context=any(pack.table_context_ids for pack in selected),
        metadata={"stage3a_route_class": unit["route_class"]},
    )
    policy = load_routing_policy(settings)
    router = CanaryStage3APlanningRouter(policy)
    executor = RoutedExecutor(
        provider=NoProviderCallsAllowed(),
        policy=policy,
        settings=settings,
        router=router,
    )
    decision = router.route(context)
    request = build_provider_request(
        decision,
        _with_response_schema(unit["messages"], _response_model(unit["task_family"])),
    )
    cache_key = executor.resolve_cache_key(
        context=context,
        messages=unit["messages"],
        prompt_version=unit["prompt_version"],
        schema_version=unit["schema_version"],
    )
    rebuilt = dict(unit)
    rebuilt["cache_key"] = cache_key
    rebuilt["model"] = str(decision.model_name)
    rebuilt["model_tier"] = decision.model_tier.value
    rebuilt["thinking"] = decision.thinking_mode.value
    rebuilt["reasoning_effort"] = decision.reasoning_effort
    return request, rebuilt


def _verify_frozen_inputs(settings: Settings) -> tuple[dict[str, Any], dict[str, Any]]:
    plan_root = settings.project_root / PLAN_ROOT_REL
    failure_root = settings.project_root / FAILURE_ROOT_REL
    for name, expected in APPROVED_SHA256.items():
        path = plan_root / name
        if not path.is_file() or _sha(path) != expected:
            raise CanaryStage3AIdentityError(f"frozen planning SHA changed: {name}")
    for name, expected in FAILURE_EVIDENCE_SHA256.items():
        path = failure_root / name
        if not path.is_file() or _sha(path) != expected:
            raise CanaryStage3AIdentityError(f"frozen mismatch evidence SHA changed: {name}")
    stability = json.loads((plan_root / "canary_stage3a_stability_proof.json").read_text())
    if stability.get("run_payload_sha256") != [STABLE_REPLAN_SHA256] * 3:
        raise CanaryStage3AIdentityError("original stable replan SHA changed")
    ledger = settings.project_root / STAGE2_LEDGER_REL
    if not ledger.is_file() or _sha(ledger) != STAGE2_LEDGER_SHA256:
        raise CanaryStage3AIdentityError("Stage2 ledger SHA changed")
    frozen, loaded = _freeze_stage2(settings)
    if frozen["aggregate"]["stage2_aggregate_ledger_sha256"] != STAGE2_LEDGER_SHA256:
        raise CanaryStage3AIdentityError("Stage2 frozen ledger binding changed")
    if frozen["aggregate"]["sunk_usage"] != AGGREGATE_BASELINE:
        raise CanaryStage3AIdentityError("Stage2 aggregate usage changed")
    execution = json.loads((plan_root / "canary_stage3a_execution_plan.json").read_text())
    units = execution.get("extraction_units")
    if not isinstance(units, list) or len(units) != 40:
        raise CanaryStage3AIdentityError("original extraction unit set changed")
    return {"execution": execution, "frozen_stage2": frozen}, loaded


def _assert_no_locks(settings: Settings) -> list[str]:
    locks: list[str] = []
    roots = [
        settings.project_root / PLAN_ROOT_REL,
        settings.project_root / FAILURE_ROOT_REL,
        settings.project_root / OUTPUT_ROOT_REL,
        settings.project_root / "data/real_data/literature/03_stage2/documents/real",
        settings.project_root / "data/real_data/literature/04_stage3a/documents/real",
    ]
    for root in roots:
        if root.exists():
            locks.extend(str(path) for path in root.rglob("run.lock"))
    if locks:
        raise CanaryStage3AIdentityError(f"active run.lock found: {locks}")
    return locks


def _build_payloads(settings: Settings) -> dict[str, Any]:
    frozen_inputs, loaded = _verify_frozen_inputs(settings)
    _assert_no_locks(settings)
    execution = frozen_inputs["execution"]
    original_units = cast(list[dict[str, Any]], execution["extraction_units"])
    migrations: list[dict[str, Any]] = []
    executor_units: list[dict[str, Any]] = []
    non_newline: list[dict[str, Any]] = []
    for unit in original_units:
        request, rebuilt = _runtime_request(
            settings=settings,
            unit=unit,
            artifacts=loaded[str(unit["document_id"])],
        )
        executor_bytes = canonical_request_payload_bytes(request)
        legacy_bytes = _legacy_planner_payload_bytes(request)
        proof = strict_single_lf_equivalence(legacy_bytes, executor_bytes)
        legacy_sha = hashlib.sha256(legacy_bytes).hexdigest()
        executor_sha = canonical_request_payload_hash(request)
        changes = identity_changes(unit, rebuilt)
        if legacy_sha != unit["request_sha256"]:
            proof["errors"].append("legacy_sha_does_not_match_frozen_plan")
        if changes:
            proof["errors"].append("frozen_identity_fields_changed")
        proof["errors"] = sorted(set(proof["errors"]))
        proof["eligible"] = not proof["errors"]
        migration = {
            "execution_id": unit["execution_id"],
            "document_id": unit["document_id"],
            "task": unit["task_type"],
            "legacy_request_sha256": legacy_sha,
            "executor_request_sha256": executor_sha,
            "legacy_byte_length": len(legacy_bytes),
            "executor_byte_length": len(executor_bytes),
            "removed_byte_hex": "0a" if proof["eligible"] else None,
            "semantic_payload_changed": False,
            "targets_changed": "target_ids" in changes,
            "evidence_scope_changed": any(
                field in changes
                for field in ("context_pack_ids", "evidence_whitelist", "table_whitelist")
            ),
            "route_changed": any(
                field in changes
                for field in (
                    "prompt_version",
                    "schema_version",
                    "routing_version",
                    "model",
                    "model_tier",
                    "thinking",
                    "reasoning_effort",
                )
            ),
            "cache_key_changed": "cache_key" in changes,
            "migration_policy": MIGRATION_POLICY,
            "original_plan_lineage_sha256": APPROVED_SHA256,
            "original_approval_lineage_sha256": FAILURE_EVIDENCE_SHA256[
                "canary_stage3a_extraction_budget_approval.json"
            ],
            "strict_byte_equivalence": proof,
        }
        migrations.append(migration)
        if not proof["eligible"]:
            non_newline.append(migration)
        migrated_unit = dict(unit)
        migrated_unit["legacy_request_sha256"] = migrated_unit.pop("request_sha256")
        migrated_unit["request_sha256"] = executor_sha
        migrated_unit["executor_request_sha256"] = executor_sha
        migrated_unit["request_payload_hash_version"] = MIGRATION_POLICY
        executor_units.append(migrated_unit)
    if non_newline:
        raise CanaryStage3AIdentityError(
            "non-newline request identity differences found: "
            + ", ".join(str(row["execution_id"]) for row in non_newline)
        )
    request_shas = [row["request_sha256"] for row in executor_units]
    execution_ids = [row["execution_id"] for row in executor_units]
    cache_keys = [row["cache_key"] for row in executor_units]
    if len(set(request_shas)) != 40:
        raise CanaryStage3AIdentityError("executor request SHA set is not unique")
    if len(set(execution_ids)) != 40:
        raise CanaryStage3AIdentityError("execution ID set is not unique")
    per_document: dict[str, Any] = {}
    for document_id in DOCUMENT_ORDER:
        rows = [row for row in executor_units if row["document_id"] == document_id]
        per_document[document_id] = {
            "unit_count": len(rows),
            "request_set_sha256": canonical_request_payload_hash(
                [row["request_sha256"] for row in rows]
            ),
            "execution_unit_set_sha256": canonical_request_payload_hash(
                [row["execution_id"] for row in rows]
            ),
            "cache_key_set_sha256": canonical_request_payload_hash(
                [row["cache_key"] for row in rows]
            ),
        }
    aggregate_request_set_sha = canonical_request_payload_hash(request_shas)
    execution_unit_set_sha = canonical_request_payload_hash(execution_ids)
    cache_key_set_sha = canonical_request_payload_hash(cache_keys)
    contract = {
        "version": MIGRATION_POLICY,
        "status": "active_public_contract",
        "canonical_json": {
            "encoding": "utf-8",
            "sort_keys": True,
            "separators": [",", ":"],
            "ensure_ascii": False,
            "terminal_newline": False,
        },
        "implementation": {
            "bytes": "backend.llm.routing.executor.canonical_request_payload_bytes",
            "hash": "backend.llm.routing.executor.canonical_request_payload_hash",
            "executor_private_alias": "backend.llm.routing.executor._payload_hash",
        },
        "executor_backward_compatibility": {
            "units_checked": 40,
            "old_private_hash_equals_public_hash": all(
                _payload_hash(request)
                == canonical_request_payload_hash(request)
                for unit in original_units
                for request, _ in [
                    _runtime_request(
                        settings=settings,
                        unit=unit,
                        artifacts=loaded[str(unit["document_id"])],
                    )
                ]
            ),
            "cache_files_modified": 0,
            "cache_keys_changed": 0,
        },
        "consumers": ["planner", "preflight", "provider_raw_capture", "executor"],
    }
    manifest = {
        "version": VERSION,
        "status": "frozen_awaiting_approval",
        "migration_policy": MIGRATION_POLICY,
        "unit_count": 40,
        "document_order": list(DOCUMENT_ORDER),
        "per_document": per_document,
        "aggregate_executor_request_set_sha256": aggregate_request_set_sha,
        "execution_unit_set_sha256": execution_unit_set_sha,
        "cache_key_set_sha256": cache_key_set_sha,
        "original_planner_request_set_sha256": execution["request_set_sha256"],
        "original_execution_unit_set_sha256": execution["execution_id_set_sha256"],
        "original_cache_key_set_sha256": execution["cache_key_set_sha256"],
        "original_plan_sha256": APPROVED_SHA256,
        "stage2_ledger_sha256": STAGE2_LEDGER_SHA256,
    }
    byte_proof = {
        "version": VERSION,
        "policy": MIGRATION_POLICY,
        "units_checked": 40,
        "newline_only_units": 40,
        "non_newline_difference_units": 0,
        "crlf_units": 0,
        "multiple_trailing_newline_units": 0,
        "semantic_payload_changes": 0,
        "target_changes": 0,
        "evidence_scope_changes": 0,
        "route_changes": 0,
        "cache_key_changes": 0,
        "all_eligible": True,
        "migration_rows_sha256": hashlib.sha256(_jsonl_bytes(migrations)).hexdigest(),
    }
    original_budget = json.loads(
        (settings.project_root / PLAN_ROOT_REL / "canary_stage3a_budget_proposal.json").read_text()
    )
    original_approval = json.loads(
        (
            settings.project_root
            / FAILURE_ROOT_REL
            / "canary_stage3a_extraction_budget_approval.json"
        ).read_text()
    )
    document_attempts = {
        "LIT-BE96EA1BB581": {
            "formal_extraction_calls": 7,
            "structured_repair_reserve": 1,
            "transport_reserve": 3,
            "maximum_incremental_attempts": 11,
        },
        "PAT-7A94C83A6C17": {
            "formal_extraction_calls": 11,
            "structured_repair_reserve": 2,
            "transport_reserve": 3,
            "maximum_incremental_attempts": 16,
        },
        "LIT-E41A64C91F28": {
            "formal_extraction_calls": 22,
            "structured_repair_reserve": 3,
            "transport_reserve": 3,
            "maximum_incremental_attempts": 28,
        },
    }
    budget = {
        "version": VERSION,
        "status": "awaiting_explicit_execution_identity_approval",
        "approval_scope": "extraction_only_request_identity_rebinding",
        "provider_calls_authorized": 0,
        "aggregate_executor_request_set_sha256": aggregate_request_set_sha,
        "executor_request_sha256": request_shas,
        "execution_ids": execution_ids,
        "cache_keys": cache_keys,
        "per_document": document_attempts,
        "aggregate": {
            "formal_extraction_calls": 40,
            "structured_repair_reserve": 6,
            "transport_reserve": 9,
            "maximum_incremental_attempts": 55,
        },
        "incremental_input_output_hard_cap": original_budget[
            "stage3a_incremental_hard_cap_proposal"
        ],
        "canary_cumulative_hard_cap": original_approval["canary_cumulative_hard_cap"],
        "budget_numbers_changed": False,
        "old_budget_approval_applies_to_new_request_set": False,
        "original_budget_proposal_sha256": APPROVED_SHA256[
            "canary_stage3a_budget_proposal.json"
        ],
        "original_budget_approval_sha256": FAILURE_EVIDENCE_SHA256[
            "canary_stage3a_extraction_budget_approval.json"
        ],
    }
    return {
        "contract": contract,
        "migrations": migrations,
        "executor_units": executor_units,
        "manifest": manifest,
        "byte_proof": byte_proof,
        "budget": budget,
        "frozen_stage2": frozen_inputs["frozen_stage2"],
    }


def run(*, output_root: Path | None = None) -> dict[str, Any]:
    settings = Settings()
    root = output_root or settings.project_root / OUTPUT_ROOT_REL
    ledger_path = settings.project_root / STAGE2_LEDGER_REL
    stage2_before = _sha(ledger_path)
    first = _build_payloads(settings)
    second = _build_payloads(settings)
    third = _build_payloads(settings)
    stable_keys = ("contract", "migrations", "executor_units", "manifest", "byte_proof", "budget")
    run_hashes = [
        canonical_request_payload_hash({key: payload[key] for key in stable_keys})
        for payload in (first, second, third)
    ]
    if len(set(run_hashes)) != 1:
        raise CanaryStage3AIdentityError("three identity rebuilds are not stable")
    paths = {
        "request_payload_hash_contract.json": _artifact_bytes(first["contract"]),
        "request_identity_migration.jsonl": _jsonl_bytes(first["migrations"]),
        "executor_request_units.jsonl": _jsonl_bytes(first["executor_units"]),
        "executor_request_set_manifest.json": _artifact_bytes(first["manifest"]),
        "byte_equivalence_proof.json": _artifact_bytes(first["byte_proof"]),
        "budget_rebinding_proposal.json": _artifact_bytes(first["budget"]),
    }
    first_write_sha = {
        name: _write_once_bytes(root / name, content) for name, content in paths.items()
    }
    second_write_sha = {
        name: _write_once_bytes(root / name, content) for name, content in paths.items()
    }
    third_write_sha = {
        name: _write_once_bytes(root / name, content) for name, content in paths.items()
    }
    routing_before = {
        document_id: first["frozen_stage2"][document_id]["stage2_routing_log_sha256"]
        for document_id in DOCUMENT_ORDER
    }
    stability = {
        "version": VERSION,
        "status": "stable_three_rebuilds",
        "run_payload_sha256": run_hashes,
        "all_run_payloads_identical": len(set(run_hashes)) == 1,
        "artifact_sha256_first_write": first_write_sha,
        "artifact_sha256_second_noop": second_write_sha,
        "artifact_sha256_third_noop": third_write_sha,
        "write_once_noop_proven": first_write_sha == second_write_sha == third_write_sha,
        "executor_request_sha_stable_count": 40,
        "cache_key_stable_count": 40,
        "stage2_ledger_sha256_before": stage2_before,
        "stage2_ledger_sha256_after": _sha(ledger_path),
        "stage2_routing_sha256_before": routing_before,
        "stage2_routing_sha256_after": {
            document_id: _freeze_stage2(settings)[0][document_id][
                "stage2_routing_log_sha256"
            ]
            for document_id in DOCUMENT_ORDER
        },
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "run_locks": [],
    }
    stability_sha = _write_once(root / "execution_identity_stability_proof.json", stability)
    # A final no-op establishes the stability artifact's own write-once behavior.
    if _write_once(root / "execution_identity_stability_proof.json", stability) != stability_sha:
        raise CanaryStage3AIdentityError("stability proof changed during no-op write")
    return {
        "version": VERSION,
        "status": "awaiting_explicit_execution_identity_approval",
        "newline_only_units": first["byte_proof"]["newline_only_units"],
        "non_newline_difference_units": 0,
        "per_document": first["manifest"]["per_document"],
        "aggregate_executor_request_set_sha256": first["manifest"][
            "aggregate_executor_request_set_sha256"
        ],
        "execution_unit_set_sha256": first["manifest"]["execution_unit_set_sha256"],
        "budget_rebinding_proposal_sha256": first_write_sha["budget_rebinding_proposal.json"],
        "stability_proof_sha256": stability_sha,
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--json-output", action="store_true")
    args = parser.parse_args()
    result = run(output_root=args.output_root)
    if args.json_output:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    else:
        print(result)


if __name__ == "__main__":
    main()
