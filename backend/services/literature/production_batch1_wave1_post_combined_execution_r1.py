"""Execute the approved PB1 Wave 1 post-combined remediation graph."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel

from backend.core.config import Settings
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.budget import BudgetedRoutedProvider, ProviderBudgetExceeded
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing.executor import (
    RoutedExecutor,
    _with_response_schema,
    build_provider_request,
    canonical_request_payload_hash,
)
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.canary_stage3a_extraction_execution import (
    _RepairGuard,
    _replay_candidates,
    _response_model,
    _unit_context,
    _validate_response_scope,
)
from backend.services.literature.canary_stage3a_planner import CanaryStage3APlanningRouter
from backend.services.literature.production_batch1_wave1_next_stage_execution_r1 import (
    _context,
    _NoInternalRetryRouter,
)
from backend.services.literature.production_batch1_wave1_stage3a_extraction_r1 import (
    NextRelationResponse,
    _load_stage2_state,
)
from backend.services.literature.provider_raw_capture import RawCapturingRoutedProvider
from backend.services.literature.run_lock import RunLock
from backend.services.literature.transport_retry import classify_transport_error

VERSION = "production-batch1-wave1-post-combined-execution-r1"
PLAN_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_post_combined_remediation_r1"
)
OUTPUT_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_post_combined_execution_r1"
)
PRIOR_EXECUTION_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_next_stage_execution_r1"
)

APPROVED = {
    "input_snapshot": "0ad0c29bcc1f8ca5147b6d5af11901d4bc3eb9d94a732826267532dc169d95f9",
    "execution_proposal": "1bc0f8b1478822c221ee1e827605737de7c14728f6230f151ec1b824c217123f",
    "budget_proposal": "7c9eb1445a67e9f0091f264214c344c405f2f66f715554af1a1191a37b53cf75",
    "feasibility": "a65db95ccbe3d01d7fa577d0eac9c3b872ec76a114d6d58b3a6d67f9a0920ce4",
    "stability": "603fdbec7506036a48bd005393fbb4665530390fc1e34d9d2157a61fa822af09",
    "stage3a_units": "2686b6b8065b24ac0a245c71ce3fcede28f54f7a57f11ec84632333caf43ac28",
    "stage3b_units": "56bd4342fd45b1b38a46074e7eae2f921a715596db14c3482c3a3559ed39de7c",
    "compatibility": "e5bbf1146c54c250a148802e459cb6e736233429af3f882656f8c2f59e5dece7",
    "request_set": "12e6d9e9fb997914099cbf25916abb92577d3c234f102abef2810c04da6fda4d",
    "execution_set": "9c9f98d7b9a115a3024420c39ed6ceb8986b7a97228898bb46bb26a7a19892d4",
}
BASELINE = {"billable_calls": 282, "input_tokens": 3_022_019, "output_tokens": 562_308}
INCREMENTAL_CAP = {"billable_calls": 13, "input_tokens": 98_363, "output_tokens": 52_950}
CUMULATIVE_CAP = {"billable_calls": 295, "input_tokens": 3_120_382, "output_tokens": 615_258}
TERMINAL = {
    "provider_completed",
    "explicit_unresolved_transport",
    "explicit_unresolved_output",
    "explicit_unresolved_validation",
    "quarantined_evidence",
    "quarantined_dependency",
}


class PostCombinedExecutionError(RuntimeError):
    """The approved remediation graph cannot be executed safely."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _atomic(path: Path, content: bytes) -> None:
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


def _write_json(path: Path, value: Any) -> None:
    _atomic(path, _canonical_bytes(value))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    _atomic(path, b"".join(_canonical_bytes(row) for row in rows))


def _write_once(path: Path, value: Any) -> str:
    content = _canonical_bytes(value)
    if path.exists() and path.read_bytes() != content:
        raise PostCombinedExecutionError(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise PostCombinedExecutionError(f"expected JSON object: {path}")
    return cast(dict[str, Any], value)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _root(settings: Settings) -> Path:
    return settings.project_root / OUTPUT_REL


def _plan_root(settings: Settings) -> Path:
    return settings.project_root / PLAN_REL


def _prior_root(settings: Settings) -> Path:
    return settings.project_root / PRIOR_EXECUTION_REL


def _response_for(unit: dict[str, Any]) -> type[BaseModel]:
    if str(unit["execution_id"]).startswith("S3A-"):
        return _response_model(str(unit["task_family"]))
    return NextRelationResponse


def _context_for(
    unit: dict[str, Any], loaded: dict[str, dict[str, Any]]
) -> Any:
    if str(unit["execution_id"]).startswith("S3A-"):
        return _unit_context(unit, loaded[str(unit["document_id"])])
    return _context(
        document_id=str(unit["document_id"]),
        task_type=TaskType.LITERATURE_SAMPLE_RELATION_RESOLUTION,
        route_medium=False,
        content=str(unit["messages"][-1]["content"]),
    )


def _validate(unit: dict[str, Any], parsed: BaseModel) -> None:
    if str(unit["execution_id"]).startswith("S3A-"):
        _validate_response_scope(unit, parsed)
        return
    value = cast(NextRelationResponse, parsed)
    if value.pack_id != unit["execution_id"]:
        raise PostCombinedExecutionError("relation response pack ID mismatch")
    targets = set(cast(list[str], unit["target_ids"]))
    evidence = set(cast(list[str], unit["evidence_whitelist"]))
    seen = [row.target_candidate_id for row in value.suggestions]
    if len(seen) != len(set(seen)) or set(seen) != targets:
        raise PostCombinedExecutionError("relation target coverage mismatch")
    for row in value.suggestions:
        if row.related_candidate_id and row.related_candidate_id not in targets:
            raise PostCombinedExecutionError("related candidate outside local pack")
        if not set(row.evidence_ids).issubset(evidence):
            raise PostCombinedExecutionError("relation evidence outside frozen pack")


def _gate(settings: Settings) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    plan = _plan_root(settings)
    files = {
        "input_snapshot": "input_snapshot.json",
        "execution_proposal": "execution_proposal.json",
        "budget_proposal": "budget_proposal.json",
        "feasibility": "output_feasibility.json",
        "stability": "stability_proof.json",
        "stage3a_units": "stage3a_table_extraction_units.jsonl",
        "stage3b_units": "stage3b_output_recovery_units.jsonl",
        "compatibility": "stage3b_pack_id_compatibility_adjudication.json",
    }
    actual = {key: _sha(plan / name) for key, name in files.items()}
    if actual != {key: APPROVED[key] for key in files}:
        raise PostCombinedExecutionError(f"approved planning artifact changed: {actual}")
    previous_ledger = _json(_prior_root(settings) / "next_stage_cumulative_ledger.json")
    if previous_ledger["cumulative"] != BASELINE:
        raise PostCombinedExecutionError("approved baseline ledger changed")
    units = [
        *_jsonl(plan / "stage3a_table_extraction_units.jsonl"),
        *_jsonl(plan / "stage3b_output_recovery_units.jsonl"),
    ]
    if len(units) != 9 or len({row["execution_id"] for row in units}) != 9:
        raise PostCombinedExecutionError("approved unit graph is not exactly 9 unique units")
    request_set = canonical_request_payload_hash([row["request_sha256"] for row in units])
    execution_set = canonical_request_payload_hash([row["execution_id"] for row in units])
    if request_set != APPROVED["request_set"] or execution_set != APPROVED["execution_set"]:
        raise PostCombinedExecutionError("approved request or execution set changed")
    if len({row["cache_key"] for row in units}) != 9:
        raise PostCombinedExecutionError("cache collision")
    if any(
        row["model_tier"] != "pro"
        or row["thinking"] != "disabled"
        or int(row["serialized_input_tokens"]) >= 45_000
        or int(row["worst_case_json_tokens"]) >= 6_000
        for row in units
    ):
        raise PostCombinedExecutionError("route or feasibility contract changed")
    _, loaded = _load_stage2_state(settings)
    policy = load_routing_policy(settings)
    resolver = RoutedExecutor(
        provider=cast(Any, None),
        policy=policy,
        settings=settings,
        router=CanaryStage3APlanningRouter(policy),
    )
    for unit in units:
        context = _context_for(unit, loaded)
        decision = resolver.router.route(context)
        request = build_provider_request(
            decision,
            _with_response_schema(unit["messages"], _response_for(unit)),
        )
        if canonical_request_payload_hash(request) != unit["request_sha256"]:
            raise PostCombinedExecutionError(
                f"preflight request identity drift: {unit['execution_id']}"
            )
        cache_key = resolver.resolve_cache_key(
            context=context,
            messages=unit["messages"],
            prompt_version=unit["prompt_version"],
            schema_version=unit["schema_version"],
        )
        if cache_key != unit["cache_key"]:
            raise PostCombinedExecutionError(
                f"preflight cache identity drift: {unit['execution_id']}"
            )
    if list(settings.project_root.glob("data/real_data/literature/**/run.lock")):
        raise PostCombinedExecutionError("active run.lock exists")
    preflight = {
        "version": VERSION,
        "status": "valid_awaiting_explicit_provider_execution_approval",
        "frozen_sha256": APPROVED,
        "baseline": BASELINE,
        "incremental_hard_cap": INCREMENTAL_CAP,
        "cumulative_hard_cap": CUMULATIVE_CAP,
        "formal_provider_units": 9,
        "stage3a_units": 7,
        "stage3b_units": 2,
        "structured_repair_reserve": 1,
        "transport_retry_reserve": 3,
        "provider_concurrency": 1,
        "downstream_provider_calls_authorized": 0,
    }
    _write_once(_root(settings) / "execution_preflight.json", preflight)
    return units, loaded


def _require_explicit_approval(settings: Settings) -> None:
    path = _root(settings) / "explicit_provider_execution_approval.json"
    if not path.is_file():
        raise PostCombinedExecutionError("explicit provider execution approval is missing")
    approval = _json(path)
    expected = {
        "status": "approved",
        "request_set_sha256": APPROVED["request_set"],
        "execution_unit_set_sha256": APPROVED["execution_set"],
        "execution_proposal_sha256": APPROVED["execution_proposal"],
        "budget_proposal_sha256": APPROVED["budget_proposal"],
        "cumulative_hard_cap": CUMULATIVE_CAP,
        "formal_provider_units": 9,
    }
    if {key: approval.get(key) for key in expected} != expected:
        raise PostCombinedExecutionError("explicit provider execution approval is invalid")


def _terminal_status(exc: Exception, *, stage3b: bool) -> str:
    text = f"{type(exc).__name__}: {exc}".casefold()
    if any(token in text for token in ("connect", "dns", "tls", "timeout", "protocol")):
        return "explicit_unresolved_transport"
    if any(token in text for token in ("empty", "length", "output", "json", "schema")):
        return "explicit_unresolved_output"
    if "evidence" in text or "table outside" in text:
        return "quarantined_evidence"
    return "quarantined_dependency" if stage3b else "explicit_unresolved_validation"


def _execute(
    settings: Settings,
    units: list[dict[str, Any]],
    loaded: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    root = _root(settings)
    checkpoint_path = root / "execution_checkpoint.json"
    checkpoint = (
        _json(checkpoint_path)
        if checkpoint_path.is_file()
        else {
            "version": VERSION,
            "terminal_results": {},
            "attempt_history": {},
            "transport_retries": 0,
            "structured_repairs": 0,
        }
    )
    initial = (
        _json(root / "incremental_ledger.json")
        if (root / "incremental_ledger.json").is_file()
        else {}
    )
    routed = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_routing_cache_dir": root / "cache",
            "deepseek_routing_usage_path": root / "routing" / "routing_usage.csv",
            "deepseek_allow_model_fallback": False,
        }
    )
    capturing = RawCapturingRoutedProvider(
        DeepSeekClient(routed, MockLLMClient()),
        capture_root=root / "raw_provider_responses",
        forbidden_secrets=(routed.deepseek_api_key or "",),
        execution_unit_ids={row["request_sha256"]: row["execution_id"] for row in units},
    )
    repair = _RepairGuard(
        capturing,
        maximum=1,
        initial=int(cast(int, checkpoint.get("structured_repairs") or 0)),
    )

    def snapshot(value: dict[str, int]) -> None:
        for key, maximum in INCREMENTAL_CAP.items():
            if int(value[key]) > maximum:
                raise ProviderBudgetExceeded(f"incremental {key} exceeded")
        cumulative = {key: BASELINE[key] + int(value[key]) for key in BASELINE}
        for key, maximum in CUMULATIVE_CAP.items():
            if cumulative[key] > maximum:
                raise ProviderBudgetExceeded(f"cumulative {key} exceeded")
        _write_json(root / "incremental_ledger.json", value)
        _write_json(
            root / "cumulative_ledger.json",
            {"baseline": BASELINE, "incremental": value, "cumulative": cumulative},
        )

    budgeted = BudgetedRoutedProvider(
        repair,
        RealAPIBudget(
            max_billable_calls=INCREMENTAL_CAP["billable_calls"],
            max_input_tokens=INCREMENTAL_CAP["input_tokens"],
            max_output_tokens=INCREMENTAL_CAP["output_tokens"],
        ),
        # The graph contains exactly nine semantic units; the extra allowance
        # is reachable only when the same frozen unit consumes transport retry.
        max_semantic_calls=12,
        max_transport_retry_attempts=3,
        preserve_max_output_tokens=True,
        initial_usage=initial,
        on_snapshot=snapshot,
    )
    policy = load_routing_policy(routed)
    executor = RoutedExecutor(
        provider=budgeted,
        policy=policy,
        settings=routed,
        router=cast(Any, _NoInternalRetryRouter(CanaryStage3APlanningRouter(policy))),
    )
    snapshot(budgeted.snapshot())
    terminals = cast(dict[str, dict[str, Any]], checkpoint["terminal_results"])
    histories = cast(dict[str, list[dict[str, Any]]], checkpoint["attempt_history"])
    with RunLock(root / "run.lock", VERSION):
        for unit in units:
            execution_id = str(unit["execution_id"])
            if terminals.get(execution_id, {}).get("terminal_status") in TERMINAL:
                continue
            attempts = histories.setdefault(execution_id, [])
            while True:
                before = budgeted.snapshot()
                context = _context_for(unit, loaded)
                try:
                    decision = executor.router.route(context)
                    request = build_provider_request(
                        decision,
                        _with_response_schema(unit["messages"], _response_for(unit)),
                    )
                    if canonical_request_payload_hash(request) != unit["request_sha256"]:
                        raise PostCombinedExecutionError("pre-call request identity drift")

                    def validate(value: BaseModel, frozen: dict[str, Any] = unit) -> None:
                        _validate(frozen, value)

                    result = executor.execute(
                        context=context,
                        messages=unit["messages"],
                        response_model=_response_for(unit),
                        prompt_version=unit["prompt_version"],
                        schema_version=unit["schema_version"],
                        allow_model_fallback=False,
                        parsed_result_validator=validate,
                    )
                    if result.parsed_result is None:
                        raise PostCombinedExecutionError("parsed result missing")
                    attempts.append(
                        {
                            "attempt_number": len(attempts) + 1,
                            "status": "succeeded",
                            "usage_before": before,
                            "usage_after": budgeted.snapshot(),
                            "raw_capture": capturing.last_capture,
                        }
                    )
                    terminals[execution_id] = {
                        "execution_id": execution_id,
                        "document_id": unit["document_id"],
                        "terminal_status": "provider_completed",
                        "request_sha256": unit["request_sha256"],
                        "cache_key": unit["cache_key"],
                        "target_ids": unit["target_ids"],
                        "task_family": unit.get("task_family"),
                        "parsed_result": result.parsed_result.model_dump(mode="json"),
                        "cache_hit": result.cache_hit,
                        "raw_capture": capturing.last_capture,
                        "provider_runs": [
                            row.model_dump(mode="json") for row in result.provider_provenance
                        ],
                    }
                    break
                except ProviderBudgetExceeded:
                    raise
                except Exception as exc:  # noqa: BLE001
                    retryable, error_class = classify_transport_error(exc)
                    attempts.append(
                        {
                            "attempt_number": len(attempts) + 1,
                            "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}",
                            "transport_class": error_class,
                            "retryable_transport": retryable,
                            "usage_before": before,
                            "usage_after": budgeted.snapshot(),
                            "raw_capture": capturing.last_capture,
                        }
                    )
                    retries = int(cast(int, checkpoint.get("transport_retries") or 0))
                    if retryable and retries < 3:
                        checkpoint["transport_retries"] = retries + 1
                        checkpoint["structured_repairs"] = repair.repairs
                        _write_json(checkpoint_path, checkpoint)
                        time.sleep((3.0, 10.0, 30.0)[retries])
                        continue
                    terminals[execution_id] = {
                        "execution_id": execution_id,
                        "document_id": unit["document_id"],
                        "terminal_status": _terminal_status(
                            exc, stage3b=execution_id.startswith("S3BOUT-")
                        ),
                        "request_sha256": unit["request_sha256"],
                        "cache_key": unit["cache_key"],
                        "target_ids": unit["target_ids"],
                        "task_family": unit.get("task_family"),
                        "error": f"{type(exc).__name__}: {exc}",
                        "raw_capture": capturing.last_capture,
                    }
                    break
                finally:
                    checkpoint["structured_repairs"] = repair.repairs
                    checkpoint["budget_snapshot"] = budgeted.snapshot()
                    _write_json(checkpoint_path, checkpoint)
    results = [terminals[key] for key in sorted(terminals)]
    _write_jsonl(root / "execution_results.jsonl", results)
    return {"results": results, "checkpoint": checkpoint, "usage": budgeted.snapshot()}


def _finalize_stage3a(
    settings: Settings,
    units: list[dict[str, Any]],
    loaded: dict[str, dict[str, Any]],
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    root = _root(settings)
    result_map = {row["execution_id"]: row for row in results}
    progress = {
        "units": {
            unit["execution_id"]: {
                **result_map[unit["execution_id"]],
                "status": (
                    "success"
                    if result_map[unit["execution_id"]]["terminal_status"]
                    == "provider_completed"
                    else "explicit_unresolved"
                ),
            }
            for unit in units
        }
    }
    candidates, issues = _replay_candidates(
        settings,
        units,
        loaded["LIT-839AB8306AF0"],
        progress,
    )
    candidates = sorted(candidates, key=lambda row: row.candidate_id)
    issues = sorted(issues, key=lambda row: row.issue_id)
    payloads: dict[str, str] = {}
    for candidate in candidates:
        payload = candidate.model_dump(mode="json")
        digest = canonical_request_payload_hash(payload)
        previous = payloads.setdefault(candidate.candidate_id, digest)
        if previous != digest:
            raise PostCombinedExecutionError(
                f"same-ID/different-payload: {candidate.candidate_id}"
            )
    candidate_rows = [row.model_dump(mode="json") for row in candidates]
    issue_rows = [row.model_dump(mode="json") for row in issues]
    _write_jsonl(root / "stage3a_extraction_candidates.jsonl", candidate_rows)
    _write_jsonl(root / "stage3a_extraction_issues.jsonl", issue_rows)
    snapshot = root / "stage3a_immutable_candidate_snapshot.jsonl"
    _write_jsonl(snapshot, candidate_rows)
    statuses = Counter(row.validation_status.value for row in candidates)
    types = Counter(row.candidate_type.value for row in candidates)
    manifest = {
        "version": VERSION,
        "document_id": "LIT-839AB8306AF0",
        "immutable": True,
        "candidate_count": len(candidates),
        "candidate_snapshot_sha256": _sha(snapshot),
        "issue_sha256": _sha(root / "stage3a_extraction_issues.jsonl"),
        "terminal_unit_set_sha256": canonical_request_payload_hash(
            sorted(unit["execution_id"] for unit in units)
        ),
        "same_id_different_payload": 0,
    }
    _write_json(root / "stage3a_immutable_candidate_snapshot_manifest.json", manifest)
    unresolved_context = [
        row
        for row in _jsonl(
            settings.project_root / PLAN_REL / "ambiguity_terminal_dispositions.jsonl"
        )
        if row["disposition"] == "unresolved_for_review"
    ]
    completeness = {
        "version": VERSION,
        "status": "zero_call_concrete_completeness_replan_required",
        "candidate_snapshot_sha256": manifest["candidate_snapshot_sha256"],
        "provider_calls_authorized": 0,
        "extracted_context_pack_count": len(
            {pack for unit in units for pack in unit["context_pack_ids"]}
        ),
        "unresolved_context_or_table_targets": len(unresolved_context),
        "unresolved_targets_are_terminal_inputs": True,
        "completeness_derived_issues_are_inputs": False,
        "same_wave_dependency_allowed": False,
        "next_action": (
            "build immutable local projections for extracted packs and Python-close all "
            "unresolved/context-only evidence"
        ),
    }
    _write_json(root / "stage3a_completeness_zero_call_handoff.json", completeness)
    report = {
        "version": VERSION,
        "document_id": "LIT-839AB8306AF0",
        "status": "extraction_complete_awaiting_completeness",
        "candidate_count": len(candidates),
        "candidate_type_counts": dict(sorted(types.items())),
        "validation_status_counts": dict(sorted(statuses.items())),
        "issue_count": len(issues),
        "same_id_different_payload": 0,
        "snapshot_sha256": manifest["candidate_snapshot_sha256"],
        "provider_calls_authorized_for_completeness": 0,
    }
    _write_json(root / "stage3a_extraction_report.json", report)
    return report


def _finalize_stage3b(
    settings: Settings,
    units: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    root = _root(settings)
    result_map = {row["execution_id"]: row for row in results}
    compatibility = _json(
        settings.project_root
        / PLAN_REL
        / "stage3b_pack_id_compatibility_adjudication.json"
    )["items"]
    recovered = []
    for unit in units:
        result = result_map[unit["execution_id"]]
        recovered.append(
            {
                "execution_id": unit["execution_id"],
                "original_execution_id": unit["original_execution_id"],
                "terminal_status": result["terminal_status"],
                "request_sha256": unit["request_sha256"],
                "cache_key": unit["cache_key"],
                "route": "pro/disabled",
                "target_count": len(unit["target_ids"]),
                "raw_capture": result.get("raw_capture"),
                "formal_entity_created": False,
            }
        )
    terminal = [row["terminal_status"] for row in [*compatibility, *recovered]]
    report = {
        "version": VERSION,
        "document_id": "LIT-06D61C06BBA7",
        "status": "stage3b_relation_remediation_terminal",
        "compatibility_adjudications": compatibility,
        "output_recovery_results": recovered,
        "all_four_original_packs_terminal": len(terminal) == 4,
        "formal_package_changed": False,
        "formal_measurements": 0,
        "formal_measurement_orphan": 0,
        "active_stage3b_revision_unchanged": (
            "production-batch1-wave1-stage3b-execution-r1-revision2"
        ),
        "next_provider_calls_authorized": 0,
    }
    _write_json(root / "stage3b_reconciliation_overlay.json", report)
    return report


def _artifact_snapshot(root: Path) -> dict[str, str]:
    ignored = {"resume_proof.json", "run.lock"}
    return {
        path.relative_to(root).as_posix(): _sha(path)
        for path in sorted(item for item in root.rglob("*") if item.is_file())
        if path.name not in ignored
    }


def resume(settings: Settings) -> dict[str, Any]:
    root = _root(settings)
    before = _artifact_snapshot(root)
    ledger_before = _json(root / "cumulative_ledger.json")
    checkpoint = _json(root / "execution_checkpoint.json")
    if len(checkpoint["terminal_results"]) != 9:
        raise PostCombinedExecutionError("resume found incomplete execution graph")
    after = _artifact_snapshot(root)
    ledger_after = _json(root / "cumulative_ledger.json")
    proof = {
        "version": VERSION,
        "resumed": True,
        "provider_calls_added": 0,
        "unchanged": before == after and ledger_before == ledger_after,
        "artifact_sha256_before": before,
        "artifact_sha256_after": after,
        "ledger_before": ledger_before,
        "ledger_after": ledger_after,
    }
    if not proof["unchanged"]:
        raise PostCombinedExecutionError("resume changed artifacts")
    _write_json(root / "resume_proof.json", proof)
    return proof


def run(*, resume_only: bool = False, preflight_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    if resume_only:
        return resume(settings)
    units, loaded = _gate(settings)
    if preflight_only:
        return {
            "version": VERSION,
            "status": "valid_awaiting_explicit_provider_execution_approval",
            "provider_calls": 0,
            "unit_count": len(units),
            "request_set_sha256": APPROVED["request_set"],
            "execution_unit_set_sha256": APPROVED["execution_set"],
            "cumulative_hard_cap": CUMULATIVE_CAP,
        }
    _require_explicit_approval(settings)
    execution = _execute(settings, units, loaded)
    stage3a_units = [row for row in units if str(row["execution_id"]).startswith("S3A-")]
    stage3b_units = [row for row in units if str(row["execution_id"]).startswith("S3BOUT-")]
    stage3a = _finalize_stage3a(settings, stage3a_units, loaded, execution["results"])
    stage3b = _finalize_stage3b(settings, stage3b_units, execution["results"])
    report = {
        "version": VERSION,
        "status": "post_combined_execution_complete",
        "results": execution["results"],
        "usage": execution["usage"],
        "cumulative_ledger": _json(_root(settings) / "cumulative_ledger.json")["cumulative"],
        "stage3a": stage3a,
        "stage3b": stage3b,
        "provider_calls_authorized_for_next_gate": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
    }
    _write_json(_root(settings) / "execution_report.json", report)
    report["resume"] = resume(settings)
    _write_json(_root(settings) / "execution_report_revision1.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(resume_only=args.resume_only, preflight_only=args.preflight_only),
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
