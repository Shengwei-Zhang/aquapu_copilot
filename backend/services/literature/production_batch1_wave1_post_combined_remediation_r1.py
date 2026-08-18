"""Freeze the zero-call plan after PB1 Wave 1 combined next-stage execution."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.llm.routing.task_types import TaskType
from backend.services.literature.canary_stage3a_planner import _pack_batches
from backend.services.literature.production_batch1_wave1_next_stage_execution_r1 import (
    _stage3b_runtime,
)
from backend.services.literature.production_batch1_wave1_stage3a_extraction_r1 import (
    NextRelationResponse,
    _load_stage2_state,
    _read_jsonl,
    _request_contract,
)

VERSION = "production-batch1-wave1-post-combined-remediation-r1"
OUTPUT_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_post_combined_remediation_r1"
)
EXECUTION_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_next_stage_execution_r1"
)
PLAN_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_stage3a_zero_call_plan_r1"
)
NEXT_PLAN_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_next_stage_zero_call_plan_r1"
)
STAGE3B_REL = Path(
    "data/real_data/literature/05_stage3b/documents/real/LIT-06D61C06BBA7/"
    "revisions/production-batch1-wave1-stage3b-execution-r1-revision2/active_artifacts"
)

BASELINE = {"billable_calls": 282, "input_tokens": 3_022_019, "output_tokens": 562_308}
EXPECTED = {
    "combined_request_set": "095fbade42233ff11df073e8fcd25a070056a3d83a694e63550e981f954fc9c5",
    "execution_report": "7e4f03473f087350aa2adbea503625e9e5375d8a627a917caa4eb342903805c3",
    "execution_results": "a82b156ad0bce02e2a13c0df67e651ce65c157695b0439c58bac48c9794cb25d",
    "execution_checkpoint": "f5c504e497f62b4b96c54ec7d2cf93cc1c4fa2cdca23aa53d069d3b9330b9fea",
    "ambiguity_report": "da9d1769962a9f76e971a235ef94c64ad068fd5421f1f8ef7653d8be3769a8fc",
    "zero_call_replan": "f8325baf42752ec43410fa4e0acddbc799e0ad6b3d2d2f13b0698935bf1c4d63",
    "stage3b_report": "4dcd97f5fa4e5280037576d3052b4db2369bf57ec90db737dee94de574b4c4c3",
    "stage3b_checkpoint": "4e6deb15336af2c5c1e4057f4d38ca618496d1c8151e234d56add90178ad36de",
    "stage3b_usage": "64d4506b648ea4c9d795e9a23bc05c54a206b63fd1dce50e8ce627afd98b29db",
}

RESOLVED_TABLE_TASKS = {
    "TBL-3A6D5DDF4E2602CAE53F": ["sample_formulation", "test_method", "measurement"],
    "TBL-5C1B3873970B9100A792": ["measurement"],
    "TBL-69FB888F6E314A06957A": ["sample_formulation"],
    "TBL-B9AA52637D49295E913B": ["test_method", "measurement"],
    "TBL-EE3645A4AB52B9E2404E": [],
}
OUTPUT_EXHAUSTED_IDS = {
    "S3BPLAN-32E21CCEDDA2419E285F",
    "S3BPLAN-CDF79A3E5AD21AB85931",
}
PACK_ID_COMPAT_IDS = {
    "S3BPLAN-A21BB1E8113075E5A490",
    "S3BPLAN-F6E80F1F6C737E0BC70D",
}


class PostCombinedPlanningError(RuntimeError):
    """The immutable post-combined planning contract cannot be proven."""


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


def _write_once(path: Path, content: bytes) -> str:
    if path.exists() and path.read_bytes() != content:
        raise PostCombinedPlanningError(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise PostCombinedPlanningError(f"expected JSON object: {path}")
    return cast(dict[str, Any], value)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _tree_sha(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _preflight(settings: Settings) -> dict[str, Any]:
    execution = settings.project_root / EXECUTION_REL
    stage3b = settings.project_root / STAGE3B_REL
    actual = {
        "execution_report": _sha(execution / "next_stage_execution_report_revision1.json"),
        "execution_results": _sha(execution / "next_stage_results.jsonl"),
        "execution_checkpoint": _sha(execution / "next_stage_execution_checkpoint.json"),
        "ambiguity_report": _sha(execution / "ambiguity_reconciliation_report.json"),
        "zero_call_replan": _sha(execution / "blocked_documents_stage3a_zero_call_replan.json"),
        "stage3b_report": _sha(stage3b / "stage3b_report.json"),
        "stage3b_checkpoint": _sha(stage3b / "stage3b_checkpoint.json"),
        "stage3b_usage": _sha(stage3b / "usage_report.json"),
    }
    expected = {key: EXPECTED[key] for key in actual}
    if actual != expected:
        raise PostCombinedPlanningError(f"frozen input changed: {actual}")
    ledger = _json(execution / "next_stage_cumulative_ledger.json")["cumulative"]
    if ledger != BASELINE:
        raise PostCombinedPlanningError(f"ledger changed: {ledger}")
    results = _jsonl(execution / "next_stage_results.jsonl")
    if len(results) != 10 or len({row["execution_id"] for row in results}) != 10:
        raise PostCombinedPlanningError("combined result set is not exactly 10 unique units")
    if list(settings.project_root.glob("data/real_data/literature/**/run.lock")):
        raise PostCombinedPlanningError("active run.lock exists")
    stage2 = {}
    for document_id in ("LIT-839AB8306AF0", "PAT-90CA31F13A9A"):
        document_root = settings.literature_v2_stage2_root / "real" / document_id
        pointer = _json(document_root / "stage2_active_revision.json")
        active = document_root / str(pointer["active_artifacts"])
        stage2[document_id] = {
            "active_revision": pointer["active_revision"],
            "active_revision_pointer_sha256": _sha(document_root / "stage2_active_revision.json"),
            "artifact_manifest_sha256": _sha(active / "artifact_manifest.json"),
            "active_artifact_tree_sha256": _tree_sha(active),
        }
    return {
        "version": VERSION,
        "status": "valid",
        "provider_calls": 0,
        "frozen_sha256": actual,
        "ledger": ledger,
        "stage2": stage2,
        "result_terminal_counts": {
            status: sum(row["terminal_status"] == status for row in results)
            for status in sorted({str(row["terminal_status"]) for row in results})
        },
    }


def _ambiguity_outputs(settings: Settings) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    execution = settings.project_root / EXECUTION_REL
    dispositions = _jsonl(execution / "ambiguity_dispositions.jsonl")
    if len(dispositions) != 18:
        raise PostCombinedPlanningError("ambiguity disposition coverage changed")
    terminal_rows = []
    for row in dispositions:
        terminal_rows.append(
            {
                **row,
                "provider_ready": False,
                "candidate_creation_allowed": row["disposition"] == "table_structure_resolved",
                "unresolved_is_terminal": row["disposition"] == "unresolved_for_review",
            }
        )
    _, loaded = _load_stage2_state(settings)
    table_by_id = {
        row["table_id"]: row for row in loaded["LIT-839AB8306AF0"]["table_semantics"]
    }
    matrix = []
    for table_id, task_families in RESOLVED_TABLE_TASKS.items():
        table = table_by_id[table_id]
        matrix.append(
            {
                "document_id": "LIT-839AB8306AF0",
                "table_id": table_id,
                "caption": table.get("caption"),
                "purposes": table.get("purposes") or [],
                "task_families": task_families,
                "disposition": (
                    "provider_extraction_required" if task_families else "context_only"
                ),
                "reason": (
                    "resolved cell/header structure plus supported PU extraction purpose"
                    if task_families
                    else "NMR signal assignment has no supported formal field in this wave"
                ),
                "table_structure_adjudication_sha256": EXPECTED["ambiguity_report"],
            }
        )
    return terminal_rows, matrix


def _stage3a_units(settings: Settings) -> list[dict[str, Any]]:
    plan_root = settings.project_root / PLAN_REL / "LIT-839AB8306AF0"
    dispositions = _read_jsonl(plan_root / "stage3a_context_pack_dispositions.jsonl")
    table_to_pack: dict[str, str] = {}
    for row in dispositions:
        for table_id in row["table_context_ids"]:
            table_to_pack[str(table_id)] = str(row["context_pack_id"])
    tasks_by_pack = {
        table_to_pack[table_id]: tasks
        for table_id, tasks in RESOLVED_TABLE_TASKS.items()
        if tasks
    }
    revised = []
    for row in dispositions:
        current = dict(row)
        if row["context_pack_id"] in tasks_by_pack:
            current.update(
                {
                    "disposition": "primary_table_extraction_candidate",
                    "disposition_reason": "post-ambiguity resolved table structure",
                    "task_families": tasks_by_pack[row["context_pack_id"]],
                    "review_required_if_candidate_extracted": True,
                }
            )
        else:
            current["task_families"] = []
        revised.append(current)
    _, loaded = _load_stage2_state(settings)
    units = _pack_batches(
        settings=settings,
        document_id="LIT-839AB8306AF0",
        artifacts=loaded["LIT-839AB8306AF0"],
        dispositions=revised,
    )
    if len(units) != 7:
        raise PostCombinedPlanningError(f"expected 7 table extraction units, got {len(units)}")
    for unit in units:
        unit["provider_ready"] = True
        unit["post_ambiguity_revision"] = VERSION
        unit["stage2_context_unresolved"] = False
        unit["candidate_default_disposition"] = "review_required"
    return units


def _stage3b_outputs(
    settings: Settings,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    execution = settings.project_root / EXECUTION_REL
    results = {row["execution_id"]: row for row in _jsonl(execution / "next_stage_results.jsonl")}
    runtime = {row["execution_id"]: row for row in _stage3b_runtime(settings)}
    compatibility = []
    for execution_id in sorted(PACK_ID_COMPAT_IDS):
        row = results[execution_id]
        capture = _json(Path(row["raw_capture"]["artifact_path"]))
        parsed = json.loads(capture["raw_final_content"])
        frozen = runtime[execution_id]
        if parsed.get("pack_id") != row["document_id"]:
            raise PostCombinedPlanningError(f"unexpected legacy pack ID: {execution_id}")
        suggestions = parsed.get("suggestions") or []
        targets = set(frozen["target_ids"])
        evidence = set(frozen["evidence_whitelist"])
        for suggestion in suggestions:
            if suggestion["target_candidate_id"] not in targets:
                raise PostCombinedPlanningError(
                    f"compatibility target outside pack: {execution_id}"
                )
            if suggestion.get("related_candidate_id") not in targets:
                raise PostCombinedPlanningError(
                    f"compatibility related target outside pack: {execution_id}"
                )
            if not set(suggestion.get("evidence_ids") or []).issubset(evidence):
                raise PostCombinedPlanningError(
                    f"compatibility evidence outside pack: {execution_id}"
                )
        compatibility.append(
            {
                "execution_id": execution_id,
                "raw_content_sha256": capture["raw_content_sha256"],
                "raw_pack_id": parsed["pack_id"],
                "canonical_pack_id": execution_id,
                "policy_version": "document-id-as-pack-id-compatibility-v1",
                "raw_response_changed": False,
                "semantic_fields_changed": False,
                "target_scope_valid": True,
                "evidence_scope_valid": True,
                "suggestion_count": len(suggestions),
                "terminal_status": (
                    "validated_distinct_relation" if suggestions else "unresolved_for_review"
                ),
                "formal_entity_created": False,
            }
        )
    diagnosis = []
    recovery = []
    for old_id in sorted(OUTPUT_EXHAUSTED_IDS):
        old = results[old_id]
        frozen = runtime[old_id]
        old_payload = json.loads(frozen["messages"][-1]["content"])
        new_id = "S3BOUT-" + hashlib.sha256(
            f"{old_id}|{old['request_sha256']}|pro-disabled|pack-id-bound".encode()
        ).hexdigest()[:20].upper()
        payload = {
            **old_payload,
            "pack_id": new_id,
            "output_recovery_contract": {
                "version": "stage3b-output-recovery-v1",
                "copy_pack_id_exactly": True,
                "return_schema_json_only": True,
                "original_execution_id": old_id,
                "semantic_scope_changed": False,
            },
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "Review only the frozen local Stage3B relations. Copy pack_id exactly and "
                    "return strict schema JSON only; do not emit analysis text."
                ),
            },
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True)},
        ]
        contract = _request_contract(
            settings,
            execution_id=new_id,
            document_id=old["document_id"],
            task_type=TaskType.LITERATURE_SAMPLE_RELATION_RESOLUTION,
            messages=messages,
            response_model=NextRelationResponse,
            target_ids=frozen["target_ids"],
            evidence_ids=frozen["evidence_whitelist"],
            dependency_sha256=canonical_request_payload_hash(
                {
                    "original_dependency": frozen["dependency_sha256"],
                    "route_revision": "pro-disabled",
                    "pack_id": new_id,
                }
            ),
            route_medium=False,
        )
        if contract["model_tier"] != "pro" or contract["thinking"] != "disabled":
            raise PostCombinedPlanningError(f"output recovery route not Pro/disabled: {old_id}")
        contract.update(
            {
                "provider_ready": True,
                "messages": messages,
                "original_execution_id": old_id,
                "original_request_sha256": old["request_sha256"],
                "recovery_policy": "stage3b-output-recovery-v1",
                "worst_case_json_tokens": min(5_900, 500 + 650 * len(frozen["target_ids"])),
            }
        )
        diagnosis.append(
            {
                "original_execution_id": old_id,
                "finish_reason": "length",
                "content_length": 0,
                "original_route": "pro/enabled",
                "configured_max_output_tokens": frozen["configured_max_output_tokens"],
                "terminal_status": old["terminal_status"],
                "same_configuration_retry_allowed": False,
                "recommended_recovery_execution_id": new_id,
                "recommended_route": "pro/disabled",
            }
        )
        recovery.append(contract)
    return (
        {
            "policy_version": "document-id-as-pack-id-compatibility-v1",
            "items": compatibility,
        },
        diagnosis,
        recovery,
    )


def _build(settings: Settings) -> dict[str, bytes]:
    preflight = _preflight(settings)
    ambiguity, table_matrix = _ambiguity_outputs(settings)
    stage3a_units = _stage3a_units(settings)
    compatibility, diagnosis, stage3b_units = _stage3b_outputs(settings)
    all_units = [*stage3a_units, *stage3b_units]
    if len({row["execution_id"] for row in all_units}) != len(all_units):
        raise PostCombinedPlanningError("execution ID collision")
    if len({row["request_sha256"] for row in all_units}) != len(all_units):
        raise PostCombinedPlanningError("request SHA collision")
    if len({row["cache_key"] for row in all_units}) != len(all_units):
        raise PostCombinedPlanningError("cache key collision")
    if any(int(row["serialized_input_tokens"]) >= 45_000 for row in all_units):
        raise PostCombinedPlanningError("serialized input feasibility failed")
    if any(int(row["worst_case_json_tokens"]) >= 6_000 for row in all_units):
        raise PostCombinedPlanningError("output feasibility failed")
    exact_input = sum(int(row["serialized_input_tokens"]) for row in all_units)
    worst_output = sum(int(row["worst_case_json_tokens"]) for row in all_units)
    formal_calls = len(all_units)
    structured_reserve = 1
    transport_reserve = 3
    planned_input = math.ceil(exact_input * 1.55)
    planned_output = math.ceil(worst_output * 1.5) + 24_000
    request_set = canonical_request_payload_hash([row["request_sha256"] for row in all_units])
    execution_set = canonical_request_payload_hash([row["execution_id"] for row in all_units])
    feasibility = {
        "version": VERSION,
        "provider_unit_count": formal_calls,
        "all_input_feasible": True,
        "all_output_feasible": True,
        "max_serialized_input_tokens": max(
            int(row["serialized_input_tokens"]) for row in all_units
        ),
        "max_worst_case_json_tokens": max(
            int(row["worst_case_json_tokens"]) for row in all_units
        ),
        "units": [
            {
                key: row[key]
                for key in (
                    "execution_id",
                    "document_id",
                    "model_tier",
                    "thinking",
                    "serialized_input_tokens",
                    "worst_case_json_tokens",
                    "request_sha256",
                    "cache_key",
                )
            }
            for row in all_units
        ],
    }
    proposal = {
        "version": VERSION,
        "status": "awaiting_explicit_execution_approval",
        "baseline": BASELINE,
        "zero_call_compatibility_adjudications": len(compatibility["items"]),
        "stage3a_unresolved_terminal_targets": sum(
            row["disposition"] == "unresolved_for_review" for row in ambiguity
        ),
        "stage3a_resolved_table_targets": sum(
            row["disposition"] == "table_structure_resolved" for row in ambiguity
        ),
        "provider_units": formal_calls,
        "stage3a_table_extraction_units": len(stage3a_units),
        "stage3b_output_recovery_units": len(stage3b_units),
        "routes": {
            route: sum(
                f"{row['model_tier']}/{row['thinking']}" == route for row in all_units
            )
            for route in sorted(
                {f"{row['model_tier']}/{row['thinking']}" for row in all_units}
            )
        },
        "request_set_sha256": request_set,
        "execution_unit_set_sha256": execution_set,
        "same_wave_dependency_count": 0,
        "provider_calls_authorized": 0,
    }
    budget = {
        "version": VERSION,
        "status": "awaiting_explicit_budget_approval",
        "baseline": BASELINE,
        "formal_provider_calls": formal_calls,
        "structured_repair_reserve": structured_reserve,
        "transport_retry_reserve": transport_reserve,
        "maximum_additional_attempts": formal_calls + structured_reserve + transport_reserve,
        "exact_serialized_input_tokens": exact_input,
        "planned_max_input_tokens": planned_input,
        "worst_case_json_tokens": worst_output,
        "planned_max_output_tokens": planned_output,
        "suggested_cumulative_hard_cap": {
            "billable_calls": BASELINE["billable_calls"]
            + formal_calls
            + structured_reserve
            + transport_reserve,
            "input_tokens": BASELINE["input_tokens"] + planned_input,
            "output_tokens": BASELINE["output_tokens"] + planned_output,
        },
        "unused_previous_budget_is_not_carried_forward": True,
        "provider_calls_authorized": 0,
    }
    artifacts = {
        "input_snapshot.json": _canonical_bytes(preflight),
        "ambiguity_terminal_dispositions.jsonl": b"".join(
            _canonical_bytes(row) for row in ambiguity
        ),
        "stage3a_table_extraction_matrix.jsonl": b"".join(
            _canonical_bytes(row) for row in table_matrix
        ),
        "stage3a_table_extraction_units.jsonl": b"".join(
            _canonical_bytes(row) for row in stage3a_units
        ),
        "stage3b_pack_id_compatibility_adjudication.json": _canonical_bytes(compatibility),
        "stage3b_output_exhaustion_diagnosis.json": _canonical_bytes(diagnosis),
        "stage3b_output_recovery_units.jsonl": b"".join(
            _canonical_bytes(row) for row in stage3b_units
        ),
        "output_feasibility.json": _canonical_bytes(feasibility),
        "execution_proposal.json": _canonical_bytes(proposal),
        "budget_proposal.json": _canonical_bytes(budget),
    }
    manifest = {
        "version": VERSION,
        "artifact_sha256": {
            name: hashlib.sha256(content).hexdigest() for name, content in artifacts.items()
        },
        "request_set_sha256": request_set,
        "execution_unit_set_sha256": execution_set,
        "provider_calls": 0,
    }
    artifacts["artifact_manifest.json"] = _canonical_bytes(manifest)
    return artifacts


def plan() -> dict[str, Any]:
    settings = Settings()
    root = settings.project_root / OUTPUT_REL
    run1 = _build(settings)
    run2 = _build(settings)
    run3 = _build(settings)
    hashes = [
        {name: hashlib.sha256(content).hexdigest() for name, content in run.items()}
        for run in (run1, run2, run3)
    ]
    if not (hashes[0] == hashes[1] == hashes[2]):
        raise PostCombinedPlanningError("three-run planning stability failed")
    for name, content in run1.items():
        _write_once(root / name, content)
    stability = {
        "version": VERSION,
        "stable": True,
        "runs": 3,
        "artifact_sha256_each_run": hashes,
        "provider_calls": 0,
        "ledger_unchanged": _json(
            settings.project_root / EXECUTION_REL / "next_stage_cumulative_ledger.json"
        )["cumulative"]
        == BASELINE,
        "run_lock_present": bool(
            list(settings.project_root.glob("data/real_data/literature/**/run.lock"))
        ),
    }
    stability_sha = _write_once(root / "stability_proof.json", _canonical_bytes(stability))
    return {
        "version": VERSION,
        "status": "awaiting_explicit_execution_approval",
        "provider_calls": 0,
        "artifact_sha256": {
            name: _sha(root / name) for name in sorted(run1)
        },
        "stability_proof_sha256": stability_sha,
        "proposal": _json(root / "execution_proposal.json"),
        "budget": _json(root / "budget_proposal.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(plan(), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
