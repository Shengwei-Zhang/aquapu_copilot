"""Zero-call Stage 3A extraction plan for the six completed Expansion R2 documents."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.services.literature.canary_stage3a_planner import (
    _completeness_plan,
    _pack_batches,
    _pack_dispositions,
    _table_inventory,
)
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set
from backend.services.literature.stage3a_pipeline import _load_stage2_artifacts

VERSION = "production-expansion-r2-stage3a-plan-r1"
STAGE2_COMPLETION_REPORT_SHA256 = (
    "b8a4769988c91232b28992ca07fa2d8be57ea0a49c16d1203c14d82c5ee18704"
)
BASELINE = {
    "billable_calls": 264,
    "input_tokens": 1_684_475,
    "output_tokens": 927_790,
}
DOCUMENTS = (
    "LIT-1E9389943453",
    "LIT-826764186176",
    "LIT-AAEEF490E221",
    "LIT-6CE9F328EE0B",
    "PAT-10744598F872",
    "PAT-15246AEA7768",
)


class ExpansionStage3APlanningError(RuntimeError):
    """A frozen Stage 2 input or deterministic planning gate changed."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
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


def _write_once(path: Path, value: Any) -> str:
    content = _bytes(value)
    if path.exists() and path.read_bytes() != content:
        raise ExpansionStage3APlanningError(f"write-once plan changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    content = b"".join(_bytes(row) for row in rows)
    if path.exists() and path.read_bytes() != content:
        raise ExpansionStage3APlanningError(f"write-once plan changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _artifact_set_sha(root: Path) -> str:
    rows = [
        (path.name, _sha(path))
        for path in sorted(root.iterdir())
        if path.is_file() and path.name != "run.lock"
    ]
    return canonical_request_payload_hash(rows)


def _root(settings: Settings) -> Path:
    return (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness"
        / VERSION
    )


def _completion_report(settings: Settings) -> Path:
    return (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness/production_expansion_r2/"
        "stage2-continuation-r1/stage2_continuation_report_revision3.json"
    )


def _build(settings: Settings) -> dict[str, Any]:
    completion = _completion_report(settings)
    if _sha(completion) != STAGE2_COMPLETION_REPORT_SHA256:
        raise ExpansionStage3APlanningError("Stage 2 completion report changed")
    completion_payload = json.loads(completion.read_text(encoding="utf-8"))
    if completion_payload.get("cumulative_usage") != BASELINE:
        raise ExpansionStage3APlanningError("Stage 2 cumulative ledger changed")
    if completion_payload.get("all_stage2_valid") is not True:
        raise ExpansionStage3APlanningError("Stage 2 is no longer complete")
    if completion_payload.get("next_stage") != "stopped_before_stage3a":
        raise ExpansionStage3APlanningError("Stage 2 boundary changed")

    frozen: dict[str, Any] = {}
    loaded: dict[str, Any] = {}
    disposition_rows: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []
    extraction_units: list[dict[str, Any]] = []
    completeness_templates: list[dict[str, Any]] = []
    python_completeness: list[dict[str, Any]] = []
    for document_id in DOCUMENTS:
        stage2 = settings.literature_v2_stage2_root / "real" / document_id
        validation = validate_stage2_artifact_set(stage2)
        if not validation.get("valid"):
            raise ExpansionStage3APlanningError(f"Stage 2 invalid: {document_id}")
        if (stage2 / "run.lock").exists():
            raise ExpansionStage3APlanningError(f"Stage 2 run.lock present: {document_id}")
        artifacts = _load_stage2_artifacts(stage2)
        loaded[document_id] = artifacts
        inventory = _table_inventory(artifacts, document_id)
        dispositions = _pack_dispositions(
            document_id=document_id,
            artifacts=artifacts,
            table_inventory=inventory,
            handoff=[],
        )
        units = _pack_batches(
            settings=settings,
            document_id=document_id,
            artifacts=artifacts,
            dispositions=dispositions,
        )
        completeness = _completeness_plan(
            settings=settings,
            document_id=document_id,
            artifacts=artifacts,
            dispositions=dispositions,
            table_inventory=inventory,
        )
        disposition_rows.extend(dispositions)
        table_rows.extend(inventory)
        extraction_units.extend(units)
        completeness_templates.extend(completeness["conditional_provider_units"])
        python_completeness.extend(
            {"document_id": document_id, **row}
            for row in completeness["python_units"]
        )
        frozen[document_id] = {
            "source_sha256": artifacts["document_profile"]["source_hash"],
            "stage2_artifact_set_sha256": _artifact_set_sha(stage2),
            "stage2_report_sha256": _sha(stage2 / "stage2_report.json"),
            "stage2_checkpoint_sha256": _sha(stage2 / "stage2_checkpoint.json"),
            "stage2_usage_sha256": _sha(stage2 / "usage_report.json"),
            "context_pack_count": len(artifacts["candidate_context_packs"]),
            "table_count": len(artifacts["table_semantics"]),
            "extraction_unit_count": len(units),
            "python_completeness_count": len(completeness["python_units"]),
            "conditional_completeness_count": len(
                completeness["conditional_provider_units"]
            ),
        }

    extraction_units.sort(key=lambda row: (row["document_id"], row["execution_id"]))
    disposition_rows.sort(key=lambda row: (row["document_id"], row["pack_index"]))
    table_rows.sort(key=lambda row: (row["document_id"], row["table_id"]))
    completeness_templates.sort(
        key=lambda row: (row["document_id"], row["execution_id"])
    )
    python_completeness.sort(
        key=lambda row: (row["document_id"], row["context_pack_id"])
    )
    if len({row["execution_id"] for row in extraction_units}) != len(extraction_units):
        raise ExpansionStage3APlanningError("duplicate extraction execution ID")
    if len({row["request_sha256"] for row in extraction_units}) != len(extraction_units):
        raise ExpansionStage3APlanningError("duplicate extraction request identity")
    if any(
        not row["input_feasible"]
        or not row["output_feasible"]
        or row["model_tier"] != "pro"
        or row["thinking"] != "disabled"
        or row["reasoning_effort"] is not None
        for row in extraction_units
    ):
        raise ExpansionStage3APlanningError("extraction route/feasibility gate failed")
    if any(row["provider_ready"] for row in completeness_templates):
        raise ExpansionStage3APlanningError(
            "completeness template became executable before candidate freeze"
        )

    serialized = sum(int(row["serialized_input_tokens"]) for row in extraction_units)
    configured_output = sum(
        int(row["configured_max_output_tokens"]) for row in extraction_units
    )
    active_documents = len({row["document_id"] for row in extraction_units})
    formal_calls = len(extraction_units)
    structured_reserve = active_documents
    transport_reserve = active_documents * 2
    maximum_attempts = formal_calls + structured_reserve + transport_reserve
    incremental = {
        "billable_calls": maximum_attempts,
        "input_tokens": math.ceil(serialized * 1.5),
        "output_tokens": configured_output
        + (structured_reserve + transport_reserve) * 6_000,
    }
    cumulative = {key: BASELINE[key] + incremental[key] for key in BASELINE}
    return {
        "frozen": frozen,
        "loaded": loaded,
        "dispositions": disposition_rows,
        "tables": table_rows,
        "units": extraction_units,
        "completeness_templates": completeness_templates,
        "python_completeness": python_completeness,
        "budget": {
            "version": f"{VERSION}-budget-v1",
            "status": "approved_for_extraction_by_execute_next_step",
            "baseline": BASELINE,
            "formal_extraction_calls": formal_calls,
            "structured_repair_reserve": structured_reserve,
            "transport_retry_reserve": transport_reserve,
            "maximum_attempts": maximum_attempts,
            "serialized_input_tokens": serialized,
            "configured_output_tokens": configured_output,
            "incremental_hard_limit": incremental,
            "cumulative_hard_limit": cumulative,
            "completeness_provider_calls_authorized": 0,
            "unused_reserve_not_transferable": True,
        },
    }


def plan() -> dict[str, Any]:
    settings = Settings()
    root = _root(settings)
    root.mkdir(parents=True, exist_ok=True)
    builds = [_build(settings) for _ in range(3)]
    projections = [
        {
            "frozen": row["frozen"],
            "dispositions": row["dispositions"],
            "tables": row["tables"],
            "units": row["units"],
            "completeness_templates": row["completeness_templates"],
            "python_completeness": row["python_completeness"],
            "budget": row["budget"],
        }
        for row in builds
    ]
    run_hashes = [canonical_request_payload_hash(row) for row in projections]
    if len(set(run_hashes)) != 1:
        raise ExpansionStage3APlanningError("Stage 3A plan is not byte-stable")
    payload = builds[0]
    input_snapshot = {
        "version": f"{VERSION}-input-snapshot-v1",
        "stage2_completion_report_sha256": STAGE2_COMPLETION_REPORT_SHA256,
        "ledger": BASELINE,
        "documents": payload["frozen"],
        "provider_calls_added": 0,
    }
    input_sha = _write_once(root / "input_snapshot.json", input_snapshot)
    disposition_sha = _write_jsonl(
        root / "pack_dispositions.jsonl", payload["dispositions"]
    )
    tables_sha = _write_jsonl(root / "table_inventory.jsonl", payload["tables"])
    units_sha = _write_jsonl(root / "execution_units.jsonl", payload["units"])
    completeness_sha = _write_jsonl(
        root / "conditional_completeness_templates.jsonl",
        payload["completeness_templates"],
    )
    python_sha = _write_jsonl(
        root / "python_completeness_units.jsonl", payload["python_completeness"]
    )
    request_set_sha = canonical_request_payload_hash(
        [row["request_sha256"] for row in payload["units"]]
    )
    execution_unit_set_sha = canonical_request_payload_hash(
        [row["execution_id"] for row in payload["units"]]
    )
    plan_payload = {
        "version": f"{VERSION}-execution-plan-v1",
        "status": "extraction_ready_completeness_conditional",
        "input_snapshot_sha256": input_sha,
        "pack_dispositions_sha256": disposition_sha,
        "table_inventory_sha256": tables_sha,
        "execution_units_sha256": units_sha,
        "conditional_completeness_templates_sha256": completeness_sha,
        "python_completeness_units_sha256": python_sha,
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": execution_unit_set_sha,
        "extraction_unit_count": len(payload["units"]),
        "python_completeness_unit_count": len(payload["python_completeness"]),
        "conditional_completeness_template_count": len(
            payload["completeness_templates"]
        ),
        "route_distribution": dict(
            Counter(
                f"{row['model_tier']}/{row['thinking']}"
                for row in payload["units"]
            )
        ),
        "pro_high": 0,
        "provider_calls_added_during_planning": 0,
    }
    plan_sha = _write_once(root / "execution_plan.json", plan_payload)
    feasibility = {
        "version": f"{VERSION}-feasibility-v1",
        "unit_count": len(payload["units"]),
        "total_serialized_input_tokens": sum(
            int(row["serialized_input_tokens"]) for row in payload["units"]
        ),
        "maximum_serialized_input_tokens": max(
            (int(row["serialized_input_tokens"]) for row in payload["units"]),
            default=0,
        ),
        "maximum_worst_case_json_tokens": max(
            (int(row["worst_case_json_tokens"]) for row in payload["units"]),
            default=0,
        ),
        "all_input_below_45000": all(
            int(row["serialized_input_tokens"]) < 45_000 for row in payload["units"]
        ),
        "all_output_below_6000": all(
            int(row["worst_case_json_tokens"]) < 6_000 for row in payload["units"]
        ),
        "same_wave_dependency": False,
    }
    feasibility_sha = _write_once(root / "output_feasibility.json", feasibility)
    budget_sha = _write_once(
        root / "budget_proposal.json",
        {
            **payload["budget"],
            "execution_plan_sha256": plan_sha,
            "request_set_sha256": request_set_sha,
        },
    )
    stability_sha = _write_once(
        root / "stability_proof.json",
        {
            "version": f"{VERSION}-stability-v1",
            "run_projection_sha256": run_hashes,
            "stable": True,
            "provider_calls_added": 0,
        },
    )
    report = {
        "version": f"{VERSION}-report-v1",
        "status": "extraction_ready",
        "provider_calls_added": 0,
        "documents": payload["frozen"],
        "extraction_unit_count": len(payload["units"]),
        "route_distribution": plan_payload["route_distribution"],
        "python_completeness_unit_count": len(payload["python_completeness"]),
        "conditional_completeness_template_count": len(
            payload["completeness_templates"]
        ),
        "serialized_input_tokens": payload["budget"]["serialized_input_tokens"],
        "cumulative_hard_limit": payload["budget"]["cumulative_hard_limit"],
        "input_snapshot_sha256": input_sha,
        "execution_plan_sha256": plan_sha,
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": execution_unit_set_sha,
        "output_feasibility_sha256": feasibility_sha,
        "budget_proposal_sha256": budget_sha,
        "stability_proof_sha256": stability_sha,
    }
    report_sha = _write_once(root / "plan_report.json", report)
    return {**report, "plan_report_sha256": report_sha}


def main() -> int:
    print(json.dumps(plan(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
