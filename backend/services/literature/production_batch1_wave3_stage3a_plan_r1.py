"""Zero-call Stage 3A extraction plan for Production Batch 1 Wave 3."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.services.literature.canary_stage3a_planner import _pack_batches
from backend.services.literature.production_batch1_wave2_stage3a_plan_r1 import (
    _dispositions,
    _sha,
    _write_jsonl,
    _write_once,
)
from backend.services.literature.production_batch1_wave3_stage2_execution_r1 import (
    DOCUMENT_ID,
    Wave3Stage2Error,
)
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set
from backend.services.literature.stage3a_pipeline import _load_stage2_artifacts

VERSION = "production-batch1-wave3-stage3a-plan-r1"
BASELINE = {
    "billable_calls": 397,
    "input_tokens": 3_689_529,
    "output_tokens": 775_823,
}
STAGE2_CLOSURE_SHA256 = (
    "638d8b19bf7c86b0fc3bdc5536ffccb4f270a78a4e0701074f9f37105ec8235c"
)


def _output(settings: Settings) -> Path:
    return (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness"
        / VERSION
    )


def _build(settings: Settings) -> dict[str, Any]:
    closure = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness/"
        "production-batch1-wave3-stage2-deterministic-closure-r3/closure_report.json"
    )
    if _sha(closure) != STAGE2_CLOSURE_SHA256:
        raise Wave3Stage2Error("Stage2 closure report changed")
    stage2 = settings.literature_v2_stage2_root / "real" / DOCUMENT_ID
    validation = validate_stage2_artifact_set(stage2)
    if not validation.get("valid"):
        raise Wave3Stage2Error("Wave 3 Stage2 is invalid")
    artifacts = _load_stage2_artifacts(stage2)
    dispositions = _dispositions(artifacts)
    units = _pack_batches(
        settings=settings,
        document_id=DOCUMENT_ID,
        artifacts=artifacts,
        dispositions=dispositions,
    )
    if len({row["execution_id"] for row in units}) != len(units):
        raise Wave3Stage2Error("duplicate Stage3A execution ID")
    if len({row["request_sha256"] for row in units}) != len(units):
        raise Wave3Stage2Error("duplicate Stage3A request identity")
    if any(
        not row["input_feasible"]
        or not row["output_feasible"]
        or row["model_tier"] == "pro" and row["reasoning_effort"] in {"high", "max"}
        for row in units
    ):
        raise Wave3Stage2Error("Stage3A feasibility gate failed")
    serialized = sum(int(row["serialized_input_tokens"]) for row in units)
    output = sum(int(row["configured_max_output_tokens"]) for row in units)
    formal_calls = len(units)
    structured_reserve = min(12, max(1, math.ceil(formal_calls * 0.15)))
    transport_reserve = min(12, max(3, math.ceil(formal_calls * 0.10)))
    maximum_attempts = formal_calls + structured_reserve + transport_reserve
    incremental = {
        "billable_calls": maximum_attempts,
        "input_tokens": math.ceil(serialized * 1.5),
        "output_tokens": output + (structured_reserve + transport_reserve) * 6_000,
    }
    return {
        "frozen": {
            "source_sha256": artifacts["document_profile"]["source_hash"],
            "stage2_report_sha256": _sha(stage2 / "stage2_report.json"),
            "stage2_checkpoint_sha256": _sha(stage2 / "stage2_checkpoint.json"),
            "context_pack_count": len(artifacts["candidate_context_packs"]),
            "provider_target_pack_count": sum(
                bool(row["task_families"]) for row in dispositions
            ),
            "context_only_or_unresolved_pack_count": sum(
                not row["task_families"] for row in dispositions
            ),
        },
        "dispositions": dispositions,
        "units": sorted(units, key=lambda row: row["execution_id"]),
        "budget": {
            "version": f"{VERSION}-budget-v1",
            "status": "authorized_by_user_unbounded_ds_budget_2026-08-09",
            "baseline": BASELINE,
            "formal_calls": formal_calls,
            "structured_repair_reserve": structured_reserve,
            "transport_retry_reserve": transport_reserve,
            "maximum_attempts": maximum_attempts,
            "serialized_input_tokens": serialized,
            "incremental_planning_ceiling": incremental,
            "cumulative_planning_ceiling": {
                key: BASELINE[key] + incremental[key] for key in BASELINE
            },
            "budget_is_safety_ceiling_not_spend_target": True,
        },
    }


def plan() -> dict[str, Any]:
    settings = Settings()
    root = _output(settings)
    root.mkdir(parents=True, exist_ok=True)
    builds = [_build(settings) for _ in range(3)]
    projections = [
        {
            "frozen": row["frozen"],
            "units": row["units"],
            "dispositions": row["dispositions"],
            "budget": row["budget"],
        }
        for row in builds
    ]
    hashes = [canonical_request_payload_hash(row) for row in projections]
    if len(set(hashes)) != 1:
        raise Wave3Stage2Error("Stage3A planning is not byte-stable")
    payload = builds[0]
    input_snapshot = {
        "version": f"{VERSION}-input-snapshot-v1",
        "stage2_closure_sha256": STAGE2_CLOSURE_SHA256,
        "ledger": BASELINE,
        "document_id": DOCUMENT_ID,
        "document": payload["frozen"],
        "provider_calls_added": 0,
    }
    input_sha = _write_once(root / "input_snapshot.json", input_snapshot)
    dispositions = [
        {"document_id": DOCUMENT_ID, **row} for row in payload["dispositions"]
    ]
    disposition_sha = _write_jsonl(root / "pack_dispositions.jsonl", dispositions)
    units_sha = _write_jsonl(root / "execution_units.jsonl", payload["units"])
    request_set_sha = canonical_request_payload_hash(
        [row["request_sha256"] for row in payload["units"]]
    )
    plan_payload = {
        "version": f"{VERSION}-execution-plan-v1",
        "input_snapshot_sha256": input_sha,
        "pack_dispositions_sha256": disposition_sha,
        "execution_units_sha256": units_sha,
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": canonical_request_payload_hash(
            [row["execution_id"] for row in payload["units"]]
        ),
        "unit_count": len(payload["units"]),
        "route_distribution": dict(
            Counter(
                f"{row['model_tier']}/{row['thinking']}"
                for row in payload["units"]
            )
        ),
        "provider_calls_added_during_planning": 0,
    }
    plan_sha = _write_once(root / "execution_plan.json", plan_payload)
    budget = {
        **payload["budget"],
        "execution_plan_sha256": plan_sha,
        "request_set_sha256": request_set_sha,
    }
    budget_sha = _write_once(root / "budget_proposal.json", budget)
    stability_sha = _write_once(
        root / "stability_proof.json",
        {
            "version": f"{VERSION}-stability-v1",
            "run_projection_sha256": hashes,
            "stable": True,
            "provider_calls_added": 0,
        },
    )
    return {
        "status": "planned",
        "provider_calls_added": 0,
        "unit_count": len(payload["units"]),
        "route_distribution": plan_payload["route_distribution"],
        "serialized_input_tokens": budget["serialized_input_tokens"],
        "cumulative_planning_ceiling": budget["cumulative_planning_ceiling"],
        "input_snapshot_sha256": input_sha,
        "execution_plan_sha256": plan_sha,
        "request_set_sha256": request_set_sha,
        "budget_proposal_sha256": budget_sha,
        "stability_proof_sha256": stability_sha,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    print(json.dumps(plan(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
