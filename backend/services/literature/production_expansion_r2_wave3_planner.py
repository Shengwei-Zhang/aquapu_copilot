"""Plan Production Expansion R2 Stage 2 wave 3 without provider calls."""

from __future__ import annotations

import json
import math
from typing import Any

from backend.core.config import Settings
from backend.services.literature.production_expansion_r2_planner import (
    ORIGINAL_HARD,
    STRUCTURED_REPAIR_DOCS,
    _canonical_sha,
    _capture_once,
)
from backend.services.literature.production_expansion_r2_wave2_planner import (
    _atomic,
    _atomic_jsonl,
    _sha,
)

UPSTREAM_REPORT_SHA = "3fb71ddc7c1e9f65b47ce82bf18115b2625bd3d4d585eae98f056d563a17e793"
WAVE4_UPSTREAM_REPORT_SHA = (
    "8c879ebb4b259d0b1de72955da05ed1b782c2b18643a43b770e207bee6b70479"
)
WAVE5_UPSTREAM_REPORT_SHA = (
    "f0af363c701973e27336437519b09503d3cd707f56419154bf9ab14198e2d4ca"
)
WAVE6_UPSTREAM_REPORT_SHA = (
    "a26d35b96b7319a0c86896aa5d93289f4fd9b8c7eaf1f1a5e0ae7da82002545a"
)
WAVE7_UPSTREAM_REPORT_SHA = (
    "0206cf7289a2a3ce0d689692b04b14d7eb555f0536b932cf3f28ea39b06fb143"
)
BASELINE = {"billable_calls": 97, "input_tokens": 796_345, "output_tokens": 594_621}
WAVE4_BASELINE = {
    "billable_calls": 103,
    "input_tokens": 850_462,
    "output_tokens": 601_043,
}
WAVE5_BASELINE = {
    "billable_calls": 109,
    "input_tokens": 920_771,
    "output_tokens": 615_882,
}
WAVE6_BASELINE = {
    "billable_calls": 115,
    "input_tokens": 946_590,
    "output_tokens": 625_112,
}
WAVE7_BASELINE = {
    "billable_calls": 121,
    "input_tokens": 962_775,
    "output_tokens": 630_934,
}


def build(*, wave: int = 3, revision: str | None = None) -> dict[str, Any]:
    settings = Settings()
    if wave == 3:
        upstream_sha = UPSTREAM_REPORT_SHA
        baseline = BASELINE
    elif wave == 4:
        upstream_sha = WAVE4_UPSTREAM_REPORT_SHA
        baseline = WAVE4_BASELINE
    elif wave == 5:
        upstream_sha = WAVE5_UPSTREAM_REPORT_SHA
        baseline = WAVE5_BASELINE
    elif wave == 6:
        upstream_sha = WAVE6_UPSTREAM_REPORT_SHA
        baseline = WAVE6_BASELINE
    elif wave == 7:
        upstream_sha = WAVE7_UPSTREAM_REPORT_SHA
        baseline = WAVE7_BASELINE
    else:
        raise ValueError(f"Unsupported R2 planning wave: {wave}")
    revision_suffix = f"_{revision}" if revision else ""
    prefix = f"production_expansion_r2_wave{wave}{revision_suffix}"
    root = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness/production_expansion_r2"
    )
    if wave == 6:
        upstream = (
            root
            / "wave5-revision4-plan/execution"
            / "production_expansion_r2_wave5_revision4_execution_report.json"
        )
    else:
        upstream = (
            root
            / f"wave{wave - 1}-plan/execution"
            / f"production_expansion_r2_wave{wave - 1}_execution_report.json"
        )
    if _sha(upstream) != upstream_sha:
        raise RuntimeError(f"wave {wave - 1} execution report changed")
    output = root / f"wave{wave}{'-' + revision if revision else ''}-plan"
    if output.exists():
        raise RuntimeError("wave 3 plan is write-once")

    runs = [_capture_once(settings) for _ in range(3)]
    run_sha = [_canonical_sha(run) for run in runs]
    if len(set(run_sha)) != 1:
        raise RuntimeError("wave 3 request graph is unstable")
    units = runs[0]
    if len(units) != 6:
        raise RuntimeError("wave 3 must have one next request per document")
    for row in units:
        row["execution_id"] = str(row["execution_id"]).replace(
            "EXP-R2-", f"EXP-R2-W{wave}-", 1
        )
    if len({row["canonical_request_sha256"] for row in units}) != 6:
        raise RuntimeError("wave 3 request SHA collision")
    if len({row["cache_key"] for row in units}) != 6:
        raise RuntimeError("wave 3 cache collision")
    request_set_sha = _canonical_sha(
        [
            {
                "execution_id": row["execution_id"],
                "request_sha": row["canonical_request_sha256"],
                "cache_key": row["cache_key"],
            }
            for row in units
        ]
    )
    unit_set_sha = _canonical_sha(sorted(str(row["execution_id"]) for row in units))

    per_document: dict[str, dict[str, int]] = {}
    additional_input = 0
    additional_output = 0
    for row in units:
        document_id = str(row["document_id"])
        formal_input = int(row["serialized_input_tokens"])
        formal_output = int(row["configured_max_output_tokens"])
        has_repair = document_id in STRUCTURED_REPAIR_DOCS
        input_limit = math.ceil(formal_input * 1.35 * 2)
        output_limit = formal_output * 2
        if has_repair:
            input_limit += math.ceil(45_000 * 1.35)
            output_limit += 8_192
        per_document[document_id] = {
            "formal_calls": 1,
            "structured_repair_reserve": int(has_repair),
            "transport_retry_reserve": 1,
            "max_attempts": 2 + int(has_repair),
            "additional_input_limit": input_limit,
            "additional_output_limit": output_limit,
        }
        additional_input += input_limit
        additional_output += output_limit
    additional_calls = sum(row["max_attempts"] for row in per_document.values())
    proposed = {
        "billable_calls": baseline["billable_calls"] + additional_calls,
        "input_tokens": baseline["input_tokens"] + additional_input,
        "output_tokens": baseline["output_tokens"] + additional_output,
    }
    exceeds_original_hard_limit = any(
        proposed[key] > ORIGINAL_HARD[key] for key in proposed
    )

    units_path = output / f"{prefix}_execution_units.jsonl"
    _atomic_jsonl(units_path, units)
    manifest = {
        "version": f"production-expansion-r2-wave{wave}-request-manifest-v1",
        "status": "awaiting_explicit_request_set_approval",
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": unit_set_sha,
        "execution_units_sha256": _sha(units_path),
        "formal_requests": 6,
        "serialized_input_tokens": sum(int(row["serialized_input_tokens"]) for row in units),
        "configured_max_output_tokens": sum(
            int(row["configured_max_output_tokens"]) for row in units
        ),
        "routes": {
            f"{tier}/{thinking}": sum(
                1
                for row in units
                if row["model_tier"] == tier and row["thinking_mode"] == thinking
            )
            for tier, thinking in sorted(
                {(str(row["model_tier"]), str(row["thinking_mode"])) for row in units}
            )
        },
        "provider_calls": 0,
        "supersedes_request_set_sha256": (
            "2ae59d1cc7b2e45590d3352498d78468c6408ae733a8b90b78d92a5f93a2a51c"
            if wave == 5
            and revision in {"revision1", "revision2", "revision3", "revision4"}
            else None
        ),
    }
    budget = {
        "version": f"production-expansion-r2-wave{wave}-budget-proposal-v1",
        "status": "awaiting_explicit_budget_approval",
        "request_set_sha256": request_set_sha,
        "baseline": baseline,
        "formal_calls": 6,
        "structured_repair_reserve": len(STRUCTURED_REPAIR_DOCS),
        "transport_retry_reserve": 6,
        "maximum_additional_attempts": additional_calls,
        "maximum_additional_input_tokens": additional_input,
        "maximum_additional_output_tokens": additional_output,
        "proposed_cumulative_hard_limit": proposed,
        "original_aggregate_hard_limit": ORIGINAL_HARD,
        "exceeds_original_aggregate_hard_limit": exceeds_original_hard_limit,
        "per_document": per_document,
        "unused_reserve_transfer_forbidden": True,
    }
    snapshot = {
        "version": f"production-expansion-r2-wave{wave}-input-snapshot-v1",
        "upstream_execution_report_sha256": upstream_sha,
        "baseline": baseline,
        "provider_calls": 0,
        "superseded_plan_status": (
            "inactive_serialized_input_exceeded_45000"
            if wave == 5
            and revision in {"revision1", "revision2", "revision3", "revision4"}
            else None
        ),
    }
    stability = {
        "version": f"production-expansion-r2-wave{wave}-stability-proof-v1",
        "runs": 3,
        "run_sha256": run_sha,
        "stable": True,
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": unit_set_sha,
        "provider_calls": 0,
    }
    paths = {
        "input_snapshot": output / f"{prefix}_input_snapshot.json",
        "request_manifest": output / f"{prefix}_request_manifest.json",
        "budget": output / f"{prefix}_budget_proposal.json",
        "stability": output / f"{prefix}_stability_proof.json",
    }
    for name, payload in (
        ("input_snapshot", snapshot),
        ("request_manifest", manifest),
        ("budget", budget),
        ("stability", stability),
    ):
        _atomic(paths[name], payload)
    return {
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": unit_set_sha,
        "execution_units_sha256": _sha(units_path),
        "input_snapshot_sha256": _sha(paths["input_snapshot"]),
        "request_manifest_sha256": _sha(paths["request_manifest"]),
        "budget_proposal_sha256": _sha(paths["budget"]),
        "stability_proof_sha256": _sha(paths["stability"]),
        "formal_requests": 6,
        "proposed_cumulative_hard_limit": proposed,
        "provider_calls": 0,
    }


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
