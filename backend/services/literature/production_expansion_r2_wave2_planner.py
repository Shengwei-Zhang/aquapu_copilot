"""Plan the next six Stage 2 requests after R2 wave 1 without provider calls."""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.services.literature.production_expansion_r2_planner import (
    ORIGINAL_HARD,
    STRUCTURED_REPAIR_DOCS,
    _canonical_sha,
    _capture_once,
)

WAVE1_REPORT_SHA = "6a7c08c231411993896e2f3ace4631908e4146050ad2b2d3906e550fcccb46cd"
CLOSURE_REPORT_SHA = "8f5697cabdd43ebb085a8be24c2f58c402efc85ef6faf690da0e2080b3e0beca"
BASELINE = {"billable_calls": 91, "input_tokens": 731_126, "output_tokens": 582_833}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def build() -> dict[str, Any]:
    settings = Settings()
    root = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness/production_expansion_r2"
    )
    wave1_report = root / "execution-wave1/production_expansion_r2_execution_report.json"
    closure_report = (
        root
        / "execution-wave1/zero-call-profile-closure"
        / "production_expansion_r2_zero_call_profile_closure_report.json"
    )
    if _sha(wave1_report) != WAVE1_REPORT_SHA:
        raise RuntimeError("wave 1 execution report changed")
    if _sha(closure_report) != CLOSURE_REPORT_SHA:
        raise RuntimeError("zero-call closure report changed")
    output = root / "wave2-plan"
    if output.exists():
        raise RuntimeError("wave 2 plan is write-once")

    runs = [_capture_once(settings) for _ in range(3)]
    run_sha = [_canonical_sha(run) for run in runs]
    if len(set(run_sha)) != 1:
        raise RuntimeError("wave 2 request graph is unstable")
    units = runs[0]
    if len(units) != 6:
        raise RuntimeError("wave 2 must contain exactly one next request per document")
    if len({row["canonical_request_sha256"] for row in units}) != 6:
        raise RuntimeError("wave 2 request SHA collision")
    if len({row["cache_key"] for row in units}) != 6:
        raise RuntimeError("wave 2 cache identity collision")

    for row in units:
        row["execution_id"] = str(row["execution_id"]).replace("EXP-R2-", "EXP-R2-W2-", 1)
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
    added_input = 0
    added_output = 0
    for row in units:
        document_id = str(row["document_id"])
        input_tokens = int(row["serialized_input_tokens"])
        output_tokens = int(row["configured_max_output_tokens"])
        has_repair = document_id in STRUCTURED_REPAIR_DOCS
        input_limit = math.ceil(input_tokens * 1.35 * 2)
        output_limit = output_tokens * 2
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
        added_input += input_limit
        added_output += output_limit
    added_calls = sum(row["max_attempts"] for row in per_document.values())
    proposed = {
        "billable_calls": BASELINE["billable_calls"] + added_calls,
        "input_tokens": BASELINE["input_tokens"] + added_input,
        "output_tokens": BASELINE["output_tokens"] + added_output,
    }
    if any(proposed[key] > ORIGINAL_HARD[key] for key in proposed):
        raise RuntimeError("wave 2 proposal exceeds original expansion hard limit")

    units_path = output / "production_expansion_r2_wave2_execution_units.jsonl"
    _atomic_jsonl(units_path, units)
    manifest = {
        "version": "production-expansion-r2-wave2-request-manifest-v1",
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
    }
    budget = {
        "version": "production-expansion-r2-wave2-budget-proposal-v1",
        "status": "awaiting_explicit_budget_approval",
        "request_set_sha256": request_set_sha,
        "baseline": BASELINE,
        "formal_calls": 6,
        "structured_repair_reserve": len(STRUCTURED_REPAIR_DOCS),
        "transport_retry_reserve": 6,
        "maximum_additional_attempts": added_calls,
        "maximum_additional_input_tokens": added_input,
        "maximum_additional_output_tokens": added_output,
        "proposed_cumulative_hard_limit": proposed,
        "original_aggregate_hard_limit": ORIGINAL_HARD,
        "per_document": per_document,
        "unused_reserve_transfer_forbidden": True,
    }
    snapshot = {
        "version": "production-expansion-r2-wave2-input-snapshot-v1",
        "wave1_execution_report_sha256": WAVE1_REPORT_SHA,
        "zero_call_closure_report_sha256": CLOSURE_REPORT_SHA,
        "baseline": BASELINE,
        "cache_sha256": {
            row["document_id"]: _sha(
                settings.literature_job_root
                / str(row["job_id"])
                / "cache"
                / f"{row['cache_key']}.json"
            )
            if (
                settings.literature_job_root
                / str(row["job_id"])
                / "cache"
                / f"{row['cache_key']}.json"
            ).is_file()
            else None
            for row in units
        },
        "provider_calls": 0,
    }
    # The next requests are cache misses by definition; the null entries above
    # explicitly prove that no future result was pre-seeded.
    stability = {
        "version": "production-expansion-r2-wave2-stability-proof-v1",
        "runs": 3,
        "run_sha256": run_sha,
        "stable": True,
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": unit_set_sha,
        "provider_calls": 0,
    }
    paths = {
        "input_snapshot": output / "production_expansion_r2_wave2_input_snapshot.json",
        "request_manifest": output / "production_expansion_r2_wave2_request_manifest.json",
        "budget": output / "production_expansion_r2_wave2_budget_proposal.json",
        "stability": output / "production_expansion_r2_wave2_stability_proof.json",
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
