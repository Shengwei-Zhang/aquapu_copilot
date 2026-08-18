"""Zero-provider immediate remediation planner for Production Expansion R2."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.core.config import Settings
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.base import NonBillableProviderPreflightError, ProviderCallMetrics
from backend.llm.routing.executor import (
    RoutedExecutor,
    canonical_request_payload_hash,
    estimate_serialized_request_tokens,
)
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature.production_jobs import _ProductionProfileRouter
from backend.services.literature.stage2_pipeline import Stage2PipelineService
from backend.services.literature.stage3a_pipeline import Stage3APipelineService
from backend.services.literature.stage3b_pipeline import Stage3BPipelineService

PLAN_VERSION = "production-expansion-r2-immediate-remediation-plan-v1"
TARGETS = (
    ("stage2", "LIT-1E9389943453", "JOB-259E56257FE04D7D957D"),
    ("stage2", "LIT-826764186176", "JOB-B32B17121E5A41629BC2"),
    ("stage2", "LIT-AAEEF490E221", "JOB-F76EC1274E5D4685B714"),
    ("stage2", "LIT-6CE9F328EE0B", "JOB-5BF9490478C44AA4BB31"),
    ("stage2", "PAT-10744598F872", "JOB-810340966F5146E19065"),
    ("stage2", "PAT-15246AEA7768", "JOB-C958E367FB564861B983"),
)
ROUTING_PROFILES = {
    "LIT-1E9389943453": "journal-flash-plus-pro-disabled",
    "LIT-826764186176": "journal-flash-plus-pro-disabled",
    "LIT-AAEEF490E221": "journal-flash-plus-pro-disabled",
    "PAT-10744598F872": "patent-pro-disabled-with-medium-inheritance-only",
    "PAT-15246AEA7768": "patent-pro-disabled-with-medium-inheritance-only",
    "LIT-6CE9F328EE0B": (
        "thesis-local-projection-pro-disabled-with-medium-cross-chapter"
    ),
}
STRUCTURED_REPAIR_DOCS = {
    "LIT-1E9389943453",
    "LIT-6CE9F328EE0B",
    "PAT-10744598F872",
}
BASELINE = {"billable_calls": 84, "input_tokens": 634_034, "output_tokens": 571_814}
ORIGINAL_HARD = {
    "billable_calls": 125,
    "input_tokens": 2_230_200,
    "output_tokens": 909_000,
}


class PlanningBoundaryReached(NonBillableProviderPreflightError):
    """The next cache-miss request was captured without contacting a provider."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _raw_replay_map(root: Path) -> dict[str, str]:
    replay: dict[str, str] = {}
    for path in sorted(root.rglob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            continue
        request_sha = payload.get("canonical_request_sha256")
        content = payload.get("raw_final_content")
        if isinstance(request_sha, str) and isinstance(content, str):
            replay[request_sha] = content
    return replay


class _PlanningProvider:
    last_call_metrics: ProviderCallMetrics | None = None

    def __init__(self, raw_replay: dict[str, str]) -> None:
        self.raw_replay = raw_replay
        self.bound: dict[str, Any] = {}
        self.captured: list[dict[str, Any]] = []
        self.provider_calls = 0

    def bind_execution(self, **kwargs: Any) -> None:
        self.bound = kwargs

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[BaseModel],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        del timeout_seconds, max_retries
        request_sha = canonical_request_payload_hash(payload)
        if request_sha in self.raw_replay:
            return self.raw_replay[request_sha]
        context = self.bound.get("context")
        decision = self.bound.get("decision")
        if context is None or decision is None:
            raise ValueError("Planner request was not bound by RoutedExecutor")
        self.captured.append(
            {
                "canonical_request_sha256": request_sha,
                "cache_key": self.bound.get("cache_key"),
                "task": context.task_type.value,
                "document_id_from_context": context.document_id,
                "context_metadata_sha256": _canonical_sha(context.metadata or {}),
                "target_ids": sorted(
                    set(
                        re.findall(
                            r"(?:TBL|BLK|CHK)-[A-Z0-9]+",
                            json.dumps(payload, ensure_ascii=False),
                        )
                    )
                ),
                "response_schema": response_model.__name__,
                "model": payload.get("model"),
                "model_tier": decision.model_tier.value,
                "thinking_mode": decision.thinking_mode.value,
                "reasoning_effort": decision.reasoning_effort,
                "configured_max_output_tokens": payload.get("max_tokens"),
                "serialized_input_tokens": estimate_serialized_request_tokens(payload),
                "routing_policy_version": decision.routing_policy_version,
                "provider": decision.provider,
            }
        )
        raise PlanningBoundaryReached("captured next request without provider execution")


def _capture_once(base: Settings) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="production-expansion-r2-plan-") as directory:
        temporary = Path(directory)
        for stage, document_id, job_id in TARGETS:
            job_root = base.literature_job_root / job_id
            cache = temporary / job_id / "cache"
            shutil.copytree(job_root / "cache", cache, dirs_exist_ok=True)
            provider = _PlanningProvider(
                _raw_replay_map(job_root / "raw_provider_responses")
            )
            settings = base.model_copy(
                update={
                    "aquapu_allow_real_api": True,
                    "llm_provider": "deepseek",
                    "deepseek_routing_cache_dir": cache,
                    "deepseek_routing_usage_path": temporary / job_id / "routing.csv",
                    "deepseek_allow_model_fallback": False,
                    "literature_v2_stage2_root": temporary / job_id / "stage2",
                    "literature_v2_stage3a_root": temporary / job_id / "stage3a",
                    "literature_v2_stage3b_root": temporary / job_id / "stage3b",
                }
            )
            executor = RoutedExecutor(
                provider=provider,
                policy=load_routing_policy(settings),
                settings=settings,
                router=_ProductionProfileRouter(
                    settings,
                    ROUTING_PROFILES[document_id],
                ),
            )
            budget = RealAPIBudget(
                max_billable_calls=999,
                max_input_tokens=999_999_999,
                max_output_tokens=999_999_999,
            )
            if stage == "stage2":
                Stage2PipelineService(settings, executor=executor).run(
                    manifest_path=job_root / "source_manifest.csv",
                    document_id=document_id,
                    mode="real",
                    stop_after="classification",
                    resume=False,
                    allow_real_api=True,
                    budget=budget,
                )
            elif stage == "stage3a":
                Stage3APipelineService(settings, executor=executor).run(
                    document_id=document_id,
                    mode="real",
                    resume=False,
                    allow_real_api=True,
                    budget=budget,
                    stage2_dir=base.literature_v2_stage2_root / "real" / document_id,
                )
            else:
                Stage3BPipelineService(settings, executor=executor).run(
                    document_id=document_id,
                    mode="real",
                    resume=False,
                    allow_real_api=True,
                    budget=budget,
                    stage2_dir=base.literature_v2_stage2_root / "real" / document_id,
                    stage3a_dir=base.literature_v2_stage3a_root / "real" / document_id,
                )
            if provider.provider_calls != 0 or len(provider.captured) != 1:
                raise ValueError(f"Expected one zero-call boundary for {document_id}")
            units.append(
                {
                    "execution_id": (
                        f"EXP-R2-{document_id}-{provider.captured[0]['task']}"
                    ),
                    "document_id": document_id,
                    "job_id": job_id,
                    "stage": stage,
                    **provider.captured[0],
                }
            )
    return units


def _atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def build() -> dict[str, Any]:
    settings = Settings()
    runs = [_capture_once(settings) for _ in range(3)]
    canonical_runs = [_canonical_sha(run) for run in runs]
    if len(set(canonical_runs)) != 1:
        raise ValueError("Immediate remediation request plan is not stable")
    units = runs[0]
    if len({unit["canonical_request_sha256"] for unit in units}) != len(units):
        raise ValueError("Duplicate request SHA in remediation plan")
    if len({unit["cache_key"] for unit in units}) != len(units):
        raise ValueError("Duplicate cache key in remediation plan")

    output = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness/production_expansion_r2"
    )
    request_set_sha = _canonical_sha(
        [
            {
                "execution_id": unit["execution_id"],
                "request_sha": unit["canonical_request_sha256"],
                "cache_key": unit["cache_key"],
            }
            for unit in units
        ]
    )
    execution_unit_set_sha = _canonical_sha(
        sorted(unit["execution_id"] for unit in units)
    )
    serialized_input = sum(int(unit["serialized_input_tokens"]) for unit in units)
    configured_output = sum(
        int(unit["configured_max_output_tokens"]) for unit in units
    )
    per_document: dict[str, dict[str, int]] = {}
    additional_input = 0
    additional_output = 0
    for unit in units:
        document_id = str(unit["document_id"])
        input_tokens = int(unit["serialized_input_tokens"])
        output_tokens = int(unit["configured_max_output_tokens"])
        has_repair = document_id in STRUCTURED_REPAIR_DOCS
        planned_input = math.ceil(input_tokens * 1.35 * 2)
        planned_output = output_tokens * 2
        if has_repair:
            planned_input += math.ceil(45_000 * 1.35)
            planned_output += 8_192
        per_document[document_id] = {
            "formal_calls": 1,
            "transport_retry_reserve": 1,
            "structured_repair_reserve": int(has_repair),
            "max_attempts": 2 + int(has_repair),
            "additional_input_limit": planned_input,
            "additional_output_limit": planned_output,
        }
        additional_input += planned_input
        additional_output += planned_output
    additional_calls = sum(item["max_attempts"] for item in per_document.values())
    cumulative = {
        "billable_calls": BASELINE["billable_calls"] + additional_calls,
        "input_tokens": BASELINE["input_tokens"] + additional_input,
        "output_tokens": BASELINE["output_tokens"] + additional_output,
    }
    if any(cumulative[key] > ORIGINAL_HARD[key] for key in cumulative):
        raise ValueError("Remediation plan exceeds the original aggregate hard limit")

    input_snapshot = {
        "version": "production-expansion-r2-input-snapshot-v1",
        "execution_report_sha256": _sha(
            settings.project_root
            / "data/real_data/literature/11_scale_readiness/production_expansion_r1"
            / "production_expansion_r1_execution_report.json"
        ),
        "blocked_matrix_sha256": _sha(
            settings.project_root
            / "data/real_data/literature/11_scale_readiness/production_expansion_r1"
            / "production_expansion_r1_blocked_matrix.jsonl"
        ),
        "baseline": BASELINE,
        "original_aggregate_hard_limit": ORIGINAL_HARD,
        "documents": [unit["document_id"] for unit in units],
        "provider_calls": 0,
    }
    units_path = output / "production_expansion_r2_execution_units.jsonl"
    _atomic(
        units_path,
        "".join(
            json.dumps(unit, ensure_ascii=False, sort_keys=True) + "\n"
            for unit in units
        ),
    )
    manifest = {
        "version": PLAN_VERSION,
        "status": "awaiting_explicit_request_set_approval",
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": execution_unit_set_sha,
        "execution_units_sha256": _sha(units_path),
        "formal_request_count": len(units),
        "serialized_input_tokens": serialized_input,
        "configured_max_output_tokens": configured_output,
        "routes": {
            f"{unit['model_tier']}/{unit['thinking_mode']}/{unit['reasoning_effort']}": sum(
                1
                for candidate in units
                if (
                    candidate["model_tier"],
                    candidate["thinking_mode"],
                    candidate["reasoning_effort"],
                )
                == (
                    unit["model_tier"],
                    unit["thinking_mode"],
                    unit["reasoning_effort"],
                )
            )
            for unit in units
        },
        "same_wave_dependency_count": 0,
        "provider_calls": 0,
    }
    budget = {
        "version": "production-expansion-r2-budget-proposal-v1",
        "status": "awaiting_explicit_budget_approval",
        "request_set_sha256": request_set_sha,
        "baseline": BASELINE,
        "formal_calls": len(units),
        "structured_repair_reserve": len(STRUCTURED_REPAIR_DOCS),
        "transport_retry_reserve": len(units),
        "maximum_additional_attempts": additional_calls,
        "maximum_additional_input_tokens": additional_input,
        "maximum_additional_output_tokens": additional_output,
        "proposed_cumulative_hard_limit": cumulative,
        "original_aggregate_hard_limit_unchanged": ORIGINAL_HARD,
        "per_document": per_document,
        "unused_reserve_transfer_forbidden": True,
    }
    stability = {
        "version": "production-expansion-r2-stability-proof-v1",
        "runs": 3,
        "run_sha256": canonical_runs,
        "stable": True,
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": execution_unit_set_sha,
        "provider_calls": 0,
    }
    paths = {
        "input_snapshot": output / "production_expansion_r2_input_snapshot.json",
        "request_set": output / "production_expansion_r2_request_set_manifest.json",
        "budget": output / "production_expansion_r2_budget_proposal.json",
        "stability": output / "production_expansion_r2_stability_proof.json",
    }
    for key, payload in (
        ("input_snapshot", input_snapshot),
        ("request_set", manifest),
        ("budget", budget),
        ("stability", stability),
    ):
        _atomic(
            paths[key],
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )
    return {
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": execution_unit_set_sha,
        "execution_units_sha256": _sha(units_path),
        "input_snapshot_sha256": _sha(paths["input_snapshot"]),
        "request_set_manifest_sha256": _sha(paths["request_set"]),
        "budget_proposal_sha256": _sha(paths["budget"]),
        "stability_proof_sha256": _sha(paths["stability"]),
        "formal_requests": len(units),
        "maximum_additional_attempts": additional_calls,
        "proposed_cumulative_hard_limit": cumulative,
        "provider_calls": 0,
    }


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
