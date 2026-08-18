"""Deterministically close shape-only R2 profile failures without provider calls."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.core.config import Settings
from backend.domain.literature_v2 import Stage2DocumentProfile
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.base import NonBillableProviderPreflightError, ProviderCallMetrics
from backend.llm.routing.executor import (
    RoutedExecutor,
    canonical_request_payload_hash,
    estimate_serialized_request_tokens,
)
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature.production_expansion_r2_planner import ROUTING_PROFILES
from backend.services.literature.production_jobs import _ProductionProfileRouter
from backend.services.literature.stage2_pipeline import (
    Stage2PipelineService,
    _validate_profile_evidence,
)

EXECUTION_REPORT_SHA = "6a7c08c231411993896e2f3ace4631908e4146050ad2b2d3906e550fcccb46cd"
DOCUMENTS = {
    "LIT-6CE9F328EE0B": "JOB-5BF9490478C44AA4BB31",
    "PAT-15246AEA7768": "JOB-C958E367FB564861B983",
}


class NextWaveBoundary(NonBillableProviderPreflightError):
    """The invalid response is closed and the next request awaits approval."""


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


class _ReplayProvider:
    def __init__(self, replay: dict[str, dict[str, Any]]) -> None:
        self.replay = replay
        self.bound: dict[str, Any] = {}
        self.last_call_metrics: ProviderCallMetrics | None = None
        self.replayed: list[str] = []
        self.next_request: dict[str, Any] | None = None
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
        del response_model, timeout_seconds, max_retries
        request_sha = canonical_request_payload_hash(payload)
        capture = self.replay.get(request_sha)
        if capture is None:
            context = self.bound.get("context")
            self.next_request = {
                "canonical_request_sha256": request_sha,
                "cache_key": self.bound.get("cache_key"),
                "task": context.task_type.value if context is not None else None,
                "serialized_input_tokens": estimate_serialized_request_tokens(payload),
                "configured_max_output_tokens": payload.get("max_tokens"),
            }
            self.last_call_metrics = None
            raise NextWaveBoundary("next request is outside zero-call closure")
        usage = capture.get("provider_usage") or {}
        content = str(capture["raw_final_content"])
        self.last_call_metrics = ProviderCallMetrics(
            model=str(capture.get("model") or payload.get("model") or "deepseek"),
            latency_seconds=0.0,
            retry_count=0,
            repair_count=0,
            input_character_count=0,
            output_character_count=len(content),
            success=True,
            prompt_tokens=int(usage.get("input_tokens") or 0),
            completion_tokens=int(usage.get("output_tokens") or 0),
            provider_request_id=capture.get("provider_request_id"),
            finish_reason=capture.get("finish_reason"),
            content_length=len(content),
            reasoning_content_length=int(capture.get("reasoning_content_length") or 0),
        )
        self.replayed.append(request_sha)
        return content


def _replay_map(raw_root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    replay: dict[str, dict[str, Any]] = {}
    artifacts: dict[str, str] = {}
    for path in sorted(raw_root.rglob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        request_sha = payload.get("canonical_request_sha256")
        content = payload.get("raw_final_content")
        if isinstance(request_sha, str) and isinstance(content, str):
            replay[request_sha] = payload
            artifacts[request_sha] = _sha(path)
    return replay, artifacts


def run() -> dict[str, Any]:
    settings = Settings()
    plan_root = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness/production_expansion_r2"
    )
    report_path = plan_root / "execution-wave1/production_expansion_r2_execution_report.json"
    if _sha(report_path) != EXECUTION_REPORT_SHA:
        raise RuntimeError("R2 execution report changed before zero-call closure")
    output = plan_root / "execution-wave1/zero-call-profile-closure"
    if output.exists():
        raise RuntimeError("zero-call profile closure is write-once")
    results: list[dict[str, Any]] = []
    for document_id, job_id in DOCUMENTS.items():
        job_root = settings.literature_job_root / job_id
        replay, raw_artifacts = _replay_map(job_root / "raw_provider_responses_r2_wave1")
        provider = _ReplayProvider(replay)
        routed = settings.model_copy(
            update={
                "aquapu_allow_real_api": True,
                "llm_provider": "deepseek",
                "deepseek_routing_cache_dir": job_root / "cache",
                "deepseek_routing_usage_path": output / f"{document_id}_routing.csv",
                "deepseek_allow_model_fallback": False,
            }
        )
        executor = RoutedExecutor(
            provider=provider,
            policy=load_routing_policy(routed),
            settings=routed,
            router=_ProductionProfileRouter(routed, ROUTING_PROFILES[document_id]),
        )
        result = Stage2PipelineService(routed, executor=executor).run(
            manifest_path=job_root / "source_manifest.csv",
            document_id=document_id,
            mode="real",
            stop_after="classification",
            resume=False,
            allow_real_api=True,
            budget=RealAPIBudget(
                max_billable_calls=99,
                max_input_tokens=99_999_999,
                max_output_tokens=99_999_999,
            ),
        )
        unit = next(
            row
            for row in json.loads(report_path.read_text(encoding="utf-8"))["results"]
            if row["document_id"] == document_id
        )
        cache_path = job_root / "cache" / f"{unit['cache_key']}.json"
        if not cache_path.is_file():
            raise RuntimeError(f"zero-call closure did not seed profile cache: {document_id}")
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        profile = Stage2DocumentProfile.model_validate(cached["parsed_result"])
        service = Stage2PipelineService(routed)
        entry, _ = service._source_entry(job_root / "source_manifest.csv", document_id)
        artifact = service._load_or_parse(entry)
        _validate_profile_evidence(profile, artifact)
        destination = job_root / "inactive_stage_artifacts/stage2-r2-wave1-zero-call-closure"
        if result.output_dir.exists():
            if destination.exists():
                raise RuntimeError(f"closure lineage destination exists: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(result.output_dir, destination)
        normalization = {
            "policy": "profile-null-and-scalar-list-compatibility-v1",
            "document_id": document_id,
            "provider_calls_added": 0,
            "raw_artifact_sha256_by_request": raw_artifacts,
            "replayed_request_sha256": provider.replayed,
            "cache_key": unit["cache_key"],
            "cache_sha256": _sha(cache_path),
            "semantic_fact_promoted": False,
            "null_without_evidence_becomes_unresolved": True,
            "scalar_list_text_preserved_verbatim": True,
            "next_request": provider.next_request,
        }
        _atomic(output / f"{document_id}_compatibility.json", normalization)
        results.append(normalization)
    report = {
        "version": "production-expansion-r2-zero-call-profile-closure-v1",
        "status": "valid",
        "execution_report_sha256": EXECUTION_REPORT_SHA,
        "results": results,
        "provider_calls_added": 0,
        "mock_calls_added": 0,
        "fallback_calls_added": 0,
        "ocr_calls_added": 0,
    }
    final = output / "production_expansion_r2_zero_call_profile_closure_report.json"
    _atomic(final, report)
    return {
        "report_path": final.as_posix(),
        "report_sha256": _sha(final),
        "profile_caches_closed": len(results),
        "provider_calls_added": 0,
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
