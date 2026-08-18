"""Concrete zero-call completeness plan for Expansion R2 Stage 3A extraction."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
    CompletenessAuditResponse,
    ExtractionCandidate,
    ExtractionIssue,
)
from backend.domain.literature_v2 import CandidateContextPack
from backend.llm.routing.executor import (
    RoutedExecutor,
    _with_response_schema,
    build_provider_request,
    canonical_request_payload_hash,
    estimate_serialized_request_tokens,
)
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.canary_stage3a_planner import (
    CanaryStage3APlanningRouter,
)
from backend.services.literature.production_expansion_r2_stage3a_plan_r1 import (
    DOCUMENTS,
)
from backend.services.literature.stage3a_pipeline import (
    COMPLETENESS_PROMPT_VERSION,
    _audit_route_class,
    _build_validation_context,
    _load_prompt,
    _load_stage2_artifacts,
    _local_completeness_projection,
    _projection_evidence_ids,
)

VERSION = "production-expansion-r2-stage3a-completeness-plan-r1"
EXTRACTION_ROOT_REL = (
    "data/real_data/literature/11_scale_readiness/"
    "production-expansion-r2-stage3a-extraction-r1"
)
EXTRACTION_REPORT_SHA256 = (
    "ec001185c157d29d2d24e4cf9c2e35d10c4397843c067df1603bde56c65f0e6a"
)
CANDIDATE_SNAPSHOT_MANIFEST_SHA256 = (
    "671f039d3ef1f7bd2042d1382562513fa310de67a3ad3a2ede675006c96bdae0"
)
BASELINE = {
    "billable_calls": 323,
    "input_tokens": 2_170_826,
    "output_tokens": 1_062_279,
}
SEMANTIC_AUDIT_REASONS = {
    "relevant_evidence_without_disposition",
    "table_header_ambiguous",
}


class ExpansionCompletenessPlanningError(RuntimeError):
    """A completeness input, request identity, or feasibility gate changed."""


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
        raise ExpansionCompletenessPlanningError(f"write-once plan changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    content = b"".join(_bytes(row) for row in rows)
    if path.exists() and path.read_bytes() != content:
        raise ExpansionCompletenessPlanningError(f"write-once plan changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ExpansionCompletenessPlanningError(f"expected object: {path}")
    return cast(dict[str, Any], value)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _root(settings: Settings) -> Path:
    return (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness"
        / VERSION
    )


def _extraction_root(settings: Settings) -> Path:
    return settings.project_root / EXTRACTION_ROOT_REL


def _has_physical_cells(projection: dict[str, Any]) -> bool:
    return any(table.get("physical_cells") for table in projection.get("tables") or [])


def _request_unit(
    *,
    settings: Settings,
    document_id: str,
    pack: CandidateContextPack,
    projection: dict[str, Any],
    reasons: list[str],
) -> dict[str, Any]:
    route_class = _audit_route_class(reasons)
    messages = [
        {
            "role": "system",
            "content": _load_prompt(settings.project_root, "completeness_audit"),
        },
        {
            "role": "user",
            "content": json.dumps(projection, ensure_ascii=False, sort_keys=True),
        },
    ]
    context = TaskContext(
        task_type=TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT,
        document_id=document_id,
        complexity=TaskComplexity.COMPLEX,
        risk_level=RiskLevel.MEDIUM,
        input_token_estimate=max(1, len(messages[1]["content"].encode("utf-8")) // 4),
        has_ambiguous_fields=True,
        has_cross_table_context=bool(projection.get("tables")),
        metadata={
            "stage3a_route_class": (
                "semantic_ambiguity" if route_class != "clear" else "local"
            )
        },
    )
    policy = load_routing_policy(settings)
    router = CanaryStage3APlanningRouter(policy)
    decision = router.route(context)
    request = build_provider_request(
        decision, _with_response_schema(messages, CompletenessAuditResponse)
    )
    executor = RoutedExecutor(
        provider=cast(Any, None), policy=policy, settings=settings, router=router
    )
    evidence = sorted(_projection_evidence_ids(projection))
    unit_id = "S3A-COMP-" + hashlib.sha256(
        f"{document_id}|{pack.context_pack_id}|{'|'.join(evidence)}".encode()
    ).hexdigest()[:20].upper()
    serialized = estimate_serialized_request_tokens(request)
    return {
        "execution_id": unit_id,
        "document_id": document_id,
        "context_pack_id": pack.context_pack_id,
        "target_evidence_ids": sorted(pack.evidence_ids),
        "evidence_whitelist": evidence,
        "table_whitelist": sorted(
            str(table["table_id"])
            for table in projection.get("tables") or []
            if table.get("table_id")
        ),
        "reasons": reasons,
        "dependency_sha256": canonical_request_payload_hash(projection),
        "request_sha256": canonical_request_payload_hash(request),
        "cache_key": executor.resolve_cache_key(
            context=context,
            messages=messages,
            prompt_version=COMPLETENESS_PROMPT_VERSION,
            schema_version=LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
        ),
        "messages": messages,
        "prompt_version": COMPLETENESS_PROMPT_VERSION,
        "schema_version": LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
        "routing_version": decision.routing_policy_version,
        "model": decision.model_name,
        "model_tier": decision.model_tier.value,
        "thinking": decision.thinking_mode.value,
        "reasoning_effort": decision.reasoning_effort,
        "route_class": route_class,
        "configured_max_output_tokens": decision.max_output_tokens,
        "serialized_input_tokens": serialized,
        "worst_case_json_tokens": min(5_900, 450 + min(15, len(evidence)) * 340),
        "input_feasible": serialized < 45_000,
        "output_feasible": True,
    }


def _build(settings: Settings) -> dict[str, Any]:
    extraction = _extraction_root(settings)
    if _sha(extraction / "final_report.json") != EXTRACTION_REPORT_SHA256:
        raise ExpansionCompletenessPlanningError("extraction report changed")
    if (
        _sha(extraction / "stage3a_base_candidate_snapshot_manifest.json")
        != CANDIDATE_SNAPSHOT_MANIFEST_SHA256
    ):
        raise ExpansionCompletenessPlanningError("candidate snapshot manifest changed")
    extraction_report = _json(extraction / "final_report.json")
    if extraction_report["ledger"]["cumulative_usage"] != BASELINE:
        raise ExpansionCompletenessPlanningError("extraction ledger changed")
    if not (
        extraction_report["resume"]["resumed"] is True
        and extraction_report["resume"]["provider_calls_added"] == 0
    ):
        raise ExpansionCompletenessPlanningError("extraction resume proof changed")
    candidates = [
        ExtractionCandidate.model_validate(row)
        for row in _jsonl(extraction / "extraction_candidates.jsonl")
    ]
    issues = [
        ExtractionIssue.model_validate(row)
        for row in _jsonl(extraction / "extraction_issues.jsonl")
    ]
    extraction_plan = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness/"
        "production-expansion-r2-stage3a-plan-r1"
    )
    frozen_units = _jsonl(extraction_plan / "execution_units.jsonl")
    dispositions = _jsonl(extraction_plan / "pack_dispositions.jsonl")
    results = {
        row["execution_id"]: row
        for row in _jsonl(extraction / "extraction_batch_results.jsonl")
    }
    successful_targets = {
        str(target)
        for unit in frozen_units
        if results[unit["execution_id"]]["status"] == "success"
        for target in unit["target_ids"]
    }
    disposition_by_pack = {
        (row["document_id"], row["context_pack_id"]): row for row in dispositions
    }
    provider_units: list[dict[str, Any]] = []
    python_rows: list[dict[str, Any]] = []
    frozen: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        artifacts = _load_stage2_artifacts(
            settings.literature_v2_stage2_root / "real" / document_id
        )
        ctx = _build_validation_context(document_id, artifacts)
        packs = [
            CandidateContextPack.model_validate(row)
            for row in artifacts["candidate_context_packs"]
        ]
        document_candidates = [
            row for row in candidates if row.document_id == document_id
        ]
        document_issues = [row for row in issues if row.document_id == document_id]
        before_provider = len(provider_units)
        before_python = len(python_rows)
        for pack in packs:
            disposition = disposition_by_pack[(document_id, pack.context_pack_id)]
            required_targets = {
                f"{family}:{pack.context_pack_id}"
                for family in disposition["task_families"]
            }
            processed = (not required_targets) or required_targets <= successful_targets
            projection, reasons = _local_completeness_projection(
                pack=pack,
                primary_packs=packs,
                artifacts=artifacts,
                ctx=ctx,
                candidates=document_candidates,
                issues=document_issues,
                table_rows=[],
                pack_coverage_rows=[
                    {"context_pack_id": pack.context_pack_id, "processed": processed}
                ],
            )
            semantic_reasons = sorted(set(reasons) & SEMANTIC_AUDIT_REASONS)
            if not semantic_reasons:
                python_rows.append(
                    {
                        "document_id": document_id,
                        "context_pack_id": pack.context_pack_id,
                        "status": "python_covered",
                        "disposition": (
                            "covered_by_existing_candidate_or_explicit_pack_disposition"
                        ),
                        "all_reasons": reasons,
                        "provider_required": False,
                    }
                )
                continue
            unit = _request_unit(
                settings=settings,
                document_id=document_id,
                pack=pack,
                projection=projection,
                reasons=semantic_reasons,
            )
            if not _has_physical_cells(projection) and "table_header_ambiguous" in reasons:
                python_rows.append(
                    {
                        "document_id": document_id,
                        "context_pack_id": pack.context_pack_id,
                        "status": "explicit_unresolved",
                        "disposition": "unresolved_table_without_physical_cells",
                        "all_reasons": reasons,
                        "provider_required": False,
                    }
                )
            elif not unit["input_feasible"]:
                python_rows.append(
                    {
                        "document_id": document_id,
                        "context_pack_id": pack.context_pack_id,
                        "status": "explicit_unresolved",
                        "disposition": "unresolved_oversized_table_context",
                        "all_reasons": reasons,
                        "serialized_input_tokens": unit["serialized_input_tokens"],
                        "evidence_retained": True,
                        "table_cells_truncated": False,
                        "provider_required": False,
                    }
                )
            else:
                provider_units.append(unit)
        frozen[document_id] = {
            "stage2_report_sha256": _sha(
                settings.literature_v2_stage2_root
                / "real"
                / document_id
                / "stage2_report.json"
            ),
            "candidate_count": len(document_candidates),
            "candidate_set_sha256": canonical_request_payload_hash(
                [row.model_dump(mode="json") for row in document_candidates]
            ),
            "issue_count": len(document_issues),
            "context_pack_count": len(packs),
            "provider_unit_count": len(provider_units) - before_provider,
            "python_disposition_count": len(python_rows) - before_python,
        }
    provider_units.sort(key=lambda row: (row["document_id"], row["execution_id"]))
    python_rows.sort(key=lambda row: (row["document_id"], row["context_pack_id"]))
    if len({row["execution_id"] for row in provider_units}) != len(provider_units):
        raise ExpansionCompletenessPlanningError("duplicate completeness execution ID")
    if len({row["request_sha256"] for row in provider_units}) != len(provider_units):
        raise ExpansionCompletenessPlanningError("duplicate completeness request identity")
    if any(
        not row["input_feasible"]
        or not row["output_feasible"]
        or row["model_tier"] != "pro"
        or row["thinking"] != "enabled"
        or row["reasoning_effort"] != "medium"
        for row in provider_units
    ):
        raise ExpansionCompletenessPlanningError("completeness route/feasibility failed")
    serialized = sum(int(row["serialized_input_tokens"]) for row in provider_units)
    configured_output = sum(
        int(row["configured_max_output_tokens"]) for row in provider_units
    )
    formal_calls = len(provider_units)
    structured_reserve = min(3, max(1, math.ceil(formal_calls * 0.1)))
    transport_reserve = min(4, max(2, math.ceil(formal_calls * 0.15)))
    attempts = formal_calls + structured_reserve + transport_reserve
    incremental = {
        "billable_calls": attempts,
        "input_tokens": math.ceil(serialized * 1.5),
        "output_tokens": configured_output
        + (structured_reserve + transport_reserve) * 6_000,
    }
    cumulative = {key: BASELINE[key] + incremental[key] for key in BASELINE}
    return {
        "frozen": frozen,
        "provider_units": provider_units,
        "python_rows": python_rows,
        "budget": {
            "version": f"{VERSION}-budget-v1",
            "status": "awaiting_explicit_request_set_approval",
            "baseline": BASELINE,
            "formal_calls": formal_calls,
            "structured_repair_reserve": structured_reserve,
            "transport_retry_reserve": transport_reserve,
            "maximum_attempts": attempts,
            "serialized_input_tokens": serialized,
            "configured_output_tokens": configured_output,
            "incremental_hard_limit": incremental,
            "cumulative_hard_limit": cumulative,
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
            "provider_units": row["provider_units"],
            "python_rows": row["python_rows"],
            "budget": row["budget"],
        }
        for row in builds
    ]
    run_hashes = [canonical_request_payload_hash(row) for row in projections]
    if len(set(run_hashes)) != 1:
        raise ExpansionCompletenessPlanningError("completeness plan is not stable")
    payload = builds[0]
    input_sha = _write_once(
        root / "input_snapshot.json",
        {
            "version": f"{VERSION}-input-v1",
            "extraction_report_sha256": EXTRACTION_REPORT_SHA256,
            "candidate_snapshot_manifest_sha256": (
                CANDIDATE_SNAPSHOT_MANIFEST_SHA256
            ),
            "baseline": BASELINE,
            "documents": payload["frozen"],
            "provider_calls_added": 0,
        },
    )
    python_sha = _write_jsonl(
        root / "python_dispositions.jsonl", payload["python_rows"]
    )
    units_sha = _write_jsonl(root / "execution_units.jsonl", payload["provider_units"])
    request_set_sha = canonical_request_payload_hash(
        [row["request_sha256"] for row in payload["provider_units"]]
    )
    unit_set_sha = canonical_request_payload_hash(
        [row["execution_id"] for row in payload["provider_units"]]
    )
    plan_payload = {
        "version": f"{VERSION}-execution-plan-v1",
        "status": "awaiting_explicit_request_set_approval",
        "input_snapshot_sha256": input_sha,
        "python_dispositions_sha256": python_sha,
        "execution_units_sha256": units_sha,
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": unit_set_sha,
        "python_covered_units": sum(
            row["status"] == "python_covered" for row in payload["python_rows"]
        ),
        "explicit_unresolved_units": sum(
            row["status"] == "explicit_unresolved" for row in payload["python_rows"]
        ),
        "provider_units": len(payload["provider_units"]),
        "route_distribution": dict(
            Counter(
                f"{row['model_tier']}/{row['thinking']}/{row['reasoning_effort']}"
                for row in payload["provider_units"]
            )
        ),
        "same_wave_dependency": False,
        "provider_calls_added": 0,
    }
    plan_sha = _write_once(root / "execution_plan.json", plan_payload)
    feasibility = {
        "version": f"{VERSION}-feasibility-v1",
        "provider_units": len(payload["provider_units"]),
        "total_serialized_input_tokens": payload["budget"]["serialized_input_tokens"],
        "maximum_serialized_input_tokens": max(
            (
                int(row["serialized_input_tokens"])
                for row in payload["provider_units"]
            ),
            default=0,
        ),
        "maximum_worst_case_json_tokens": max(
            (int(row["worst_case_json_tokens"]) for row in payload["provider_units"]),
            default=0,
        ),
        "all_input_below_45000": all(
            int(row["serialized_input_tokens"]) < 45_000
            for row in payload["provider_units"]
        ),
        "all_output_below_6000": all(
            int(row["worst_case_json_tokens"]) < 6_000
            for row in payload["provider_units"]
        ),
        "oversized_contexts_retained_as_explicit_unresolved": sum(
            row["disposition"] == "unresolved_oversized_table_context"
            for row in payload["python_rows"]
        ),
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
        "status": "awaiting_explicit_request_set_approval",
        "provider_calls_added": 0,
        "provider_units": len(payload["provider_units"]),
        "python_covered_units": plan_payload["python_covered_units"],
        "explicit_unresolved_units": plan_payload["explicit_unresolved_units"],
        "route_distribution": plan_payload["route_distribution"],
        "serialized_input_tokens": payload["budget"]["serialized_input_tokens"],
        "cumulative_hard_limit": payload["budget"]["cumulative_hard_limit"],
        "input_snapshot_sha256": input_sha,
        "execution_plan_sha256": plan_sha,
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": unit_set_sha,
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
