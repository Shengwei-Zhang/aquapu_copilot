"""Execute the frozen Production Expansion R2 Stage 2 wave 2."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from typing import Any

from backend.core.config import Settings
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.budget import BudgetedRoutedProvider
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing.executor import RoutedExecutor
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature.production_expansion_r2_planner import ROUTING_PROFILES
from backend.services.literature.production_expansion_r2_runner import (
    _ApprovedRequestGuard,
    _atomic,
    _load_units,
    _raw_count,
    _sha,
)
from backend.services.literature.production_expansion_r2_wave2_planner import (
    BASELINE as WAVE2_BASELINE,
)
from backend.services.literature.production_expansion_r2_wave3_planner import (
    BASELINE as WAVE3_BASELINE,
)
from backend.services.literature.production_expansion_r2_wave3_planner import (
    WAVE4_BASELINE,
    WAVE5_BASELINE,
    WAVE6_BASELINE,
)
from backend.services.literature.production_jobs import _ProductionProfileRouter
from backend.services.literature.provider_raw_capture import RawCapturingRoutedProvider
from backend.services.literature.stage2_pipeline import (
    Stage2PipelineService,
    validate_stage2_artifact_set,
)

REQUEST_SET_SHA = "224f59ad4eaf2dac9f1b7aaf5b85d4e668f513ed7979c70241ea8a45af5ae507"
EXECUTION_UNIT_SET_SHA = (
    "959c6b95aec9eb5b3626e790322e9cd4639e7f64938a40c1258c4f769994f336"
)
FROZEN_FILE_SHA = {
    "production_expansion_r2_wave2_input_snapshot.json": (
        "fb3cdbd0f7bee85d6a962432f8b38e40af6fb1a3c2dde6eff94d6bef76b18062"
    ),
    "production_expansion_r2_wave2_request_manifest.json": (
        "7eab2e4a31a3e8ef0c9a83fb5d3aabf13c21a98b0e7bbfbb8f8af12dcb8cb49a"
    ),
    "production_expansion_r2_wave2_execution_units.jsonl": (
        "fefb1b69b45f056966b27b532ac593f287b7ceef1ad32b3118fa61b4662e8d71"
    ),
    "production_expansion_r2_wave2_budget_proposal.json": (
        "4aa676b1000505477a6cc3d68ac27a75555cb9bf8dc5e01b1ad556cfcafecc6b"
    ),
    "production_expansion_r2_wave2_stability_proof.json": (
        "c310d441efeb5cda1a96b99f8aa57eba87489c71614e61543b554b8d26b41c2e"
    ),
}
WAVE3_REQUEST_SET_SHA = (
    "3fbe1fbdd083242ffaf5ea763570e1266e1aa83016c77bc790b005daf12743b3"
)
WAVE3_EXECUTION_UNIT_SET_SHA = (
    "6ef12002652e502bdfbe6fd0b32a2a76c2e0e5285dc50e818078e26cc3383412"
)
WAVE3_FROZEN_FILE_SHA = {
    "production_expansion_r2_wave3_input_snapshot.json": (
        "263da6a265800b4f85845cada19552ff42c45ca257412670e5a104c1d365aeb3"
    ),
    "production_expansion_r2_wave3_request_manifest.json": (
        "8f04aa5078da4394baf92ea7051cdab71555aaf522a6b3c5eab62b8b682b9dd8"
    ),
    "production_expansion_r2_wave3_execution_units.jsonl": (
        "ca4628a0137f80d333df6bb35c7eaff064c6e9694c68ba2a13b7232208d9bdff"
    ),
    "production_expansion_r2_wave3_budget_proposal.json": (
        "3aee5e12b8ce531b77bb558d08b4fa7d3629dd01b796f96c29e48b56caad133d"
    ),
    "production_expansion_r2_wave3_stability_proof.json": (
        "33b2cea1d589933327f59d05473ad0e435e2736b6b0503e42ea6e72a8c3009ae"
    ),
}
WAVE4_REQUEST_SET_SHA = (
    "9acce43344fdedb2643dda8759df6ea0214c2de16485c0fcd9fa99b41cec1c27"
)
WAVE4_EXECUTION_UNIT_SET_SHA = (
    "1e3d4414b0f565755150f2a7afa101349e4b46154e06aaf8eea1f7a28f9d6489"
)
WAVE4_FROZEN_FILE_SHA = {
    "production_expansion_r2_wave4_input_snapshot.json": (
        "500e1f43b2db718bc34e0c508639fde85c6d81bb9125391f513130ef255bae60"
    ),
    "production_expansion_r2_wave4_request_manifest.json": (
        "4fc33e5ef0e1cd2d892608018f903313387b02719223f1ab0155a0bb3b405a2e"
    ),
    "production_expansion_r2_wave4_execution_units.jsonl": (
        "c76f60907db1100d52ca439ef1041d7d4391bc811109519d11599b8921da07fe"
    ),
    "production_expansion_r2_wave4_budget_proposal.json": (
        "c498c508e2836941bb2ab3f3fdfa13abb092d48ece72363ae6523c89003e10e6"
    ),
    "production_expansion_r2_wave4_stability_proof.json": (
        "a351bd50fb5d4c3f62c303e1c0e7569cbf1d2b4aaa010d3447d5fc570faf561f"
    ),
}
WAVE5_REVISION4_REQUEST_SET_SHA = (
    "53d1a75a899997fe061a3b146372cd7784f62bd5e7bfd19ca3f4ca90db955c96"
)
WAVE5_REVISION4_EXECUTION_UNIT_SET_SHA = (
    "418ae4d998a78aae63adf12b279020b52626742e68a84795364a7bcadb84ee84"
)
WAVE5_REVISION4_FROZEN_FILE_SHA = {
    "production_expansion_r2_wave5_revision4_input_snapshot.json": (
        "f23b5df1c7357f394acfa3b808a862bfea66e0318dc3b40f524059c616de9e73"
    ),
    "production_expansion_r2_wave5_revision4_request_manifest.json": (
        "6ef9e0b5a84a2992967f490b6df99746afe1330a7475378ff4570c6e31ad0a40"
    ),
    "production_expansion_r2_wave5_revision4_execution_units.jsonl": (
        "a5de618f05655831412381504507fcda390e50fc392861bea99502b6f30ea29d"
    ),
    "production_expansion_r2_wave5_revision4_budget_proposal.json": (
        "95f345a5b3a4678d75a95d265a9b2a7014590e055d42f9bf9b263a1de2efe701"
    ),
    "production_expansion_r2_wave5_revision4_stability_proof.json": (
        "c3a662ba0832f48f2562c20ea74775541553d9f56f7d51295c84c9ba49c6d4ac"
    ),
}
WAVE6_REQUEST_SET_SHA = (
    "ce40b1cbc17b964b75c26fa0e387debc9031bf9c56b6a63c7b858dd6f021c613"
)
WAVE6_EXECUTION_UNIT_SET_SHA = (
    "a832e875d79f864cbd4f52c070a05cfcc746320ca2bb1ee9288acaa4f6898b0d"
)
WAVE6_FROZEN_FILE_SHA = {
    "production_expansion_r2_wave6_input_snapshot.json": (
        "8f8746f7cd4e3c6e6241d12fdce62f8904cbd996140fd3a6d0c07fad0398b924"
    ),
    "production_expansion_r2_wave6_request_manifest.json": (
        "f78fa046a20a9442e2019c1f9cbb4cb0de5524a3713e227e01fd3d6615b700b2"
    ),
    "production_expansion_r2_wave6_execution_units.jsonl": (
        "ea0dd0372cf22405ad60082f0caee10128887a1c69902ed90e4289ef894f21e8"
    ),
    "production_expansion_r2_wave6_budget_proposal.json": (
        "cc6fcffdf9c79effa25d14166ebec7516e22583f97bdf5dcaefe8dc1a8b58203"
    ),
    "production_expansion_r2_wave6_stability_proof.json": (
        "a3a53567035821560f60282be7d44ffeb9614b35c36c8eb115a9e81a69c6b964"
    ),
}


def _cumulative(
    additional: dict[str, int],
    baseline: dict[str, int],
) -> dict[str, int]:
    return {key: int(baseline[key]) + int(additional[key]) for key in additional}


def run(*, wave: int = 2, revision: str | None = None) -> dict[str, Any]:
    settings = Settings()
    if wave == 2:
        request_set_sha = REQUEST_SET_SHA
        execution_unit_set_sha = EXECUTION_UNIT_SET_SHA
        frozen_file_sha: dict[str, str] = dict(FROZEN_FILE_SHA)
        baseline: dict[str, int] = dict(WAVE2_BASELINE)
    elif wave == 3:
        request_set_sha = WAVE3_REQUEST_SET_SHA
        execution_unit_set_sha = WAVE3_EXECUTION_UNIT_SET_SHA
        frozen_file_sha = dict(WAVE3_FROZEN_FILE_SHA)
        baseline = dict(WAVE3_BASELINE)
    elif wave == 4:
        request_set_sha = WAVE4_REQUEST_SET_SHA
        execution_unit_set_sha = WAVE4_EXECUTION_UNIT_SET_SHA
        frozen_file_sha = dict(WAVE4_FROZEN_FILE_SHA)
        baseline = dict(WAVE4_BASELINE)
    elif wave == 5 and revision == "revision4":
        request_set_sha = WAVE5_REVISION4_REQUEST_SET_SHA
        execution_unit_set_sha = WAVE5_REVISION4_EXECUTION_UNIT_SET_SHA
        frozen_file_sha = dict(WAVE5_REVISION4_FROZEN_FILE_SHA)
        baseline = dict(WAVE5_BASELINE)
    elif wave == 6 and revision is None:
        request_set_sha = WAVE6_REQUEST_SET_SHA
        execution_unit_set_sha = WAVE6_EXECUTION_UNIT_SET_SHA
        frozen_file_sha = dict(WAVE6_FROZEN_FILE_SHA)
        baseline = dict(WAVE6_BASELINE)
    else:
        raise ValueError(f"Unsupported R2 execution wave/revision: {wave}/{revision}")
    revision_suffix = f"_{revision}" if revision else ""
    prefix = f"production_expansion_r2_wave{wave}{revision_suffix}"
    plan_dir = f"wave{wave}{'-' + revision if revision else ''}-plan"
    plan_root = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness/production_expansion_r2"
        / plan_dir
    )
    execution_root = plan_root / "execution"
    if execution_root.exists():
        raise RuntimeError(f"R2 wave {wave} execution is write-once and already exists")
    for name, expected in frozen_file_sha.items():
        actual = _sha(plan_root / name)
        if actual != expected:
            raise RuntimeError(
                f"Frozen R2 wave {wave}/{revision} artifact mismatch: {name}: {actual}"
            )
    manifest = json.loads(
        (plan_root / f"{prefix}_request_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    if manifest.get("request_set_sha256") != request_set_sha:
        raise RuntimeError(f"R2 wave {wave} request-set SHA mismatch")
    if manifest.get("execution_unit_set_sha256") != execution_unit_set_sha:
        raise RuntimeError(f"R2 wave {wave} execution-unit-set SHA mismatch")
    if list(settings.project_root.rglob("run.lock")):
        raise RuntimeError(f"Active run.lock blocks R2 wave {wave}/{revision} execution")

    budget = json.loads(
        (plan_root / f"{prefix}_budget_proposal.json").read_text(
            encoding="utf-8"
        )
    )
    if budget.get("baseline") != baseline:
        raise RuntimeError(f"R2 wave {wave} baseline mismatch")
    units = _load_units(plan_root / f"{prefix}_execution_units.jsonl")
    if len(units) != 6:
        raise RuntimeError(f"R2 wave {wave}/{revision} must contain six units")
    if len({str(unit["canonical_request_sha256"]) for unit in units}) != 6:
        raise RuntimeError(f"R2 wave {wave}/{revision} request SHA collision")
    if len({str(unit["cache_key"]) for unit in units}) != 6:
        raise RuntimeError(f"R2 wave {wave}/{revision} cache collision")
    if any(int(unit["serialized_input_tokens"]) >= 45_000 for unit in units):
        raise RuntimeError(f"R2 wave {wave}/{revision} input feasibility failed")
    computed_routes: dict[str, int] = {}
    for unit in units:
        route = f"{unit['model_tier']}/{unit['thinking_mode']}"
        computed_routes[route] = computed_routes.get(route, 0) + 1
    if computed_routes != manifest.get("routes"):
        raise RuntimeError(f"R2 wave {wave}/{revision} route distribution changed")
    approval = {
        "version": (
            f"production-expansion-r2-wave{wave}{revision_suffix}"
            "-execution-approval-v1"
        ),
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": execution_unit_set_sha,
        "budget_proposal_sha256": frozen_file_sha[f"{prefix}_budget_proposal.json"],
        "approved_cumulative_hard_limit": budget["proposed_cumulative_hard_limit"],
        "approved_scope": f"six frozen Stage2 wave {wave} requests only",
        "provider": "deepseek",
        "mock_fallback_ocr": [0, 0, 0],
    }
    _atomic(execution_root / f"{prefix}_approval.json", approval)

    results: list[dict[str, Any]] = []
    additional = {"billable_calls": 0, "input_tokens": 0, "output_tokens": 0}
    for unit in units:
        document_id = str(unit["document_id"])
        job_id = str(unit["job_id"])
        job_root = settings.literature_job_root / job_id
        raw_root = job_root / f"raw_provider_responses_r2_wave{wave}{revision_suffix}"
        raw_before = _raw_count(raw_root)
        document_budget = budget["per_document"][document_id]
        routed = settings.model_copy(
            update={
                "aquapu_allow_real_api": True,
                "llm_provider": "deepseek",
                "deepseek_routing_cache_dir": job_root / "cache",
                "deepseek_routing_usage_path": execution_root
                / f"{document_id}_routing_usage.csv",
                "deepseek_allow_model_fallback": False,
            }
        )
        raw = RawCapturingRoutedProvider(
            DeepSeekClient(routed, MockLLMClient()),
            capture_root=raw_root,
            forbidden_secrets=(str(routed.deepseek_api_key or ""),),
        )
        guard = _ApprovedRequestGuard(
            raw,
            request_sha=str(unit["canonical_request_sha256"]),
            cache_key=str(unit["cache_key"]),
            structured_repair_reserve=int(
                document_budget["structured_repair_reserve"]
            ),
        )
        budgeted = BudgetedRoutedProvider(
            guard,
            RealAPIBudget(
                max_billable_calls=int(document_budget["max_attempts"]),
                max_input_tokens=int(document_budget["additional_input_limit"]),
                max_output_tokens=int(document_budget["additional_output_limit"]),
            ),
            max_semantic_calls=(
                1 + int(document_budget["structured_repair_reserve"])
            ),
            max_transport_retry_attempts=int(
                document_budget["transport_retry_reserve"]
            ),
            preserve_max_output_tokens=True,
        )
        executor = RoutedExecutor(
            provider=budgeted,
            policy=load_routing_policy(routed),
            settings=routed,
            router=_ProductionProfileRouter(routed, ROUTING_PROFILES[document_id]),
        )
        result = Stage2PipelineService(routed, executor=executor).run(
            manifest_path=job_root / "source_manifest.csv",
            document_id=document_id,
            mode="real",
            stop_after="classification",
            resume=True,
            allow_real_api=True,
            budget=budgeted.budget,
        )
        validation = validate_stage2_artifact_set(result.output_dir)
        usage = budgeted.snapshot()
        for key in additional:
            additional[key] += int(usage[key])
        cumulative = _cumulative(additional, baseline)
        approved_hard = budget["proposed_cumulative_hard_limit"]
        if any(cumulative[key] > int(approved_hard[key]) for key in cumulative):
            raise RuntimeError("R2 wave 2 aggregate hard limit exceeded")
        cache_path = job_root / "cache" / f"{unit['cache_key']}.json"
        formal_status = (
            "provider_completed" if cache_path.is_file() else "explicit_unresolved_output"
        )
        inactive_path: str | None = None
        if not validation.get("valid") and result.output_dir.exists():
            destination = (
                job_root
                / (
                    "inactive_stage_artifacts/"
                    f"stage2-r2-wave{wave}{revision_suffix}-partial"
                )
            )
            if destination.exists():
                raise RuntimeError(f"Inactive wave 2 destination exists: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(result.output_dir, destination)
            inactive_path = destination.as_posix()
        row = {
            "execution_id": unit["execution_id"],
            "document_id": document_id,
            "request_sha256": unit["canonical_request_sha256"],
            "cache_key": unit["cache_key"],
            "formal_status": formal_status,
            "stage2_status": result.report.status,
            "stage2_validator": validation,
            "downstream_materialized_request": guard.blocked_downstream,
            "usage": usage,
            "raw_captures_added": _raw_count(raw_root) - raw_before,
            "structured_repair_attempts": guard.repair_attempts,
            "inactive_partial_artifact_dir": inactive_path,
            "errors": result.report.errors,
        }
        results.append(row)
        _atomic(execution_root / f"{document_id}_execution_result.json", row)

    cumulative = _cumulative(additional, baseline)
    report = {
        "version": (
            f"production-expansion-r2-wave{wave}{revision_suffix}"
            "-execution-report-v1"
        ),
        "status": (
            "completed"
            if all(row["formal_status"] == "provider_completed" for row in results)
            else "completed_with_issues"
        ),
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": execution_unit_set_sha,
        "formal_units": len(results),
        "terminal_units": len(results),
        "aggregate_additional_usage": additional,
        "cumulative_conservative_usage": cumulative,
        "approved_cumulative_hard_limit": budget["proposed_cumulative_hard_limit"],
        "results": results,
        "provider": "deepseek",
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "reasoning_content_used_as_answer": False,
        "run_lock_present": bool(list(settings.project_root.rglob("run.lock"))),
        "completed_at": datetime.now(UTC).isoformat(),
        "next_gate": "zero_call_materialize_next_stage2_wave",
    }
    report_path = execution_root / f"{prefix}_execution_report.json"
    _atomic(report_path, report)
    return {
        "report_path": report_path.as_posix(),
        "report_sha256": _sha(report_path),
        "status": report["status"],
        "aggregate_additional_usage": additional,
        "cumulative_conservative_usage": cumulative,
        "unit_statuses": {
            row["document_id"]: row["formal_status"] for row in results
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
