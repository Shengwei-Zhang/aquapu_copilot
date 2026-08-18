"""Execute the approved pre-scale R2 Stage 3B request set."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.services.literature import canary_stage3b_execution as execution
from backend.services.literature import canary_stage3b_zero_call_planner as planner
from backend.services.literature import (
    production_expansion_pre_scale_r2_stage3b_plan as plan,
)
from backend.services.literature.production_expansion_pre_scale_r2_shared_runner import (
    DOCUMENTS as JOB_DOCUMENTS,
)
from backend.services.literature.stage3a_pipeline import validate_stage3a_artifact_set

VERSION = "production-expansion-pre-scale-r2-stage3b-execution-r1"
OUTPUT_REVISION_REL = (
    "data/real_data/literature/11_scale_readiness/production-expansion-pre-scale-r2/"
    "stage3b-execution-r1"
)
APPROVED_REQUEST_SET_SHA256 = (
    "6f1ca94f8687ed689b88560df6381acb20a4433f1bb2bfc0b8fb3218dfeb1fab"
)
APPROVED_EXECUTION_UNIT_SET_SHA256 = (
    "72da9f31e59fe90cc855a84f6cb2e6dd86db0f6ad1b00f99e601e0c958c8e76d"
)
PLAN_HASHES = {
    "stage3b_input_snapshot_manifest.json": (
        "c6a33eb6c98792305ef4c119daa5c3a6bc688821dd0500253e7a4d35787f9b90"
    ),
    "stage3b_candidate_disposition_matrix.jsonl": (
        "495c5701e8247990134b42f9e88833475ce17e041165fdb241831a846e6dca6f"
    ),
    "stage3b_sample_preresolution.json": (
        "521e704676a015666e794edade857bf6fa1172898a0f7f3f68ab96b8f022aca3"
    ),
    "stage3b_test_method_preresolution.json": (
        "53a02688051b3433fe9d26a99b618343483941c1c351a89c84a749e37e0a6d70"
    ),
    "stage3b_formulation_assignment_matrix.jsonl": (
        "99f2ee5ff2251d7970b1dd7e1dba07c0932cda80aa398ae72d9fdeeff0a8c233"
    ),
    "stage3b_procedure_assignment_matrix.jsonl": (
        "269943f99029b4eb51abe80169c209dfeb5186404db4b70e28ef84d8345e26fe"
    ),
    "stage3b_measurement_linkage_matrix.jsonl": (
        "aac78e8d4eb877930de4366899cc9c493bed764e72bc70bc66d4863f90ff5d1f"
    ),
    "stage3b_unresolved_handoff.jsonl": (
        "a59bd66efaa4d0befebcbdc255a6930abc27cfe1b981ecd1872b2d413bc00f5e"
    ),
    "stage3b_relation_coverage_contracts.json": (
        "4e2369d80cd4a905636446fb031f0bd8c6a76a692c09ecf755dd7669fd364a0d"
    ),
    "stage3b_relation_packs.jsonl": (
        "db06dd0eaea18320173e5ce380ffcbf8b3aa119fc204291b3235f9b73a604ea0"
    ),
    "stage3b_dependency_graph.json": (
        "c8e7d8d8e1838814ef28c22ddbb477ad052d91f12c951798a83db788c9e7fab6"
    ),
    "stage3b_output_feasibility.json": (
        "48c8da38708ed5cf01c65d4589edcf470c88dec027ba8ad9f0d3e3fe87471694"
    ),
    "stage3b_budget_proposal.json": (
        "02eb0904fd58a5339cf5060cfa4b8687f7b7e15cf00d18a24fa556e7ce469569"
    ),
    "stage3b_zero_call_plan_report.json": (
        "25cf8eead3545255ac8edb5e6b32d4e1d3cab4e4d3355baebf5e6c5399016d87"
    ),
    "stage3b_stability_proof.json": (
        "106ec96bfdb605a820e72a06799f2187baa304868a42cdee5216b28e8cd182f1"
    ),
    "stage3b_executor_request_set_manifest.json": (
        "c199ffd8283a41bc708e3ab000ec0806277b889b116f581bb2ed575fdbad54c9"
    ),
    "stage3b_plan_report.json": (
        "916091b819d78054ea53445c0da00b42305aa3810d222579e11668cd4e4e1365"
    ),
}
HARD_LIMITS = {
    "billable_calls": 186,
    "input_tokens": 1_783_803,
    "output_tokens": 406_273,
}
DOCUMENT_ATTEMPT_LIMITS = {
    "LIT-04E2B784D659": 3,
    "LIT-7D3FC1E75EF3": 7,
    "LIT-F66C749FA762": 10,
    "LIT-F93F05AF99DF": 11,
    "PAT-C3B70D9CF037": 18,
    "PAT-E09C7B2A7867": 9,
}
STRUCTURED_REPAIR_LIMITS = {
    "LIT-04E2B784D659": 0,
    "LIT-7D3FC1E75EF3": 1,
    "LIT-F66C749FA762": 1,
    "LIT-F93F05AF99DF": 1,
    "PAT-C3B70D9CF037": 2,
    "PAT-E09C7B2A7867": 1,
}
EXPECTED_PACK_KIND_COUNTS = {
    "formulation_assignment": 16,
    "measurement_linkage": 9,
    "procedure_assignment": 6,
    "sample_identity": 3,
}
EXPECTED_ROUTE_COUNTS = {"pro:disabled": 25, "pro:medium": 9, "pro:high": 0}
BASELINE_LEDGER = {
    "billable_calls": 128,
    "input_tokens": 926_855,
    "output_tokens": 209_747,
}
DOCUMENT_ORDER = tuple(row[0] for row in JOB_DOCUMENTS)


class PreScaleStage3BExecutionError(RuntimeError):
    """The approved execution failed a frozen pre-provider gate."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _paths(settings: Settings) -> dict[str, Path]:
    output = settings.project_root / OUTPUT_REVISION_REL
    return {
        "plan": settings.project_root / plan.OUTPUT_REL,
        "output": output,
        "results": output / "relation_results",
        "checkpoint": output / "stage3b_execution_checkpoint.json",
        "ledger": output / "stage3b_aggregate_ledger.json",
        "routing": output / "routing",
        "run_lock": output / "run.lock",
    }


def _load_frozen_inputs_after_baseline(
    settings: Settings, plan_root: Path
) -> dict[str, Any]:
    manifest = planner._read_json(plan_root / "stage3b_input_snapshot_manifest.json")
    stage2_frozen, stage2_loaded = plan._freeze_stage2(settings)  # noqa: SLF001
    candidates: list[dict[str, Any]] = []
    for document_id in DOCUMENT_ORDER:
        planned = manifest["documents"][document_id]
        if planner._payload_sha(stage2_frozen[document_id]) != planner._payload_sha(
            planned["stage2_active_artifacts"]
        ):
            raise PreScaleStage3BExecutionError(
                f"{document_id}: Stage 2 input changed"
            )
        stage3a = plan._stage3a_dir(settings, document_id)  # noqa: SLF001
        if not validate_stage3a_artifact_set(stage3a).get("valid"):
            raise PreScaleStage3BExecutionError(
                f"{document_id}: Stage 3A became invalid"
            )
        for name, expected in planned["stage3a_artifact_sha256"].items():
            if _sha(stage3a / name) != expected:
                raise PreScaleStage3BExecutionError(
                    f"{document_id}: Stage 3A artifact changed: {name}"
                )
        candidates.extend(
            planner._read_jsonl(stage3a / "extraction_candidates.jsonl")
        )
    if len(candidates) != 238:
        raise PreScaleStage3BExecutionError("candidate count changed after baseline")
    return {"candidates": candidates, "stage2": stage2_loaded}


def _configure() -> None:
    plan._configure()  # noqa: SLF001
    execution.__dict__.update(
        {
            "VERSION": VERSION,
            "OUTPUT_REVISION_REL": OUTPUT_REVISION_REL,
            "PLAN_HASHES": PLAN_HASHES,
            "HARD_LIMITS": HARD_LIMITS,
            "DOCUMENT_ATTEMPT_LIMITS": DOCUMENT_ATTEMPT_LIMITS,
            "STRUCTURED_REPAIR_LIMITS": STRUCTURED_REPAIR_LIMITS,
            "TRANSPORT_RETRY_LIMIT": 3,
            "DOCUMENT_ORDER": DOCUMENT_ORDER,
            "BASELINE_LEDGER": BASELINE_LEDGER,
            "OUTPUT_REL": plan.OUTPUT_REL,
            "EXPECTED_CANDIDATE_COUNT": 238,
            "EXPECTED_PACK_COUNT": 34,
            "EXPECTED_PACK_KIND_COUNTS": EXPECTED_PACK_KIND_COUNTS,
            "EXPECTED_ROUTE_COUNTS": EXPECTED_ROUTE_COUNTS,
            # The frozen matrix has 26 Measurement rows: 24 dependency-gated,
            # one dropped dependency, and one unmapped field.  Only the first
            # group is potentially recoverable during Stage 3B reconciliation.
            "EXPECTED_POTENTIAL_MEASUREMENT_COUNT": 24,
            "EXPECTED_HANDOFF_ROWS": 93,
            "EXPECTED_AGGREGATE_OUTPUT_EXHAUSTED_HANDOFF_ROWS": 0,
            "ALLOW_FORMAL_MEASUREMENTS": True,
            "APPROVED_REQUEST_SET_SHA256": APPROVED_REQUEST_SET_SHA256,
            "_freeze_stage2": plan._freeze_stage2,
            "_freeze_inputs": plan._freeze_inputs,
            "_stage3a_dir": plan._stage3a_dir,
            "_request_contract": planner._request_contract,
            "_load_frozen_inputs_after_baseline": (
                _load_frozen_inputs_after_baseline
            ),
            "_paths": _paths,
        }
    )


def _verify_plan(settings: Settings) -> None:
    root = settings.project_root / plan.OUTPUT_REL
    for name, expected in PLAN_HASHES.items():
        if _sha(root / name) != expected:
            raise PreScaleStage3BExecutionError(f"frozen plan changed: {name}")
    manifest = planner._read_json(
        root / "stage3b_executor_request_set_manifest.json"
    )
    if manifest.get("request_set_sha256") != APPROVED_REQUEST_SET_SHA256:
        raise PreScaleStage3BExecutionError("approved request-set changed")
    if (
        manifest.get("execution_unit_set_sha256")
        != APPROVED_EXECUTION_UNIT_SET_SHA256
    ):
        raise PreScaleStage3BExecutionError("approved execution-unit set changed")
    if manifest.get("request_count") != 34:
        raise PreScaleStage3BExecutionError("approved request count changed")


def execute(
    *, settings: Settings, resume: bool, preflight_only: bool = False
) -> dict[str, Any]:
    _configure()
    _verify_plan(settings)
    paths = _paths(settings)
    approval = {
        "version": f"{VERSION}-approval-v1",
        "scope": "six-document pre-scale R2 Stage 3B only",
        "approved_request_set_sha256": APPROVED_REQUEST_SET_SHA256,
        "approved_execution_unit_set_sha256": APPROVED_EXECUTION_UNIT_SET_SHA256,
        "plan_hashes": PLAN_HASHES,
        "baseline_ledger": BASELINE_LEDGER,
        "hard_limits": HARD_LIMITS,
        "formal_request_count": 34,
        "route_counts": EXPECTED_ROUTE_COUNTS,
        "stage3c_authorized": False,
    }
    execution._write_once(  # noqa: SLF001
        paths["output"] / "stage3b_execution_approval.json",
        execution._canonical_bytes(approval),  # noqa: SLF001
    )
    if not paths["ledger"].is_file():
        execution._write_once(  # noqa: SLF001
            paths["ledger"],
            execution._canonical_bytes(  # noqa: SLF001
                {"cumulative_usage": BASELINE_LEDGER}
            ),
        )
    return execution.execute_canary_stage3b(
        settings=settings,
        resume=resume,
        preflight_only=preflight_only,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    settings = Settings(project_root=args.project_root.resolve())
    try:
        result = execute(
            settings=settings,
            resume=args.resume,
            preflight_only=args.preflight_only,
        )
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps(
                {"status": "failed", "error": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False,
            )
        )
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
