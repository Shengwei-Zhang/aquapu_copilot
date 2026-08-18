"""Execute the approved Stage 3B plan for the six Expansion R2 documents."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.services.artifact_manifest import ArtifactManifestService
from backend.services.literature import canary_stage3b_execution as execution
from backend.services.literature import canary_stage3b_zero_call_planner as planner
from backend.services.literature import production_expansion_r2_stage3b_plan_r1 as plan
from backend.services.literature.production_expansion_r2_stage3a_plan_r1 import DOCUMENTS

VERSION = "production-expansion-r2-stage3b-execution-r1"
OUTPUT_REVISION_REL = (
    "data/real_data/literature/11_scale_readiness/"
    "production-expansion-r2-stage3b-execution-r1"
)
APPROVED_REQUEST_SET_SHA256 = (
    "ec778d76affbb4c703a66b1127f85615cb775526c77aac252e26907b208bd7f2"
)
APPROVED_EXECUTION_UNIT_SET_SHA256 = (
    "4ea1557a54b7589b6557e07a2f187b4416fe2e5d62177018b57a426b2cd3aea3"
)
PLAN_HASHES = {
    "stage3b_input_snapshot_manifest.json": (
        "16133a1cd67699da6c591e79cf068556ae0fbb3215068ed5f69f381c12312f0f"
    ),
    "stage3b_relation_packs.jsonl": (
        "59e47375c4d11db95eb9f205ddce539c43093620a0dfd2286ae6b35ed271d3e4"
    ),
    "stage3b_dependency_graph.json": (
        "8d6a68b803ef571449c5a3f874d2830c39cb0d5da73940878841ffc3c1147572"
    ),
    "stage3b_output_feasibility.json": (
        "5d0f3649765716cb5df95028524f49168cfef29b450d07e11d9c068a82c4c06c"
    ),
    "stage3b_budget_proposal.json": (
        "6f8296a13fb713e20b2bc38ccf5dceba601288d19f44a6a50d5801b7ea96ed23"
    ),
    "stage3b_stability_proof.json": (
        "978dfffb7d67c078505f646822ef739f60cea02685f435b50bcd01f60366f918"
    ),
    "stage3b_zero_call_plan_report.json": (
        "f7be7bc45b9fecd9b7ed9e37e53db70a5351c425e3595365e0ee5c4b37e58610"
    ),
    "stage3b_executor_request_set_manifest.json": (
        "72ea2d51659f3f9d830bc7d2fb731a91a3f6b9d08843364e422d3a26b4d6996d"
    ),
    "production_expansion_r2_stage3b_plan_report.json": (
        "7027b8678c0aae6446cb1ed1985e8deddcefc841838eabe19a3da4ca73d43b9a"
    ),
}
HARD_LIMITS = {
    "billable_calls": 400,
    "input_tokens": 2_916_409,
    "output_tokens": 1_311_779,
}
DOCUMENT_ATTEMPT_LIMITS = {
    "LIT-1E9389943453": 5,
    "LIT-826764186176": 3,
    "LIT-AAEEF490E221": 7,
    "LIT-6CE9F328EE0B": 22,
    "PAT-10744598F872": 9,
    "PAT-15246AEA7768": 7,
}
STRUCTURED_REPAIR_LIMITS = {
    "LIT-1E9389943453": 1,
    "LIT-826764186176": 0,
    "LIT-AAEEF490E221": 1,
    "LIT-6CE9F328EE0B": 2,
    "PAT-10744598F872": 1,
    "PAT-15246AEA7768": 1,
}
EXPECTED_PACK_KIND_COUNTS = {
    "sample_identity": 1,
    "test_method_identity": 3,
    "procedure_assignment": 8,
    "measurement_linkage": 17,
}
EXPECTED_ROUTE_COUNTS = {"pro:disabled": 12, "pro:medium": 17, "pro:high": 0}
RECONCILIATION_REVISION = f"{VERSION}-reconciliation-r2"
RECONCILIATION_OUTPUT_REL = f"{OUTPUT_REVISION_REL}-reconciliation-r2"


class ExpansionStage3BExecutionError(RuntimeError):
    """The approved Expansion R2 Stage 3B execution failed closed."""


def _paths(settings: Settings) -> dict[str, Path]:
    root = settings.project_root
    output = root / OUTPUT_REVISION_REL
    upstream = root / plan.STAGE3A_FINAL_REL
    return {
        "plan": root / plan.OUTPUT_REL,
        "output": output,
        "results": output / "relation_results",
        "checkpoint": output / "production_expansion_r2_stage3b_checkpoint.json",
        "ledger": upstream / "canary_stage3a_r2_ledger.json",
        "routing": upstream / "routing",
        "run_lock": output / "run.lock",
    }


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
            "DOCUMENT_ORDER": DOCUMENTS,
            "BASELINE_LEDGER": plan.BASELINE_LEDGER,
            "OUTPUT_REL": plan.OUTPUT_REL,
            "EXPECTED_CANDIDATE_COUNT": 405,
            "EXPECTED_PACK_COUNT": 29,
            "EXPECTED_PACK_KIND_COUNTS": EXPECTED_PACK_KIND_COUNTS,
            "EXPECTED_ROUTE_COUNTS": EXPECTED_ROUTE_COUNTS,
            "EXPECTED_POTENTIAL_MEASUREMENT_COUNT": 52,
            "EXPECTED_HANDOFF_ROWS": 206,
            "EXPECTED_AGGREGATE_OUTPUT_EXHAUSTED_HANDOFF_ROWS": 5,
            "ALLOW_FORMAL_MEASUREMENTS": True,
            "APPROVED_REQUEST_SET_SHA256": APPROVED_REQUEST_SET_SHA256,
            "_freeze_stage2": plan._freeze_stage2,
            "_freeze_inputs": plan._freeze_inputs,
            "_stage3a_dir": plan._stage3a_dir,
            "_request_contract": planner._request_contract,
            "_paths": _paths,
        }
    )


def _verify_additional_bindings(settings: Settings) -> None:
    root = settings.project_root / plan.OUTPUT_REL
    for filename, expected_sha in PLAN_HASHES.items():
        if hashlib.sha256((root / filename).read_bytes()).hexdigest() != expected_sha:
            raise ExpansionStage3BExecutionError(f"frozen plan changed: {filename}")
    manifest = json.loads(
        (root / "stage3b_executor_request_set_manifest.json").read_text(encoding="utf-8")
    )
    if manifest.get("request_set_sha256") != APPROVED_REQUEST_SET_SHA256:
        raise ExpansionStage3BExecutionError("approved request-set SHA changed")
    if manifest.get("execution_unit_set_sha256") != APPROVED_EXECUTION_UNIT_SET_SHA256:
        raise ExpansionStage3BExecutionError("approved execution-unit-set SHA changed")
    if manifest.get("request_count") != 29:
        raise ExpansionStage3BExecutionError("approved request count changed")


def execute(*, settings: Settings, resume: bool, preflight_only: bool = False) -> dict[str, Any]:
    _configure()
    _verify_additional_bindings(settings)
    output = settings.project_root / OUTPUT_REVISION_REL
    approval = {
        "version": f"{VERSION}-approval-v1",
        "scope": "six-document Expansion R2 Stage 3B only",
        "approved_request_set_sha256": APPROVED_REQUEST_SET_SHA256,
        "approved_execution_unit_set_sha256": APPROVED_EXECUTION_UNIT_SET_SHA256,
        "plan_hashes": PLAN_HASHES,
        "baseline_ledger": plan.BASELINE_LEDGER,
        "hard_limits": HARD_LIMITS,
        "formal_request_count": 29,
        "route_counts": EXPECTED_ROUTE_COUNTS,
        "stage3c_authorized": False,
    }
    execution._write_once(  # noqa: SLF001
        output / "production_expansion_r2_stage3b_execution_approval.json",
        execution._canonical_bytes(approval),  # noqa: SLF001
    )
    return execution.execute_canary_stage3b(
        settings=settings,
        resume=resume,
        preflight_only=preflight_only,
    )


def reconcile_r2(*, settings: Settings) -> dict[str, Any]:
    """Rebuild formal artifacts from terminal results without provider calls."""

    _configure()
    _verify_additional_bindings(settings)
    original_paths = _paths(settings)
    checkpoint = json.loads(original_paths["checkpoint"].read_text(encoding="utf-8"))
    if len(checkpoint.get("terminal_results") or {}) != 29:
        raise ExpansionStage3BExecutionError("provider phase is not terminal 29/29")
    ledger_before = execution._ledger(original_paths["ledger"])  # noqa: SLF001
    if ledger_before != checkpoint.get("cumulative_usage"):
        raise ExpansionStage3BExecutionError("checkpoint/ledger mismatch")
    packs, _contracts, loaded = execution._preflight(  # noqa: SLF001
        settings,
        original_paths,
        require_baseline=False,
    )
    results = [
        checkpoint["terminal_results"][str(pack["pack_id"])] for pack in packs
    ]
    output = settings.project_root / RECONCILIATION_OUTPUT_REL
    reconciliation_paths = {
        **original_paths,
        "output": output,
        "results": original_paths["results"],
        "checkpoint": original_paths["checkpoint"],
        "run_lock": output / "run.lock",
    }
    execution.VERSION = RECONCILIATION_REVISION
    report = execution._reconcile_all(  # noqa: SLF001
        settings=settings,
        paths=reconciliation_paths,
        results=results,
        cumulative=ledger_before,
        loaded=loaded,
    )
    formal_measurements = sum(
        int(document["formal_counts"]["measurements"])
        for document in report["documents"].values()
    )
    formal_orphans = sum(
        int(document["formal_measurement_orphan_count"])
        for document in report["documents"].values()
    )
    if formal_measurements != 2 or formal_orphans != 0:
        raise ExpansionStage3BExecutionError(
            "formal Measurement reconciliation did not close at 2/0"
        )
    validation = ArtifactManifestService(settings).validate()
    if not all(row["passed"] for row in validation):
        raise ExpansionStage3BExecutionError("global artifacts validation failed")
    active_hashes: dict[str, dict[str, str]] = {}
    for document_id in DOCUMENTS:
        active = (
            settings.literature_v2_stage3b_root
            / "real"
            / document_id
            / "revisions"
            / RECONCILIATION_REVISION
            / "active_artifacts"
        )
        active_hashes[document_id] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(active.iterdir())
            if path.is_file()
        }
    report_sha_before = hashlib.sha256(
        (output / "canary_stage3b_execution_report.json").read_bytes()
    ).hexdigest()
    hashes_before = deepcopy(active_hashes)
    second = execution._reconcile_all(  # noqa: SLF001
        settings=settings,
        paths=reconciliation_paths,
        results=results,
        cumulative=ledger_before,
        loaded=loaded,
    )
    report_sha_after = hashlib.sha256(
        (output / "canary_stage3b_execution_report.json").read_bytes()
    ).hexdigest()
    active_hashes_after: dict[str, dict[str, str]] = {}
    for document_id in DOCUMENTS:
        active = (
            settings.literature_v2_stage3b_root
            / "real"
            / document_id
            / "revisions"
            / RECONCILIATION_REVISION
            / "active_artifacts"
        )
        active_hashes_after[document_id] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(active.iterdir())
            if path.is_file()
        }
    if (
        second != report
        or report_sha_after != report_sha_before
        or active_hashes_after != hashes_before
        or execution._ledger(original_paths["ledger"]) != ledger_before  # noqa: SLF001
    ):
        raise ExpansionStage3BExecutionError("zero-call reconciliation resume changed")
    remediation = {
        "version": f"{RECONCILIATION_REVISION}-report-v1",
        "status": "valid",
        "source_execution_revision": VERSION,
        "source_checkpoint_sha256": hashlib.sha256(
            original_paths["checkpoint"].read_bytes()
        ).hexdigest(),
        "deterministic_repairs": {
            "field_storage_category_mismatch_quarantined": True,
            "planner_canonical_test_method_ids_materialized": True,
            "formal_ready_measurement_links_materialized": 2,
            "provider_calls_added": 0,
        },
        "ledger": ledger_before,
        "formal_measurement_count": formal_measurements,
        "formal_measurement_orphan_count": formal_orphans,
        "active_artifact_hashes": active_hashes,
        "execution_report_sha256": report_sha_before,
        "global_artifacts_validation": {
            "valid": True,
            "check_count": len(validation),
        },
    }
    remediation_sha = execution._write_once(  # noqa: SLF001
        output / "production_expansion_r2_stage3b_reconciliation_r2_report.json",
        execution._canonical_bytes(remediation),  # noqa: SLF001
    )
    resume_proof = {
        "version": f"{RECONCILIATION_REVISION}-resume-proof-v1",
        "resumed": True,
        "provider_calls_added": 0,
        "ledger_unchanged": True,
        "active_artifact_hashes_unchanged": True,
        "execution_report_sha256": report_sha_after,
        "remediation_report_sha256": remediation_sha,
    }
    resume_sha = execution._write_once(  # noqa: SLF001
        output / "production_expansion_r2_stage3b_resume_proof.json",
        execution._canonical_bytes(resume_proof),  # noqa: SLF001
    )
    return {
        "status": "valid",
        "resumed": True,
        "provider_calls_added": 0,
        "ledger": ledger_before,
        "formal_measurements": formal_measurements,
        "formal_measurement_orphans": formal_orphans,
        "execution_report_sha256": report_sha_before,
        "remediation_report_sha256": remediation_sha,
        "resume_proof_sha256": resume_sha,
        "active_artifact_hashes": active_hashes,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--reconcile-r2", action="store_true")
    args = parser.parse_args()
    settings = Settings(project_root=args.project_root.resolve())
    try:
        result = (
            reconcile_r2(settings=settings)
            if args.reconcile_r2
            else execute(
                settings=settings,
                resume=args.resume,
                preflight_only=args.preflight_only,
            )
        )
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
