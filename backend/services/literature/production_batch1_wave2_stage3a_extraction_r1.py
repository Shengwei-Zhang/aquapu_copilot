"""Execute the frozen Production Batch 1 Wave 2 Stage 3A extraction graph."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.llm.routing.executor import (
    _with_response_schema,
    build_provider_request,
    canonical_request_payload_hash,
)
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature import canary_stage3a_extraction_execution as execution
from backend.services.literature.canary_stage3a_planner import (
    CanaryStage3APlanningRouter,
)
from backend.services.literature.production_batch1_wave2_stage2_execution_r1 import (
    DOCUMENTS,
    Wave2Stage2Error,
)
from backend.services.literature.production_batch1_wave2_stage3a_plan_r1 import (
    BASELINE,
)
from backend.services.literature.stage3a_pipeline import _load_stage2_artifacts

VERSION = "production-batch1-wave2-stage3a-extraction-r1"
PLAN_VERSION = "production-batch1-wave2-stage3a-plan-r1"
APPROVED = {
    "input_snapshot": "3eedbfae2619836601f5dd7fb2d1eeaf3ac99c7779cf985fb955920048c316b0",
    "execution_plan": "088e1a3e64dd1e14bbc80d2214ae78a00350aa520ae91db9e8c2e2d53526133b",
    "request_set": "fb7cc502e54f45e7f1c2a312040995907d43159f23d3f1f1418079d9930024b2",
    "budget": "02b0e171b2d904c0f26da4ef2e4bf63d3b3f93640fc240e931d4c7a335deb7aa",
    "stability": "21b167d77df52ce5b8d6c2f6df02569581c33ed687fd080a6cb3ab5cfe5ac1ba",
}
INCREMENTAL_CAP = {
    "billable_calls": 40,
    "input_tokens": 382_277,
    "output_tokens": 240_000,
}
CUMULATIVE_CAP = {
    "billable_calls": 381,
    "input_tokens": 3_724_395,
    "output_tokens": 933_193,
}
DOC_ATTEMPT_CAP = {
    "LIT-9F629C04BE48": 13,
    "LIT-C4E98A769737": 17,
    "PAT-EC67F2823834": 10,
}
DOC_REPAIR_CAP = {document_id: 2 for document_id in DOCUMENTS}
FORMAL_CALLS = 29
STRUCTURED_REPAIR_RESERVE = 5
TRANSPORT_RETRY_RESERVE = 6
MAXIMUM_ATTEMPTS = 40


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise Wave2Stage2Error(f"expected object: {path}")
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


def _plan(settings: Settings) -> Path:
    return (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness"
        / PLAN_VERSION
    )


def _configure_execution_module() -> None:
    execution.__dict__.update(
        {
            "VERSION": VERSION,
            "OUTPUT_REL": (
                "data/real_data/literature/11_scale_readiness/" + VERSION
            ),
            "DOCUMENT_ORDER": DOCUMENTS,
            "BASELINE": BASELINE,
            "INCREMENTAL_CAP": INCREMENTAL_CAP,
            "CUMULATIVE_CAP": CUMULATIVE_CAP,
            "DOC_ATTEMPT_CAP": DOC_ATTEMPT_CAP,
            "DOC_REPAIR_CAP": DOC_REPAIR_CAP,
        }
    )


def _gate(settings: Settings) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    plan = _plan(settings)
    bindings = {
        "input_snapshot.json": APPROVED["input_snapshot"],
        "execution_plan.json": APPROVED["execution_plan"],
        "budget_proposal.json": APPROVED["budget"],
        "stability_proof.json": APPROVED["stability"],
    }
    for name, expected in bindings.items():
        if _sha(plan / name) != expected:
            raise Wave2Stage2Error(f"approved Stage3A plan changed: {name}")
    units = _jsonl(plan / "execution_units.jsonl")
    request_set = canonical_request_payload_hash(
        [row["request_sha256"] for row in units]
    )
    if request_set != APPROVED["request_set"] or len(units) != FORMAL_CALLS:
        raise Wave2Stage2Error("Stage3A request set changed")
    loaded: dict[str, Any] = {}
    policy = load_routing_policy(settings)
    router = CanaryStage3APlanningRouter(policy)
    for document_id in DOCUMENTS:
        stage2 = settings.literature_v2_stage2_root / "real" / document_id
        loaded[document_id] = _load_stage2_artifacts(stage2)
    for unit in units:
        document_id = str(unit["document_id"])
        context = execution._unit_context(unit, loaded[document_id])
        decision = router.route(context)
        request = build_provider_request(
            decision,
            _with_response_schema(
                unit["messages"],
                execution._response_model(str(unit["task_family"])),
            ),
        )
        if canonical_request_payload_hash(request) != unit["request_sha256"]:
            raise Wave2Stage2Error(
                f"Stage3A request identity drift: {unit['execution_id']}"
            )
        if unit["model_tier"] != "pro" or unit["thinking"] != "disabled":
            raise Wave2Stage2Error("Stage3A route drift")
    if any(
        path.exists()
        for path in (
            _root(settings) / "run.lock",
            *(
                settings.literature_v2_stage3a_root / "real" / item / "run.lock"
                for item in DOCUMENTS
            ),
        )
    ):
        raise Wave2Stage2Error("Stage3A run.lock present")
    approval = {
        "version": f"{VERSION}-approval-v1",
        "authorization_source": "user_complete_all_tasks_2026-08-08",
        "approved_sha256": APPROVED,
        "execution_ids": [row["execution_id"] for row in units],
        "formal_calls": FORMAL_CALLS,
        "structured_repair_reserve": STRUCTURED_REPAIR_RESERVE,
        "transport_retry_reserve": TRANSPORT_RETRY_RESERVE,
        "maximum_attempts": MAXIMUM_ATTEMPTS,
        "incremental_hard_limit": INCREMENTAL_CAP,
        "cumulative_hard_limit": CUMULATIVE_CAP,
        "provider": "DeepSeek",
        "mock_fallback_ocr": [0, 0, 0],
    }
    execution._write_once(_root(settings) / "execution_approval.json", approval)
    return units, loaded


def run(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings().model_copy(update={"aquapu_allow_real_api": True})
    _configure_execution_module()
    units, loaded = _gate(settings)
    root = _root(settings)
    by_document = {
        document_id: [row for row in units if row["document_id"] == document_id]
        for document_id in DOCUMENTS
    }
    if not resume_only:
        for document_id in DOCUMENTS:
            execution._execute_document(
                settings,
                document_id,
                by_document[document_id],
                loaded[document_id],
            )
    documents: dict[str, Any] = {}
    all_candidates: list[dict[str, Any]] = []
    all_issues: list[dict[str, Any]] = []
    for document_id in DOCUMENTS:
        progress_path = (
            root / "documents" / document_id / "extraction_batch_checkpoint.json"
        )
        progress = _json(progress_path)
        replay_progress = {
            "units": {
                key: {
                    **row,
                    "status": (
                        "success"
                        if row.get("status") == "success"
                        or str(row.get("terminal_status", "")).startswith(
                            "provider_completed"
                        )
                        else "explicit_unresolved"
                    ),
                }
                for key, row in cast(dict[str, dict[str, Any]], progress["units"]).items()
            }
        }
        candidates, issues = execution._replay_candidates(
            settings,
            by_document[document_id],
            loaded[document_id],
            replay_progress,
        )
        candidate_rows = [row.model_dump(mode="json") for row in candidates]
        issue_rows = [row.model_dump(mode="json") for row in issues]
        execution._atomic_jsonl(
            root / "documents" / document_id / "extraction_candidates.jsonl",
            candidate_rows,
        )
        execution._atomic_jsonl(
            root / "documents" / document_id / "extraction_issues.jsonl",
            issue_rows,
        )
        all_candidates.extend(candidate_rows)
        all_issues.extend(issue_rows)
        terminal = Counter(
            str(row.get("status") or row.get("terminal_status"))
            for row in cast(dict[str, Any], progress["units"]).values()
        )
        documents[document_id] = {
            "unit_count": len(by_document[document_id]),
            "terminal_status_counts": dict(sorted(terminal.items())),
            "candidate_count": len(candidate_rows),
            "candidate_type_counts": dict(
                Counter(row["candidate_type"] for row in candidate_rows)
            ),
            "issue_count": len(issue_rows),
        }
    ids: dict[str, str] = {}
    for candidate in all_candidates:
        identity = canonical_request_payload_hash(candidate)
        prior = ids.setdefault(str(candidate["candidate_id"]), identity)
        if prior != identity:
            raise Wave2Stage2Error("same-ID/different-payload candidate")
    execution._atomic_jsonl(root / "extraction_candidates.jsonl", all_candidates)
    execution._atomic_jsonl(root / "extraction_issues.jsonl", all_issues)
    aggregate_ledger = _json(root / "canary_stage3a_extraction_aggregate_ledger.json")
    snapshot = {
        "version": f"{VERSION}-candidate-snapshot-v1",
        "immutable": True,
        "candidate_count": len(all_candidates),
        "candidate_set_sha256": canonical_request_payload_hash(all_candidates),
        "issue_set_sha256": canonical_request_payload_hash(all_issues),
        "same_id_different_payload": 0,
        "request_set_sha256": APPROVED["request_set"],
    }
    snapshot_sha = execution._write_once(root / "candidate_snapshot_manifest.json", snapshot)
    report = {
        "version": f"{VERSION}-report-v1",
        "status": "extraction_complete_awaiting_deterministic_completeness",
        "documents": documents,
        "candidate_count": len(all_candidates),
        "candidate_type_counts": dict(
            Counter(row["candidate_type"] for row in all_candidates)
        ),
        "issue_count": len(all_issues),
        "ledger": aggregate_ledger,
        "provider_mock_fallback_ocr_added": [
            aggregate_ledger["incremental_usage"]["billable_calls"],
            0,
            0,
            0,
        ],
        "candidate_snapshot_manifest_sha256": snapshot_sha,
    }
    report_sha = execution._write_once(root / "extraction_report.json", report)
    resume_sha = None
    if resume_only:
        before = aggregate_ledger["cumulative_usage"]
        resume_sha = execution._write_once(
            root / "resume_proof.json",
            {
                "version": f"{VERSION}-resume-proof-v1",
                "resumed": True,
                "provider_calls_added": 0,
                "ledger_before": before,
                "ledger_after": before,
                "report_sha256": report_sha,
                "candidate_snapshot_manifest_sha256": snapshot_sha,
            },
        )
    return {
        "status": report["status"],
        "documents": documents,
        "candidate_count": len(all_candidates),
        "ledger": aggregate_ledger,
        "report_sha256": report_sha,
        "snapshot_manifest_sha256": snapshot_sha,
        "resume_proof_sha256": resume_sha,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(resume_only=args.resume_only), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
