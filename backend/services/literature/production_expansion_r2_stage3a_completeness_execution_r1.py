"""Execute the approved Expansion R2 Stage 3A completeness request graph."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    CompletenessAuditResponse,
    ExtractionCandidate,
    ExtractionIssue,
)
from backend.llm.routing.executor import (
    RoutedExecutor,
    _with_response_schema,
    build_provider_request,
    canonical_request_payload_hash,
)
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature import canary_stage3a_recovery_completeness_r2 as engine
from backend.services.literature.canary_stage3a_planner import (
    CanaryStage3APlanningRouter,
)
from backend.services.literature.production_expansion_r2_stage3a_completeness_plan_r1 import (
    BASELINE,
    CANDIDATE_SNAPSHOT_MANIFEST_SHA256,
    EXTRACTION_REPORT_SHA256,
    EXTRACTION_ROOT_REL,
)
from backend.services.literature.production_expansion_r2_stage3a_plan_r1 import (
    DOCUMENTS,
)
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set
from backend.services.literature.stage3a_pipeline import (
    COMPLETENESS_PROMPT_VERSION,
    _load_stage2_artifacts,
    _projection_evidence_ids,
    validate_stage3a_artifact_set,
)

VERSION = "production-expansion-r2-stage3a-completeness-execution-r1"
PLAN_VERSION = "production-expansion-r2-stage3a-completeness-plan-r1"
REVISION_NAME = VERSION
OUTPUT_REL = f"data/real_data/literature/11_scale_readiness/{VERSION}"
HARD_CAP = {
    "billable_calls": 352,
    "input_tokens": 2_463_959,
    "output_tokens": 1_236_279,
}
FORMAL_CALLS = 22
STRUCTURED_REPAIR_CAP = 3
TRANSPORT_RETRY_CAP = 4
APPROVED = {
    "input_snapshot": "a0890cfb5fd3fa691e8c50e277eb8705bab0c3b6bba0dd8b151d72a4ed86d340",
    "execution_plan": "8c8e2696638da21a4057a0eb1701852b8541bc017e71702f67fe8903ca16024d",
    "request_set": "bb456ed0debddab6cf556d996cfad3b02b1dd7f37999440321b291b8dbfc4c2b",
    "execution_unit_set": "aaedc53c89e755aaf5f90c7c1b38519d156b1d1f4ceb8b613f3c8aa10a0d8d4f",
    "feasibility": "936a0760af202699702e05f8fd30c08671858191066748a083df948511135dc9",
    "budget": "312c2084b5562f0968e90c11517eb45741f4a14cd8ed52b5982af41dd295f378",
    "stability": "e51e8a3e9370b24f2c1e473b9358b68546e8fec28a739c3dffecf467b5a670c1",
    "plan_report": "db95d0e776f3e7d35372db449be259dc4f1dde2a9205412fa0d6fcaffc3a424d",
}


class ExpansionCompletenessExecutionError(RuntimeError):
    """A frozen completeness identity or global execution invariant failed."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ExpansionCompletenessExecutionError(f"expected object: {path}")
    return cast(dict[str, Any], value)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _root(settings: Settings) -> Path:
    return settings.project_root / OUTPUT_REL


def _plan(settings: Settings) -> Path:
    return (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness"
        / PLAN_VERSION
    )


def _extraction(settings: Settings) -> Path:
    return settings.project_root / EXTRACTION_ROOT_REL


def _configure_engine() -> None:
    engine.__dict__.update(
        {
            "VERSION": VERSION,
            "OUTPUT_REL": OUTPUT_REL,
            "REVISION_NAME": REVISION_NAME,
            "DOCUMENT_ORDER": DOCUMENTS,
            "BASELINE": BASELINE,
            "HARD_CAP": HARD_CAP,
            "COMPLETENESS_REPAIR_CAP": STRUCTURED_REPAIR_CAP,
            "COMPLETENESS_TRANSPORT_CAP": TRANSPORT_RETRY_CAP,
        }
    )


def _context(row: dict[str, Any]) -> TaskContext:
    projection = json.loads(str(row["messages"][1]["content"]))
    return TaskContext(
        task_type=TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT,
        document_id=str(row["document_id"]),
        complexity=TaskComplexity.COMPLEX,
        risk_level=RiskLevel.MEDIUM,
        input_token_estimate=max(
            1, len(str(row["messages"][1]["content"]).encode()) // 4
        ),
        has_ambiguous_fields=True,
        has_cross_table_context=bool(projection.get("tables")),
        metadata={"stage3a_route_class": "semantic_ambiguity"},
    )


def _gate(
    settings: Settings,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    plan = _plan(settings)
    bindings = {
        "input_snapshot.json": APPROVED["input_snapshot"],
        "execution_plan.json": APPROVED["execution_plan"],
        "output_feasibility.json": APPROVED["feasibility"],
        "budget_proposal.json": APPROVED["budget"],
        "stability_proof.json": APPROVED["stability"],
        "plan_report.json": APPROVED["plan_report"],
    }
    for name, expected in bindings.items():
        if _sha(plan / name) != expected:
            raise ExpansionCompletenessExecutionError(f"frozen plan changed: {name}")
    execution_plan = _json(plan / "execution_plan.json")
    provider = _jsonl(plan / "execution_units.jsonl")
    python_rows = _jsonl(plan / "python_dispositions.jsonl")
    if len(provider) != FORMAL_CALLS:
        raise ExpansionCompletenessExecutionError("provider unit count changed")
    if canonical_request_payload_hash(
        [row["request_sha256"] for row in provider]
    ) != APPROVED["request_set"]:
        raise ExpansionCompletenessExecutionError("request set changed")
    if canonical_request_payload_hash(
        [row["execution_id"] for row in provider]
    ) != APPROVED["execution_unit_set"]:
        raise ExpansionCompletenessExecutionError("execution unit set changed")
    if execution_plan.get("request_set_sha256") != APPROVED["request_set"]:
        raise ExpansionCompletenessExecutionError("plan request-set binding changed")
    if len({row["request_sha256"] for row in provider}) != FORMAL_CALLS:
        raise ExpansionCompletenessExecutionError("duplicate request identity")
    if len({row["cache_key"] for row in provider}) != FORMAL_CALLS:
        raise ExpansionCompletenessExecutionError("duplicate cache identity")

    extraction = _extraction(settings)
    if _sha(extraction / "final_report.json") != EXTRACTION_REPORT_SHA256:
        raise ExpansionCompletenessExecutionError("extraction report changed")
    if (
        _sha(extraction / "stage3a_base_candidate_snapshot_manifest.json")
        != CANDIDATE_SNAPSHOT_MANIFEST_SHA256
    ):
        raise ExpansionCompletenessExecutionError("candidate snapshot manifest changed")
    extraction_report = _json(extraction / "final_report.json")
    if extraction_report["ledger"]["cumulative_usage"] != BASELINE:
        raise ExpansionCompletenessExecutionError("ledger baseline changed")

    input_snapshot = _json(plan / "input_snapshot.json")
    loaded: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        stage2 = settings.literature_v2_stage2_root / "real" / document_id
        validation = validate_stage2_artifact_set(stage2)
        if not validation.get("valid"):
            raise ExpansionCompletenessExecutionError(f"Stage2 invalid: {document_id}")
        if (
            _sha(stage2 / "stage2_report.json")
            != input_snapshot["documents"][document_id]["stage2_report_sha256"]
        ):
            raise ExpansionCompletenessExecutionError(
                f"Stage2 report changed: {document_id}"
            )
        loaded[document_id] = _load_stage2_artifacts(stage2)

    policy = load_routing_policy(settings)
    router = CanaryStage3APlanningRouter(policy)
    cache_executor = RoutedExecutor(
        provider=cast(Any, None), policy=policy, settings=settings, router=router
    )
    for row in provider:
        context = _context(row)
        decision = router.route(context)
        request = build_provider_request(
            decision,
            _with_response_schema(row["messages"], CompletenessAuditResponse),
        )
        if canonical_request_payload_hash(request) != row["request_sha256"]:
            raise ExpansionCompletenessExecutionError(
                f"request identity changed: {row['execution_id']}"
            )
        cache_key = cache_executor.resolve_cache_key(
            context=context,
            messages=row["messages"],
            prompt_version=COMPLETENESS_PROMPT_VERSION,
            schema_version=str(row["schema_version"]),
        )
        if cache_key != row["cache_key"]:
            raise ExpansionCompletenessExecutionError(
                f"cache identity changed: {row['execution_id']}"
            )
        projection = json.loads(str(row["messages"][1]["content"]))
        if sorted(_projection_evidence_ids(projection)) != row["evidence_whitelist"]:
            raise ExpansionCompletenessExecutionError(
                f"evidence scope changed: {row['execution_id']}"
            )
        if not set(row["target_evidence_ids"]) <= set(row["evidence_whitelist"]):
            raise ExpansionCompletenessExecutionError(
                f"target evidence escaped scope: {row['execution_id']}"
            )
        if (
            row["model_tier"] != "pro"
            or row["thinking"] != "enabled"
            or row["reasoning_effort"] != "medium"
            or decision.model_tier.value != "pro"
            or decision.thinking_mode.value != "enabled"
            or decision.reasoning_effort != "medium"
        ):
            raise ExpansionCompletenessExecutionError(
                f"route changed: {row['execution_id']}"
            )
        if int(row["serialized_input_tokens"]) >= 45_000:
            raise ExpansionCompletenessExecutionError("input feasibility changed")
        if int(row["worst_case_json_tokens"]) >= 6_000:
            raise ExpansionCompletenessExecutionError("output feasibility changed")

    locks = [
        path
        for root in (
            _root(settings),
            extraction,
            settings.literature_v2_stage3a_root / "real",
        )
        if root.exists()
        for path in root.rglob("run.lock")
    ]
    if locks:
        raise ExpansionCompletenessExecutionError(f"active run.lock: {locks}")
    return provider, python_rows, loaded


def _planned_rows(
    provider: list[dict[str, Any]], python_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in provider:
        rows.append(
            {
                **row,
                "provider_ready": True,
                "projection": json.loads(str(row["messages"][1]["content"])),
            }
        )
    for row in python_rows:
        execution_id = "S3A-COMP-PY-" + hashlib.sha256(
            f"{row['document_id']}|{row['context_pack_id']}".encode()
        ).hexdigest()[:20].upper()
        rows.append(
            {
                **row,
                "execution_id": execution_id,
                "dependency_sha256": canonical_request_payload_hash(row),
                "provider_ready": False,
            }
        )
    rows.sort(key=lambda row: (DOCUMENTS.index(str(row["document_id"])), row["execution_id"]))
    if len(rows) != 285 or len({row["execution_id"] for row in rows}) != len(rows):
        raise ExpansionCompletenessExecutionError("completeness terminal graph changed")
    return rows


def _initialize_execution(
    settings: Settings,
    provider: list[dict[str, Any]],
    python_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    root = _root(settings)
    root.mkdir(parents=True, exist_ok=True)
    approval = {
        "version": f"{VERSION}-approval-v1",
        "status": "approved_for_execution",
        "authorization_source": "user_explicit_request_set_approval_2026-08-11",
        "approved_sha256": APPROVED,
        "baseline": BASELINE,
        "cumulative_hard_limit": HARD_CAP,
        "formal_calls": FORMAL_CALLS,
        "structured_repair_reserve": STRUCTURED_REPAIR_CAP,
        "transport_retry_reserve": TRANSPORT_RETRY_CAP,
        "maximum_attempts": 29,
        "route_distribution": {"pro/enabled/medium": 22},
        "stage3b_authorized": False,
        "mock_fallback_ocr": [0, 0, 0],
    }
    engine._write_once(root / "execution_approval.json", approval)
    rows = _planned_rows(provider, python_rows)
    engine._write_once(
        root / "completeness" / "completeness_execution_plan.json",
        _json(_plan(settings) / "execution_plan.json"),
    )
    engine._write_jsonl(root / "completeness" / "completeness_units.jsonl", rows)
    ledger_path = root / "canary_stage3a_r2_ledger.json"
    if not ledger_path.exists():
        engine._write_json(
            ledger_path,
            {
                "version": VERSION,
                "baseline": BASELINE,
                "cumulative_usage": dict(BASELINE),
                "completeness": {
                    "semantic_calls": 0,
                    "transport_retry_attempts": 0,
                    "structured_repairs": 0,
                },
                "hard_cap": HARD_CAP,
            },
        )
    elif _json(ledger_path).get("cumulative_usage") != BASELINE and not (
        root / "completeness" / "completeness_checkpoint.json"
    ).exists():
        raise ExpansionCompletenessExecutionError("execution ledger baseline changed")
    return rows


def _snapshot(settings: Settings) -> dict[str, Any]:
    extraction = _extraction(settings)
    return {
        "candidates": [
            ExtractionCandidate.model_validate(row)
            for row in _jsonl(extraction / "extraction_candidates.jsonl")
        ],
        "issues": [
            ExtractionIssue.model_validate(row)
            for row in _jsonl(extraction / "extraction_issues.jsonl")
        ],
        "terminal_rows": _jsonl(extraction / "extraction_batch_results.jsonl"),
        "manifest": _json(
            extraction / "stage3a_base_candidate_snapshot_manifest.json"
        ),
    }


def _active_artifact_files(settings: Settings) -> list[Path]:
    paths: list[Path] = []
    for document_id in DOCUMENTS:
        directory = (
            settings.literature_v2_stage3a_root
            / "real"
            / document_id
            / "revisions"
            / REVISION_NAME
            / "active_artifacts"
        )
        if not directory.is_dir():
            raise ExpansionCompletenessExecutionError(
                f"active Stage3A revision missing: {document_id}"
            )
        validation = validate_stage3a_artifact_set(directory)
        if not validation.get("valid"):
            raise ExpansionCompletenessExecutionError(
                f"Stage3A validation changed: {document_id}"
            )
        paths.extend(sorted(path for path in directory.iterdir() if path.is_file()))
    return paths


def _resume(settings: Settings) -> dict[str, Any]:
    root = _root(settings)
    protected = [
        root / "canary_stage3a_r2_ledger.json",
        root / "completeness" / "completeness_checkpoint.json",
        root / "completeness" / "completeness_report.json",
        root / "stage3a_final_report.json",
        *_active_artifact_files(settings),
    ]
    before = {str(path): _sha(path) for path in protected}
    ledger = _json(root / "canary_stage3a_r2_ledger.json")
    after = {str(path): _sha(path) for path in protected}
    proof = {
        "version": f"{VERSION}-resume-proof-v1",
        "resumed": True,
        "provider_calls_added": 0,
        "ledger_before": ledger["cumulative_usage"],
        "ledger_after": ledger["cumulative_usage"],
        "protected_sha256_before": before,
        "protected_sha256_after": after,
        "unchanged": before == after,
    }
    engine._write_once(root / "stage3a_resume_proof.json", proof)
    return proof


def _execution_report(
    settings: Settings,
    completeness: dict[str, Any],
    final: dict[str, Any],
) -> dict[str, Any]:
    root = _root(settings)
    ledger = _json(root / "canary_stage3a_r2_ledger.json")
    units = cast(list[dict[str, Any]], completeness["units"])
    status_counts = Counter(str(row["terminal_status"]) for row in units)
    by_document: dict[str, Any] = {}
    planned = {
        row["execution_id"]: row
        for row in _jsonl(root / "completeness" / "completeness_units.jsonl")
    }
    for document_id in DOCUMENTS:
        doc_units = [
            row
            for row in units
            if planned[row["execution_id"]]["document_id"] == document_id
        ]
        by_document[document_id] = {
            "unit_count": len(doc_units),
            "terminal_status_counts": dict(
                Counter(str(row["terminal_status"]) for row in doc_units)
            ),
            **final["documents"][document_id],
        }
    report = {
        "version": f"{VERSION}-final-report-v1",
        "status": "stage3a_complete",
        "approved_request_set_sha256": APPROVED["request_set"],
        "unit_count": len(units),
        "provider_unit_count": FORMAL_CALLS,
        "python_covered_planned": 256,
        "explicit_unresolved_planned": 7,
        "terminal_status_counts": dict(status_counts),
        "documents": by_document,
        "ledger": ledger,
        "incremental_usage": {
            key: ledger["cumulative_usage"][key] - BASELINE[key] for key in BASELINE
        },
        "raw_capture_count": len(
            list((root / "raw_provider_responses" / "completeness").rglob("*.json"))
        ),
        "provider_mock_fallback_ocr": [
            ledger["cumulative_usage"]["billable_calls"] - BASELINE["billable_calls"],
            0,
            0,
            0,
        ],
        "stage3b_started": False,
    }
    engine._write_json(root / "execution_report.json", report)
    return report


def run(*, preflight_only: bool = False, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings().model_copy(update={"aquapu_allow_real_api": True})
    _configure_engine()
    provider, python_rows, loaded = _gate(settings)
    if resume_only:
        return _resume(settings)
    rows = _initialize_execution(settings, provider, python_rows)
    if preflight_only:
        return {
            "version": VERSION,
            "status": "preflight_valid",
            "provider_units": len(provider),
            "total_units": len(rows),
            "provider_calls_added": 0,
        }
    root = _root(settings)
    with RunLock(root / "run.lock", VERSION):
        completeness = engine._execute_completeness(
            settings, {"provider": provider, "rows": rows}
        )
        final = engine._final_reconciliation(
            settings,
            snapshot=_snapshot(settings),
            loaded=loaded,
            completeness=completeness,
        )
        report = _execution_report(settings, completeness, final)
    resume = run(resume_only=True)
    return {
        **report,
        "resume": resume,
        "execution_report_sha256": _sha(root / "execution_report.json"),
        "stage3a_final_report_sha256": _sha(root / "stage3a_final_report.json"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(preflight_only=args.preflight_only, resume_only=args.resume_only),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
