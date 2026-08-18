"""Offline controls for checkpoint recovery and local completeness auditing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
    CandidateDisposition,
    CandidateSourceScope,
    CandidateType,
    CandidateValidationStatus,
    ExtractionCandidate,
    ExtractionIssue,
    IssueCode,
    Stage3AArtifactMetadata,
    Stage3AUsageReport,
)
from backend.domain.literature_v2 import (
    CandidateContextPack,
    ChunkCategory,
    ContextPackScope,
)
from backend.domain.unified_extraction_schemas import (
    CanonicalEvidenceLocator,
    Document,
    DocumentPackage,
    EvidenceAnchor,
    EvidenceLocatorType,
)
from backend.llm.routing import create_routed_executor
from backend.llm.routing.models import (
    ModelTier,
    RiskLevel,
    TaskComplexity,
    TaskContext,
    ThinkingMode,
)
from backend.llm.routing.task_types import TaskType
from backend.services.literature.run_lock import RunAlreadyActiveError, RunLock
from backend.services.literature.stage3a_pipeline import (
    COMPLETENESS_PROMPT_VERSION,
    Stage3ABlockedError,
    Stage3APipelineService,
    _atomic_write_json,
    _audit_input_issues,
    _audit_route_class,
    _BatchState,
    _canonical_json_hash,
    _disposition_for_status,
    _is_completeness_derived_issue,
    _legacy_completeness_response_reusable,
    _local_completeness_projection,
    _python_completeness_reasons,
)
from backend.services.literature.stage3a_validation import (
    EvidenceRecord,
    ValidationContext,
)
from backend.services.literature.stage4b1_llm_review import (
    canonicalize_evidence_ids,
    llm_review_artifacts_stale,
    llm_review_dependency_hash,
)
from backend.services.literature.stage4b1_pipeline import (
    DOCUMENT_BUDGET_APPROVAL_LOCAL_PROJECTION_V2_FILENAME,
    DOCUMENT_BUDGET_APPROVAL_LOCAL_PROJECTION_V2_VERSION,
    DOCUMENT_BUDGET_APPROVAL_REVISION_2_FILENAME,
    DOCUMENT_BUDGET_APPROVAL_REVISION_2_VERSION,
    DOCUMENT_BUDGET_APPROVAL_VERSION,
    THESIS_HARD_LIMITS,
    Stage4B1PipelineService,
    _load_document_budget_approval,
    build_dynamic_budget_plan,
)


def _pack(pack_id: str, evidence_id: str) -> CandidateContextPack:
    return CandidateContextPack(
        context_pack_id=pack_id,
        document_id="DOC-1",
        chunk_ids=[f"CH-{pack_id}"],
        categories=[ChunkCategory.FORMULATION],
        token_estimate=100,
        context_scope=ContextPackScope.PRIMARY,
        canonical_semantic_identity=pack_id,
        evidence_ids=[evidence_id],
    )


def _ctx() -> ValidationContext:
    return ValidationContext(
        document_id="DOC-1",
        evidence={
            "EV-1": EvidenceRecord(
                evidence_id="EV-1",
                document_id="DOC-1",
                text="S1",
                context_pack_ids={"P1"},
            ),
            "EV-2": EvidenceRecord(
                evidence_id="EV-2",
                document_id="DOC-1",
                text="S2",
                context_pack_ids={"P2"},
            ),
        },
        pack_scopes={
            "P1": ContextPackScope.PRIMARY,
            "P2": ContextPackScope.PRIMARY,
        },
        pack_evidence={"P1": {"EV-1"}, "P2": {"EV-2"}},
        table_types={},
        stage2_sample_names=set(),
        adjacent_pack_evidence={"P1": set(), "P2": set()},
    )


def _candidate(candidate_id: str, pack_id: str, evidence_id: str) -> ExtractionCandidate:
    return ExtractionCandidate(
        candidate_id=candidate_id,
        candidate_type=CandidateType.SAMPLE_MENTION,
        document_id="DOC-1",
        context_pack_id=pack_id,
        origin_context_pack_id=pack_id,
        supporting_context_pack_ids=[pack_id],
        extraction_batch_id=f"B-{pack_id}",
        raw_payload={
            "local_ref": candidate_id,
            "sample_code_raw": "S1" if pack_id == "P1" else "S2",
            "creation_basis": "exact_sample_code",
            "evidence_ids": [evidence_id],
            "reason": "test",
        },
        evidence_ids=[evidence_id],
        source_scope=CandidateSourceScope.PRIMARY,
        validation_status=CandidateValidationStatus.VALIDATED,
        disposition=CandidateDisposition.MAPPED_EXISTING_FIELD,
        prompt_version="literature-pu-sample-formulation-extraction-v2",
        routing_policy_version="ds-routing-v1.4",
        local_ref=candidate_id,
    )


def _artifacts() -> dict[str, object]:
    return {
        "chunks": [
            {"chunk_id": "CH-P1", "text": "S1", "evidence_ids": ["EV-1"]},
            {"chunk_id": "CH-P2", "text": "S2", "evidence_ids": ["EV-2"]},
        ],
        "chunk_classification": [
            {"chunk_id": "CH-P1", "categories": ["formulation"]},
            {"chunk_id": "CH-P2", "categories": ["formulation"]},
        ],
        "table_semantics": [],
    }


def test_embedded_checkpoint_hydrates_207_payloads(tmp_path: Path) -> None:
    candidates = [
        _candidate(f"C-{index}", "P1", "EV-1").model_dump(mode="json")
        for index in range(207)
    ]
    progress = {
        "completed_batches": {
            "B-1": {
                "kind": "sample_formulation",
                "pack_ids": ["P1"],
                "candidate_ids": [row["candidate_id"] for row in candidates],
                "candidates": candidates,
                "issues": [],
            }
        },
        "completed_pack_keys": ["sample_formulation:P1"],
    }
    service = Stage3APipelineService(Settings(project_root=Path.cwd()))
    state = _BatchState()
    service._hydrate_batch_state_from_progress(state, progress, tmp_path)
    assert len(state.candidates) == 207


def test_cached_payload_is_revalidated_against_current_evidence(tmp_path: Path) -> None:
    candidate = _candidate("C-1", "P1", "EV-1").model_copy(
        update={
            "raw_payload": {
                **_candidate("C-1", "P1", "EV-1").raw_payload,
                "sample_code_raw": "NOT-IN-EVIDENCE",
            }
        }
    )
    rows = [candidate.model_dump(mode="json")]
    progress = {
        "completed_batches": {
            "B-1": {
                "kind": "sample_formulation",
                "pack_ids": ["P1"],
                "candidate_ids": ["C-1"],
                "candidates": rows,
                "issues": [],
                "payload_hash": _canonical_json_hash({"candidates": rows, "issues": []}),
                "record_count": 1,
                "candidate_record_count": 1,
                "issue_record_count": 0,
            }
        },
        "completed_pack_keys": ["sample_formulation:P1"],
    }
    service = Stage3APipelineService(Settings(project_root=Path.cwd()))
    service._usage = Stage3AUsageReport(
        document_id="DOC-1",
        source_hash="x",
        stage2_artifact_version="x",
        routing_policy_version="ds-routing-v1.4",
        provider_provenance="deepseek",
    )
    state = _BatchState()
    service._hydrate_batch_state_from_progress(
        state, progress, tmp_path, ctx=_ctx()
    )
    assert state.candidates[0].validation_status == CandidateValidationStatus.DROPPED


def test_checkpoint_same_id_different_payload_fails_closed(tmp_path: Path) -> None:
    first = _candidate("C-SAME", "P1", "EV-1").model_dump(mode="json")
    second = {
        **first,
        "raw_payload": {
            **first["raw_payload"],
            "sample_code_raw": "different",
        },
    }
    progress = {
        "completed_batches": {
            "B-1": {"kind": "sample_formulation", "candidates": [first], "issues": []},
            "B-2": {"kind": "sample_formulation", "candidates": [second], "issues": []},
        }
    }
    service = Stage3APipelineService(Settings(project_root=Path.cwd()))
    with pytest.raises(Stage3ABlockedError, match="different checkpoint payload"):
        service._hydrate_batch_state_from_progress(
            _BatchState(), progress, tmp_path
        )


def test_checkpoint_write_is_atomic_and_leaves_no_temp_file(tmp_path: Path) -> None:
    path = tmp_path / "progress.json"
    _atomic_write_json(path, {"version": 1})
    _atomic_write_json(path, {"version": 2})
    assert json.loads(path.read_text()) == {"version": 2}
    assert not path.with_name(f".{path.name}.tmp").exists()


def test_cache_contract_model_mismatch_is_rejected() -> None:
    row = _candidate("C-1", "P1", "EV-1").model_dump(mode="json")
    payload = {"candidates": [row], "issues": []}
    entry = {
        "kind": "sample_formulation",
        **payload,
        "payload_hash": _canonical_json_hash(payload),
        "record_count": 1,
        "candidate_record_count": 1,
        "issue_record_count": 0,
        "cache_contracts": [
            {
                "request_hash": "REQ-1",
                "route_scenario": "literature_pu_sample_formulation_extraction",
                "prompt_version": row["prompt_version"],
                "schema_version": row["schema_version"],
                "routing_policy_version": row["routing_policy_version"],
                "resolved_model_name": "not-the-current-model",
                "model_tier": "pro",
                "thinking_mode": "enabled",
                "reasoning_effort": "high",
            }
        ],
    }
    service = Stage3APipelineService(Settings(project_root=Path.cwd()))
    assert service._progress_entry_contract_valid(
        entry, mutate_legacy=True
    ) is False


def test_local_projection_excludes_unrelated_candidates() -> None:
    p1, p2 = _pack("P1", "EV-1"), _pack("P2", "EV-2")
    payload, _ = _local_completeness_projection(
        pack=p1,
        primary_packs=[p1, p2],
        artifacts=_artifacts(),
        ctx=_ctx(),
        candidates=[_candidate("C-1", "P1", "EV-1"), _candidate("C-2", "P2", "EV-2")],
        issues=[],
        table_rows=[],
    )
    assert [row["candidate_id"] for row in payload["local_candidates"]] == ["C-1"]
    assert "allowed_field_codes" not in payload


def test_local_projection_excludes_completeness_feedback_issues() -> None:
    p1 = _pack("P1", "EV-1")
    candidate = _candidate("C-1", "P1", "EV-1")
    base_issue = ExtractionIssue(
        issue_id="ISSUE-BASE",
        document_id="DOC-1",
        issue_code=IssueCode.FIELD_DICTIONARY_MAPPING_UNRESOLVED,
        message="base validator issue",
        candidate_id="C-1",
        context_pack_id="P1",
        evidence_ids=["EV-1"],
    )
    audit_issue = ExtractionIssue(
        issue_id="ISSUE-AUDIT",
        document_id="DOC-1",
        issue_code=IssueCode.COVERAGE_GAP,
        message="audit output must not become audit input",
        context_pack_id="P1",
        evidence_ids=["EV-1"],
        details={"origin": "stage3a_completeness_audit"},
    )
    without_feedback, _ = _local_completeness_projection(
        pack=p1,
        primary_packs=[p1],
        artifacts=_artifacts(),
        ctx=_ctx(),
        candidates=[candidate],
        issues=[base_issue],
        table_rows=[],
    )
    with_feedback, _ = _local_completeness_projection(
        pack=p1,
        primary_packs=[p1],
        artifacts=_artifacts(),
        ctx=_ctx(),
        candidates=[candidate],
        issues=[base_issue, audit_issue],
        table_rows=[],
    )
    assert _canonical_json_hash(without_feedback) == _canonical_json_hash(
        with_feedback
    )
    assert [row["issue_id"] for row in with_feedback["local_issues"]] == [
        "ISSUE-BASE"
    ]
    assert _audit_input_issues([base_issue, audit_issue]) == [base_issue]
    assert _is_completeness_derived_issue(audit_issue)


def test_hydration_does_not_reload_completeness_feedback(
    tmp_path: Path,
) -> None:
    base_issue = ExtractionIssue(
        issue_id="ISSUE-BASE",
        document_id="DOC-1",
        issue_code=IssueCode.VALUE_NOT_IN_EVIDENCE,
        message="base validator issue",
        candidate_id="C-1",
        context_pack_id="P1",
        evidence_ids=["EV-1"],
    )
    audit_issue = ExtractionIssue(
        issue_id="ISSUE-AUDIT",
        document_id="DOC-1",
        issue_code=IssueCode.COVERAGE_GAP,
        message="legacy completeness output",
        context_pack_id="P1",
        evidence_ids=["EV-1"],
    )
    (tmp_path / "extraction_issues.jsonl").write_text(
        "\n".join(
            json.dumps(row.model_dump(mode="json"))
            for row in (base_issue, audit_issue)
        )
        + "\n",
        encoding="utf-8",
    )
    service = Stage3APipelineService(Settings(project_root=Path.cwd()))
    state = _BatchState()
    service._hydrate_batch_state_from_progress(
        state,
        {"completed_batches": {}, "completed_pack_keys": []},
        tmp_path,
    )
    assert [issue.issue_id for issue in state.issues] == ["ISSUE-BASE"]


def test_v3_legacy_projection_response_is_revalidated_before_migration() -> None:
    pack = _pack("P1", "EV-1")
    payload, _ = _local_completeness_projection(
        pack=pack,
        primary_packs=[pack],
        artifacts=_artifacts(),
        ctx=_ctx(),
        candidates=[_candidate("C-1", "P1", "EV-1")],
        issues=[],
        table_rows=[],
    )
    saved = {
        "status": "provider_completed",
        "response": {
            "misses": [
                {
                    "evidence_ids": ["EV-1"],
                    "context_pack_id": "P1",
                    "note": "possible miss",
                }
            ],
            "notes": [],
        },
        "prompt_version": COMPLETENESS_PROMPT_VERSION,
        "schema_version": LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
        "routing_policy_version": "ds-routing-v1.4",
        "audit_policy_version": "local-projection-v1",
        "route_class": "cross_pack",
        "model_name": "pro",
        "thinking_mode": "enabled",
        "reasoning_effort": "medium",
    }
    policy = SimpleNamespace(flash_model="flash", pro_model="pro")
    assert _legacy_completeness_response_reusable(
        saved=saved,
        payload=payload,
        route_class="cross_pack",
        ctx=_ctx(),
        routing_policy=policy,
        routing_policy_version="ds-routing-v1.4",
    )
    saved["response"]["misses"][0]["evidence_ids"] = ["EV-OUTSIDE"]
    assert not _legacy_completeness_response_reusable(
        saved=saved,
        payload=payload,
        route_class="cross_pack",
        ctx=_ctx(),
        routing_policy=policy,
        routing_policy_version="ds-routing-v1.4",
    )


@pytest.mark.parametrize(
    "status",
    [
        CandidateValidationStatus.QUARANTINED,
        CandidateValidationStatus.CONFLICT,
        CandidateValidationStatus.UNRESOLVED,
    ],
)
def test_nonfinal_validation_status_gets_explicit_unresolved_disposition(
    status: CandidateValidationStatus,
) -> None:
    assert _disposition_for_status(
        status, None
    ) == CandidateDisposition.EVIDENCE_VALID_BUT_UNRESOLVED


def test_single_pack_candidate_change_does_not_change_other_projection() -> None:
    p1, p2 = _pack("P1", "EV-1"), _pack("P2", "EV-2")
    candidates = [_candidate("C-1", "P1", "EV-1"), _candidate("C-2", "P2", "EV-2")]
    before, _ = _local_completeness_projection(
        pack=p2,
        primary_packs=[p1, p2],
        artifacts=_artifacts(),
        ctx=_ctx(),
        candidates=candidates,
        issues=[],
        table_rows=[],
    )
    candidates[0] = candidates[0].model_copy(update={"review_required": True})
    after, _ = _local_completeness_projection(
        pack=p2,
        primary_packs=[p1, p2],
        artifacts=_artifacts(),
        ctx=_ctx(),
        candidates=candidates,
        issues=[],
        table_rows=[],
    )
    assert _canonical_json_hash(before) == _canonical_json_hash(after)


def test_measurement_dependency_change_only_invalidates_related_projection() -> None:
    p1, p2 = _pack("P1", "EV-1"), _pack("P2", "EV-2")
    sample = _candidate("S-2", "P2", "EV-2")
    measurement = ExtractionCandidate(
        candidate_id="M-2",
        candidate_type=CandidateType.MEASUREMENT,
        document_id="DOC-1",
        context_pack_id="P2",
        origin_context_pack_id="P2",
        supporting_context_pack_ids=["P2"],
        extraction_batch_id="B-P2",
        raw_payload={"raw_value": "1.2", "evidence_ids": ["EV-2"]},
        evidence_ids=["EV-2"],
        source_scope=CandidateSourceScope.PRIMARY,
        validation_status=CandidateValidationStatus.QUARANTINED,
        prompt_version="literature-pu-test-measurement-extraction-v2",
        routing_policy_version="ds-routing-v1.4",
        local_ref="M2",
        depends_on_candidate_ids=["S-2"],
    )
    p1_before, _ = _local_completeness_projection(
        pack=p1,
        primary_packs=[p1, p2],
        artifacts=_artifacts(),
        ctx=_ctx(),
        candidates=[_candidate("C-1", "P1", "EV-1"), sample, measurement],
        issues=[],
        table_rows=[],
    )
    p2_before, _ = _local_completeness_projection(
        pack=p2,
        primary_packs=[p1, p2],
        artifacts=_artifacts(),
        ctx=_ctx(),
        candidates=[_candidate("C-1", "P1", "EV-1"), sample, measurement],
        issues=[],
        table_rows=[],
    )
    changed_sample = sample.model_copy(
        update={
            "raw_payload": {
                **sample.raw_payload,
                "sample_code_raw": "S2-corrected",
            }
        }
    )
    p1_after, _ = _local_completeness_projection(
        pack=p1,
        primary_packs=[p1, p2],
        artifacts=_artifacts(),
        ctx=_ctx(),
        candidates=[_candidate("C-1", "P1", "EV-1"), changed_sample, measurement],
        issues=[],
        table_rows=[],
    )
    p2_after, _ = _local_completeness_projection(
        pack=p2,
        primary_packs=[p1, p2],
        artifacts=_artifacts(),
        ctx=_ctx(),
        candidates=[_candidate("C-1", "P1", "EV-1"), changed_sample, measurement],
        issues=[],
        table_rows=[],
    )
    assert _canonical_json_hash(p1_before) == _canonical_json_hash(p1_after)
    assert _canonical_json_hash(p2_before) != _canonical_json_hash(p2_after)


def test_python_coverage_can_skip_provider() -> None:
    reasons = _python_completeness_reasons(
        pack=_pack("P1", "EV-1"),
        pack_processed=True,
        local_candidates=[_candidate("C-1", "P1", "EV-1")],
        local_issues=[],
        table_rows=[],
        tables=[],
    )
    assert reasons == []


@pytest.mark.parametrize(
    ("route_class", "tier", "thinking", "effort"),
    [
        ("clear", ModelTier.FLASH, ThinkingMode.DISABLED, None),
        ("cross_pack", ModelTier.PRO, ThinkingMode.ENABLED, "medium"),
        ("complex", ModelTier.PRO, ThinkingMode.ENABLED, "high"),
    ],
)
def test_completeness_route_levels(
    route_class: str,
    tier: ModelTier,
    thinking: ThinkingMode,
    effort: str | None,
) -> None:
    executor = create_routed_executor(Settings(project_root=Path.cwd()))
    decision = executor.router.route(
        TaskContext(
            task_type=TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT,
            complexity=(
                TaskComplexity.SIMPLE
                if route_class == "clear"
                else TaskComplexity.COMPLEX
            ),
            risk_level=RiskLevel.LOW,
            metadata={"audit_route_class": route_class},
        )
    )
    assert decision.model_tier == tier
    assert decision.thinking_mode == thinking
    assert decision.reasoning_effort == effort


def test_canonical_evidence_collapses_14_ids_to_two_representatives() -> None:
    anchors = []
    for index in range(14):
        anchors.append(
            EvidenceAnchor(
                evidence_id=f"E-{index:02d}",
                document_id="DOC-1",
                source_quote="method A" if index < 7 else "method B",
                evidence_method="test",
            )
        )
    package = DocumentPackage(
        package_id="PKG-1",
        root_dir=".",
        document=Document(
            document_id="DOC-1",
            filename="x.pdf",
                source_path="x.pdf",
                sha256="a" * 64,
                page_count=1,
                language="zh",
                document_type="thesis",
        ),
        evidence_anchors=anchors,
    )
    representatives, aliases = canonicalize_evidence_ids(
        package, [f"E-{index:02d}" for index in range(14)]
    )
    assert len(representatives) == 2
    assert sum(len(values) for values in aliases.values()) == 12


def test_review_dependency_hash_marks_stale_package(tmp_path: Path) -> None:
    package = tmp_path / "package.json"
    report = tmp_path / "report.json"
    package.write_text('{"version":1}', encoding="utf-8")
    report.write_text(
        json.dumps({"dependency_hash": llm_review_dependency_hash(package)}),
        encoding="utf-8",
    )
    assert llm_review_artifacts_stale(
        stage3c_package_path=package, report_path=report
    ) is False
    package.write_text('{"version":2}', encoding="utf-8")
    assert llm_review_artifacts_stale(
        stage3c_package_path=package, report_path=report
    ) is True


def test_stale_stage3a_marks_all_downstream_artifacts_stale(
    tmp_path: Path,
) -> None:
    settings = Settings(project_root=tmp_path)
    service = Stage4B1PipelineService(settings)
    output = service.output_dir("DOC-STALE")
    output.mkdir(parents=True)
    status = service._dependency_status("DOC-STALE", output)
    assert status["status"] == "stale"
    assert all(status["stale_artifacts"].values())


def test_concurrent_same_document_run_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "run.lock"
    with RunLock(path, "first"), pytest.raises(RunAlreadyActiveError):
        RunLock(path, "second").__enter__()


def test_budget_plan_never_resets_cumulative_usage() -> None:
    current = {
        "provider_calls": 292,
        "input_tokens": 4_593_015,
        "output_tokens": 1_533_457,
        "cache_hits": 170,
    }
    plan = build_dynamic_budget_plan(
        current,
        {"provider_calls": 0, "input_tokens": 0, "output_tokens": 0},
    )
    assert plan["proposed_limits"]["provider_calls"] == 297
    assert plan["status"] == "budget_plan_exceeded"
    assert plan["hard_limits"] == THESIS_HARD_LIMITS


def test_document_budget_approval_is_scoped_and_hash_bound(
    tmp_path: Path,
) -> None:
    stage3a = tmp_path / "stage3a"
    output = tmp_path / "stage4b1"
    stage3a.mkdir()
    output.mkdir()
    plan = stage3a / "stage3a_completeness_audit_plan.json"
    validation = stage3a / "stage3a_checkpoint_revalidation.json"
    plan.write_text('{"version":"v3"}', encoding="utf-8")
    validation.write_text('{"candidate_count":626}', encoding="utf-8")
    approval = {
        "document_id": "THS-EF260825E03E",
        "approval_status": "approved",
        "effective_scope": "stage4b1_recovery",
        "previous_absolute_call_cap": 200,
        "approved_cumulative_cap": {
            "provider_calls": 370,
            "input_tokens": 5_500_000,
            "output_tokens": 2_250_000,
        },
        "absolute_token_ceiling": {
            "input_tokens": 7_000_000,
            "output_tokens": 2_500_000,
        },
        "current_spent_at_approval": {"provider_calls": 292},
        "approved_incremental_allowance": {"provider_calls": 78},
        "approved_semantic_audit_units": 56,
        "local_v3_audit_plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
        "checkpoint_revalidation_sha256": hashlib.sha256(
            validation.read_bytes()
        ).hexdigest(),
        "budget_version": DOCUMENT_BUDGET_APPROVAL_VERSION,
        "configuration_version": "ths-local-v3-recovery-v1",
    }
    (output / "budget_approval.json").write_text(
        json.dumps(approval), encoding="utf-8"
    )
    loaded = _load_document_budget_approval(
        document_id="THS-EF260825E03E",
        output_dir=output,
        stage3a_dir=stage3a,
    )
    assert loaded is not None
    assert loaded["approved_cumulative_cap"]["provider_calls"] == 370
    assert (
        _load_document_budget_approval(
            document_id="ANOTHER-THESIS",
            output_dir=output,
            stage3a_dir=stage3a,
        )
        is None
    )
    plan.write_text('{"version":"changed"}', encoding="utf-8")
    assert (
        _load_document_budget_approval(
            document_id="THS-EF260825E03E",
            output_dir=output,
            stage3a_dir=stage3a,
        )
        is None
    )


def test_budget_approval_hash_changes_stage3a_checkpoint_fingerprint(
    tmp_path: Path,
) -> None:
    service = Stage3APipelineService(Settings(project_root=Path.cwd()))
    metadata = Stage3AArtifactMetadata(
        document_id="DOC-1",
        source_hash="source",
        stage2_artifact_version="stage2",
        prompt_versions={},
        routing_policy_version="ds-routing-v1.4",
        provider_provenance="deepseek",
    )
    without = service._fingerprint(
        "DOC-1", "source", metadata, tmp_path
    )
    with_approval = service._fingerprint(
        "DOC-1",
        "source",
        metadata,
        tmp_path,
        budget_approval_hash="approval-sha",
    )
    assert without != with_approval


def test_stage3a_only_budget_revision_preserves_prior_and_binds_runtime_plan(
    tmp_path: Path,
) -> None:
    stage3a = tmp_path / "stage3a"
    output = tmp_path / "stage4b1"
    stage3a.mkdir()
    output.mkdir()
    runtime_plan = stage3a / "stage3a_completeness_audit_runtime_replan.json"
    validation = stage3a / "stage3a_checkpoint_revalidation.json"
    runtime_plan.write_text('{"units":[]}', encoding="utf-8")
    validation.write_text('{"candidate_count":626}', encoding="utf-8")
    previous = output / "budget_approval.json"
    previous.write_text('{"revision":1}', encoding="utf-8")
    revision = {
        "document_id": "THS-EF260825E03E",
        "approval_status": "approved",
        "effective_scope": "stage3a_completion_only",
        "budget_version": DOCUMENT_BUDGET_APPROVAL_REVISION_2_VERSION,
        "previous_cumulative_limit": {"provider_calls": 370},
        "approved_cumulative_cap": {
            "provider_calls": 400,
            "input_tokens": 5_800_000,
            "output_tokens": 2_000_000,
        },
        "absolute_token_ceiling": {
            "input_tokens": 7_000_000,
            "output_tokens": 2_500_000,
        },
        "current_spent_at_approval": {
            "provider_calls": 359,
            "input_tokens": 5_223_467,
            "output_tokens": 1_619_653,
        },
        "approved_incremental_allowance": {
            "provider_calls": 41,
            "input_tokens": 576_533,
            "output_tokens": 380_347,
        },
        "approved_semantic_audit_units": 94,
        "remaining_python_covered_units": 10,
        "remaining_provider_units": 27,
        "repair_reserve_calls": 14,
        "runtime_exact_plan_sha256": hashlib.sha256(
            runtime_plan.read_bytes()
        ).hexdigest(),
        "checkpoint_revalidation_sha256": hashlib.sha256(
            validation.read_bytes()
        ).hexdigest(),
        "supersedes": {
            "artifact_sha256": hashlib.sha256(previous.read_bytes()).hexdigest()
        },
    }
    revision_path = output / DOCUMENT_BUDGET_APPROVAL_REVISION_2_FILENAME
    revision_path.write_text(json.dumps(revision), encoding="utf-8")

    loaded = _load_document_budget_approval(
        document_id="THS-EF260825E03E",
        output_dir=output,
        stage3a_dir=stage3a,
    )
    assert loaded is not None
    assert loaded["effective_scope"] == "stage3a_completion_only"
    assert loaded["remaining_provider_units"] == 27
    assert previous.read_text(encoding="utf-8") == '{"revision":1}'

    runtime_plan.write_text('{"units":[{"changed":true}]}', encoding="utf-8")
    assert (
        _load_document_budget_approval(
            document_id="THS-EF260825E03E",
            output_dir=output,
            stage3a_dir=stage3a,
        )
        is None
    )


def test_local_projection_v2_approval_is_strict_and_hash_bound(
    tmp_path: Path,
) -> None:
    stage3a = tmp_path / "stage3a"
    output = tmp_path / "stage4b1"
    stage3a.mkdir()
    output.mkdir()
    proposal = stage3a / "stage3a_completeness_audit_replan_proposal.json"
    validation = stage3a / "stage3a_checkpoint_revalidation.json"
    progress = stage3a / "stage3a_completeness_audit_progress.json"
    routing = stage3a.parent / "routing_usage.csv"
    ledger = output / "billable_budget_ledger.json"
    previous = output / DOCUMENT_BUDGET_APPROVAL_REVISION_2_FILENAME
    for path, content in (
        (proposal, '{"version":"local-projection-v2"}'),
        (validation, '{"candidate_count":626}'),
        (progress, '{"completed_units":152}'),
        (routing, "route\n"),
        (ledger, '{"provider_calls":386}'),
        (previous, '{"revision":2}'),
    ):
        path.write_text(content, encoding="utf-8")
    allowed = [
        "AUDIT-CTX-911C7A89B84CFD8B4E62",
        "AUDIT-CTX-8C1599DD0AFD3020B416",
        "AUDIT-CTX-7DE62241F5E3B205B51C",
    ]
    approval = {
        "document_id": "THS-EF260825E03E",
        "approval_status": "approved",
        "effective_scope": "stage3a_completion_only",
        "budget_version": (
            DOCUMENT_BUDGET_APPROVAL_LOCAL_PROJECTION_V2_VERSION
        ),
        "runtime_plan_artifact": proposal.name,
        "runtime_exact_plan_sha256": hashlib.sha256(
            proposal.read_bytes()
        ).hexdigest(),
        "proposal_sha256": hashlib.sha256(
            proposal.read_bytes()
        ).hexdigest(),
        "checkpoint_revalidation_sha256": hashlib.sha256(
            validation.read_bytes()
        ).hexdigest(),
        "ledger_sha256": hashlib.sha256(ledger.read_bytes()).hexdigest(),
        "routing_usage_sha256": hashlib.sha256(
            routing.read_bytes()
        ).hexdigest(),
        "audit_progress_sha256": hashlib.sha256(
            progress.read_bytes()
        ).hexdigest(),
        "approved_cumulative_cap": {
            "provider_calls": 400,
            "input_tokens": 5_800_000,
            "output_tokens": 2_000_000,
        },
        "absolute_token_ceiling": {
            "input_tokens": 7_000_000,
            "output_tokens": 2_500_000,
        },
        "current_spent_at_approval": {
            "provider_calls": 386,
            "input_tokens": 5_672_879,
            "output_tokens": 1_678_051,
        },
        "approved_semantic_audit_units": 55,
        "remaining_python_covered_units": 100,
        "remaining_provider_units": 3,
        "approved_provider_unit_ids": allowed,
        "strict_one_billable_call_per_unit": True,
        "supersedes": {
            "artifact_sha256": hashlib.sha256(
                previous.read_bytes()
            ).hexdigest()
        },
    }
    approval_path = (
        output / DOCUMENT_BUDGET_APPROVAL_LOCAL_PROJECTION_V2_FILENAME
    )
    approval_path.write_text(json.dumps(approval), encoding="utf-8")

    loaded = _load_document_budget_approval(
        document_id="THS-EF260825E03E",
        output_dir=output,
        stage3a_dir=stage3a,
    )
    assert loaded is not None
    assert loaded["approved_provider_unit_ids"] == allowed

    progress.write_text('{"changed":true}', encoding="utf-8")
    assert (
        _load_document_budget_approval(
            document_id="THS-EF260825E03E",
            output_dir=output,
            stage3a_dir=stage3a,
        )
        is None
    )


def test_completeness_prompt_version_is_local_projection() -> None:
    assert COMPLETENESS_PROMPT_VERSION.endswith("-v3")
    assert _audit_route_class(["relevant_evidence_without_disposition"]) == "clear"
    assert _audit_route_class(["cross_pack_semantics"]) == "cross_pack"
    assert _audit_route_class(["conflicting_source_value"]) == "complex"


def test_canonical_key_uses_table_cell_identity() -> None:
    def anchor(evidence_id: str, cell: str) -> EvidenceAnchor:
        return EvidenceAnchor(
            evidence_id=evidence_id,
            document_id="DOC-1",
            source_quote="same",
            evidence_method="test",
            canonical_locator=CanonicalEvidenceLocator(
                locator_type=EvidenceLocatorType.TABLE_CELL,
                source_table_id="T1",
                source_cell_ids=[cell],
            ),
        )

    package = DocumentPackage(
        package_id="PKG-1",
        root_dir=".",
        document=Document(
            document_id="DOC-1",
            filename="x.pdf",
                source_path="x.pdf",
                sha256="a" * 64,
                page_count=1,
                language="zh",
                document_type="thesis",
        ),
        evidence_anchors=[anchor("E1", "C1"), anchor("E2", "C2")],
    )
    representatives, _ = canonicalize_evidence_ids(package, ["E1", "E2"])
    assert representatives == ["E1", "E2"]
