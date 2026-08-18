"""Immutable local-projection-v3 completeness contracts."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.domain.literature_stage3a import (
    CandidateDisposition,
    CandidateSourceScope,
    CandidateType,
    CandidateValidationStatus,
    ExtractionCandidate,
    ExtractionIssue,
    IssueCode,
)
from backend.domain.literature_v2 import (
    CandidateContextPack,
    ChunkCategory,
    ContextPackScope,
)
from backend.services.literature.stage3a_completeness_v3 import (
    CompletenessV3Error,
    ImmutableAuditSnapshot,
    _canonical_jsonl_bytes,
    _validate_saved_result,
    _write_once,
    record_audit_result,
    write_repair_wave_proposal,
)
from backend.services.literature.stage3a_pipeline import (
    COMPLETENESS_AUDIT_POLICY_VERSION,
    COMPLETENESS_PROMPT_VERSION,
    _canonical_json_hash,
    _local_completeness_projection,
)
from backend.services.literature.stage3a_validation import (
    EvidenceRecord,
    ValidationContext,
)


def _pack(pack_id: str, evidence_id: str) -> CandidateContextPack:
    return CandidateContextPack(
        context_pack_id=pack_id,
        document_id="DOC-V3",
        chunk_ids=[f"CH-{pack_id}"],
        categories=[ChunkCategory.FORMULATION],
        token_estimate=100,
        context_scope=ContextPackScope.PRIMARY,
        canonical_semantic_identity=pack_id,
        evidence_ids=[evidence_id],
    )


def _ctx() -> ValidationContext:
    return ValidationContext(
        document_id="DOC-V3",
        evidence={
            "EV-1": EvidenceRecord(
                evidence_id="EV-1",
                document_id="DOC-V3",
                text="S1",
                context_pack_ids={"P1"},
            ),
            "EV-2": EvidenceRecord(
                evidence_id="EV-2",
                document_id="DOC-V3",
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


def _candidate(
    candidate_id: str,
    *,
    pack_id: str = "P1",
    evidence_id: str = "EV-1",
    status: CandidateValidationStatus = (
        CandidateValidationStatus.QUARANTINED
    ),
    depends_on: list[str] | None = None,
) -> ExtractionCandidate:
    return ExtractionCandidate(
        candidate_id=candidate_id,
        candidate_type=CandidateType.SAMPLE_MENTION,
        document_id="DOC-V3",
        context_pack_id=pack_id,
        origin_context_pack_id=pack_id,
        supporting_context_pack_ids=[pack_id],
        extraction_batch_id="B-1",
        raw_payload={
            "local_ref": candidate_id,
            "sample_code_raw": "S1",
            "creation_basis": "exact_sample_code",
            "evidence_ids": [evidence_id],
            "reason": "base extractor payload",
        },
        evidence_ids=[evidence_id],
        source_scope=CandidateSourceScope.PRIMARY,
        validation_status=status,
        issue_codes=[IssueCode.CROSS_PACK_RESOLUTION_REQUIRED],
        disposition=CandidateDisposition.EVIDENCE_VALID_BUT_UNRESOLVED,
        prompt_version="literature-pu-sample-formulation-extraction-v2",
        routing_policy_version="ds-routing-v1.4",
        local_ref=candidate_id,
        depends_on_candidate_ids=depends_on or [],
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


def _projection(
    candidate: ExtractionCandidate,
    *,
    issues: list[ExtractionIssue] | None = None,
) -> dict[str, object]:
    pack = _pack(candidate.context_pack_id, candidate.evidence_ids[0])
    payload, _ = _local_completeness_projection(
        pack=pack,
        primary_packs=[pack],
        artifacts=_artifacts(),
        ctx=_ctx(),
        candidates=[candidate],
        issues=issues or [],
        table_rows=[],
        pack_coverage_rows=[
            {
                "context_pack_id": pack.context_pack_id,
                "processed": True,
            }
        ],
    )
    return payload


def test_disposition_never_enters_v3_projection() -> None:
    candidate = _candidate("C-1")
    before = _projection(candidate)
    after = _projection(
        candidate.model_copy(
            update={
                "disposition": (
                    CandidateDisposition.HALLUCINATED_OR_EVIDENCE_INVALID
                )
            }
        )
    )
    assert before == after
    assert "disposition" not in before["local_candidates"][0]  # type: ignore[index]
    assert before["local_candidates"][0]["base_validation_status"] == (  # type: ignore[index]
        "quarantined"
    )


def test_completeness_issue_excluded_but_base_issue_retained() -> None:
    candidate = _candidate("C-1")
    base = ExtractionIssue(
        issue_id="ISS-BASE",
        document_id="DOC-V3",
        issue_code=IssueCode.LOCAL_REF_UNRESOLVED,
        message="base issue",
        candidate_id="C-1",
        context_pack_id="P1",
        evidence_ids=["EV-1"],
    )
    audit = ExtractionIssue(
        issue_id="ISS-AUDIT",
        document_id="DOC-V3",
        issue_code=IssueCode.COVERAGE_GAP,
        message="derived audit issue",
        candidate_id="C-1",
        context_pack_id="P1",
        evidence_ids=["EV-1"],
        details={"origin": "stage3a_completeness_audit"},
    )
    base_only = _projection(candidate, issues=[base])
    with_audit = _projection(candidate, issues=[base, audit])
    without_base = _projection(candidate)
    assert base_only == with_audit
    assert base_only != without_base
    assert [
        row["issue_id"] for row in base_only["local_issues"]  # type: ignore[index]
    ] == ["ISS-BASE"]


def test_base_evidence_status_and_dependency_mutations_change_projection() -> None:
    candidate = _candidate("C-1")
    baseline = _canonical_json_hash(_projection(candidate))
    changed_evidence = candidate.model_copy(
        update={
            "evidence_ids": ["EV-2"],
            "context_pack_id": "P2",
            "origin_context_pack_id": "P2",
            "supporting_context_pack_ids": ["P2"],
        }
    )
    changed_status = candidate.model_copy(
        update={"validation_status": CandidateValidationStatus.CONFLICT}
    )
    changed_dependency = candidate.model_copy(
        update={"depends_on_candidate_ids": ["C-DEP"]}
    )
    assert _canonical_json_hash(_projection(changed_evidence)) != baseline
    assert _canonical_json_hash(_projection(changed_status)) != baseline
    assert _canonical_json_hash(_projection(changed_dependency)) != baseline


def test_snapshot_is_immutable_and_returns_only_copies() -> None:
    rows = [{"audit_unit_id": "AUDIT-P1", "value": {"base": 1}}]
    data = _canonical_jsonl_bytes(rows)
    snapshot = ImmutableAuditSnapshot(
        canonical_jsonl=data,
        sha256=hashlib.sha256(data).hexdigest(),
        unit_ids=("AUDIT-P1",),
    )
    copy = snapshot.rows()
    copy[0]["value"]["base"] = 2
    assert snapshot.rows()[0]["value"]["base"] == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        snapshot.sha256 = "changed"  # type: ignore[misc]


def test_audit_result_is_separate_and_does_not_change_other_unit(
    tmp_path: Path,
) -> None:
    p1 = _projection(_candidate("C-1"))
    other = _candidate(
        "C-2",
        pack_id="P2",
        evidence_id="EV-2",
    )
    p2_before = _projection(other)
    snapshot_sha = _canonical_json_hash([p1, p2_before])
    record_audit_result(
        output_dir=tmp_path,
        snapshot_sha256=snapshot_sha,
        audit_unit_id="AUDIT-P1",
        dependency_hash=_canonical_json_hash(p1),
        response={"misses": [], "notes": ["A result"]},
    )
    p2_after = _projection(other)
    assert _canonical_json_hash(p2_before) == _canonical_json_hash(
        p2_after
    )
    assert not (tmp_path / "extraction_candidates.jsonl").exists()


def test_repair_creates_new_wave_without_mutating_parent(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "stage3a_completeness_audit_v3_proposal.json"
    parent.write_text('{"immutable":true}\n', encoding="utf-8")
    before = parent.read_bytes()
    repair_path = write_repair_wave_proposal(
        output_dir=tmp_path,
        parent_proposal_sha256=hashlib.sha256(before).hexdigest(),
        proposed_repairs=[{"evidence_id": "EV-1"}],
    )
    assert repair_path != parent
    assert parent.read_bytes() == before


def test_write_once_refuses_overwrite_and_writes_mismatch(
    tmp_path: Path,
) -> None:
    path = tmp_path / "proposal.json"
    assert _write_once(path, b'{"v":1}\n', mismatch_kind="mismatch")
    assert not _write_once(
        path, b'{"v":1}\n', mismatch_kind="mismatch"
    )
    with pytest.raises(CompletenessV3Error, match="write-once"):
        _write_once(path, b'{"v":2}\n', mismatch_kind="mismatch")
    assert path.read_bytes() == b'{"v":1}\n'
    assert list(tmp_path.glob("proposal_mismatch_*.json"))
    assert list(tmp_path.glob("proposal_replan_*.json"))


def test_three_zero_call_replans_are_byte_stable(tmp_path: Path) -> None:
    snapshot_bytes = _canonical_jsonl_bytes(
        [{"audit_unit_id": "AUDIT-P1", "base": {"value": 1}}]
    )
    proposal_bytes = (
        b'{"plan_version":"local-projection-v3","provider_calls":0}\n'
    )
    snapshot_path = tmp_path / "stage3a_audit_input_snapshot.jsonl"
    proposal_path = (
        tmp_path / "stage3a_completeness_audit_v3_proposal.json"
    )
    observed: list[tuple[str, str]] = []
    for _ in range(3):
        _write_once(
            snapshot_path,
            snapshot_bytes,
            mismatch_kind="mismatch",
        )
        _write_once(
            proposal_path,
            proposal_bytes,
            mismatch_kind="mismatch",
        )
        observed.append(
            (
                hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
                hashlib.sha256(proposal_path.read_bytes()).hexdigest(),
            )
        )
    assert observed[0] == observed[1] == observed[2]


def test_historical_result_requires_canonical_request_and_whitelist() -> None:
    payload = _projection(_candidate("C-1"))
    policy = SimpleNamespace(
        version="ds-routing-v1.4",
        flash_model="deepseek-v4-flash",
        pro_model="deepseek-v4-pro",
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
        "dependency_hash": payload["migration_contract"][  # type: ignore[index]
            "source_v1_dependency_hash"
        ],
        "prompt_version": COMPLETENESS_PROMPT_VERSION,
        "schema_version": "literature-stage3a-v1.1",
        "routing_policy_version": "ds-routing-v1.4",
        "audit_policy_version": "local-projection-v1",
        "route_class": "cross_pack",
        "model_name": "deepseek-v4-pro",
        "thinking_mode": "enabled",
        "reasoning_effort": "medium",
    }
    result = _validate_saved_result(
        saved=saved,
        payload=payload,
        route_class="cross_pack",
        routing_policy=policy,
    )
    assert result["status"] == "reusable"
    saved["dependency_hash"] = "different"
    result = _validate_saved_result(
        saved=saved,
        payload=payload,
        route_class="cross_pack",
        routing_policy=policy,
    )
    assert result["status"] == "cache_incompatible"
    assert "canonical_request_payload_changed" in result["reasons"]


def test_52_historical_results_are_each_migration_validated() -> None:
    payload = _projection(_candidate("C-1"))
    policy = SimpleNamespace(
        version="ds-routing-v1.4",
        flash_model="deepseek-v4-flash",
        pro_model="deepseek-v4-pro",
    )
    validated = []
    for index in range(52):
        response = {
            "misses": [],
            "notes": [f"historical-{index}"],
        }
        saved = {
            "status": "provider_completed",
            "response": response,
            "dependency_hash": payload["migration_contract"][  # type: ignore[index]
                "source_v1_dependency_hash"
            ],
            "prompt_version": COMPLETENESS_PROMPT_VERSION,
            "schema_version": "literature-stage3a-v1.1",
            "routing_policy_version": "ds-routing-v1.4",
            "audit_policy_version": "local-projection-v1",
            "route_class": "cross_pack",
            "model_name": "deepseek-v4-pro",
            "thinking_mode": "enabled",
            "reasoning_effort": "medium",
        }
        validated.append(
            _validate_saved_result(
                saved=saved,
                payload=payload,
                route_class="cross_pack",
                routing_policy=policy,
            )
        )
    assert len(validated) == 52
    assert all(row["status"] == "reusable" for row in validated)
    assert all(row["migrated_request_hash"] for row in validated)
    assert len(
        {row["migrated_response_hash"] for row in validated}
    ) == 52


def test_projection_version_is_v3() -> None:
    assert COMPLETENESS_AUDIT_POLICY_VERSION == "local-projection-v3"
