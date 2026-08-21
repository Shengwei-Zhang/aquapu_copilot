"""Delegated AI-final review authority and native-text gates."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from openpyxl import Workbook

from backend.core.config import Settings
from backend.domain.literature_jobs import LiteratureAIFinalReviewRequest, LiteratureJobBudget
from backend.domain.literature_stage4a import ReviewDecisionRecord, ReviewDecisionValue
from backend.domain.unified_extraction_schemas import (
    HumanReviewState,
    ReviewState,
    canonical_document_package_payload,
)
from backend.services.literature.ai_final_review import (
    LiteratureAIFinalReviewError,
    LiteratureAIFinalReviewService,
    _carryforward_review_scope,
)
from backend.services.literature.release import validate_formal_package
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage4a_import import build_reviewed_package
from tests.unit.test_literature_v2_stage4a import _synthetic_package


def _request() -> LiteratureAIFinalReviewRequest:
    return LiteratureAIFinalReviewRequest(
        confirm_ai_final_review=True,
        budget=LiteratureJobBudget(
            max_billable_calls=10,
            max_input_tokens=100_000,
            max_output_tokens=50_000,
        ),
    )


def test_ai_final_accepts_without_claiming_human_review() -> None:
    package = _synthetic_package()
    decisions = [
        ReviewDecisionRecord(
            decision_id="AIFDEC-1",
            review_row_id="RR-1",
            document_id="DOC-1",
            entity_id="SMP-1",
            entity_type="sample",
            review_decision=ReviewDecisionValue.ACCEPT,
            provenance="ai_final_reviewer",
        ),
        ReviewDecisionRecord(
            decision_id="AIFDEC-2",
            review_row_id="RR-2",
            document_id="DOC-1",
            entity_id="TM-1",
            entity_type="test_method",
            review_decision=ReviewDecisionValue.ACCEPT,
            provenance="ai_final_reviewer",
        ),
        ReviewDecisionRecord(
            decision_id="AIFDEC-3",
            review_row_id="RR-3",
            document_id="DOC-1",
            entity_id="MEAS-1",
            entity_type="measurement",
            review_decision=ReviewDecisionValue.ACCEPT,
            provenance="ai_final_reviewer",
        ),
    ]

    reviewed, _ = build_reviewed_package(package, decisions)

    assert reviewed.samples[0].human_review_status == HumanReviewState.NOT_REVIEWED
    assert reviewed.samples[0].review_state == ReviewState.APPROVED
    assert reviewed.samples[0].review_basis == "ai_final_evidence_bound_v1"
    assert reviewed.test_methods[0].human_review_status == HumanReviewState.NOT_REVIEWED
    assert reviewed.measurements[0].human_review_status == HumanReviewState.NOT_REVIEWED
    assert reviewed.measurements[0].review_state == ReviewState.APPROVED


def test_ai_final_filters_deferred_procedure_sample_assignments() -> None:
    package = _synthetic_package()
    deferred_sample = package.samples[0].model_copy(
        update={
            "sample_id": "SMP-DEFERRED",
            "sample_code": "WBPU-deferred",
            "normalized_sample_code": "wbpu-deferred",
        }
    )
    package.samples.append(deferred_sample)
    package.procedures[0].sample_ids = ["SMP-1", "SMP-DEFERRED"]
    package.procedures[0].steps[0].applies_to_sample_ids = []
    decisions = [
        ReviewDecisionRecord(
            decision_id="AIFDEC-SAMPLE",
            review_row_id="RR-SAMPLE",
            document_id="DOC-1",
            entity_id="SMP-1",
            entity_type="sample",
            review_decision=ReviewDecisionValue.ACCEPT,
            provenance="ai_final_reviewer",
        ),
        ReviewDecisionRecord(
            decision_id="AIFDEC-STEP",
            review_row_id="RR-STEP",
            document_id="DOC-1",
            entity_id="STEP-1",
            entity_type="procedure_step",
            review_decision=ReviewDecisionValue.ACCEPT,
            provenance="ai_final_reviewer",
        ),
    ]

    reviewed, _ = build_reviewed_package(package, decisions)

    assert reviewed.procedures[0].sample_ids == ["SMP-1"]
    assert validate_formal_package(canonical_document_package_payload(reviewed))["valid"]


def test_ai_final_rejects_scanned_source_before_provider(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        aquapu_allow_real_api=True,
        deepseek_api_key="test-key",
    )
    job = SimpleNamespace(native_text=False, ocr_blocking_page_count=2)

    with pytest.raises(LiteratureAIFinalReviewError, match="OCR-required scans"):
        LiteratureAIFinalReviewService(settings).execute(job=job, request=_request())


def test_ai_final_refuses_concurrent_document_review(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        literature_v2_stage4b_root=tmp_path / "stage4b",
        aquapu_allow_real_api=True,
        deepseek_api_key="test-key",
    )
    job = SimpleNamespace(
        document_id="LIT-LOCKED",
        native_text=True,
        ocr_blocking_page_count=0,
    )
    lock = settings.literature_v2_stage4b_root / "real" / job.document_id / "run.lock"
    with RunLock(lock, "test-holder"), pytest.raises(
        LiteratureAIFinalReviewError, match="already active"
    ):
        LiteratureAIFinalReviewService(settings).execute(job=job, request=_request())


def test_ai_final_carries_forward_streamed_unresolved_rows(tmp_path: Path) -> None:
    workbook_path = tmp_path / "review.xlsx"
    workbook = Workbook(write_only=True)
    sheet = workbook.create_sheet("Unresolved_Quarantined")
    sheet.append(["review_row_id", "entity_id", "entity_type"])
    sheet.append(["RR-U1", "CAND-U1", "measurement"])
    sheet.append(["RR-U2", "CAND-U2", "formulation_fact"])
    workbook.save(workbook_path)

    rows = _carryforward_review_scope(workbook_path)

    assert [item["review_row_id"] for item in rows] == ["RR-U1", "RR-U2"]
    assert all(item["promoted"] is False for item in rows)
