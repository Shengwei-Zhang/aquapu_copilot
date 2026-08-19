"""Stage 4B-1 native-text pilot and evidence-bound review tests (provider_calls=0)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from openpyxl import Workbook, load_workbook

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    LITERATURE_V2_STAGE3A_ARTIFACT_VERSION,
    CandidateDisposition,
    CandidateSourceScope,
    CandidateType,
    CandidateValidationStatus,
    ExtractionCandidate,
)
from backend.domain.literature_stage3b import SampleRelationEdge, SampleRelationType
from backend.domain.literature_stage4a import LLM_SUGGESTION_COLUMNS
from backend.domain.literature_stage4b1 import (
    LLMReviewSuggestion,
    LLMSuggestionStatus,
)
from backend.domain.literature_v2 import PageQualityConfig
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION
from backend.domain.unified_extraction_schemas import (
    PU_SEMANTIC_SCHEMA_VERSION,
    CanonicalEvidenceLocator,
    Document,
    DocumentPackage,
    EvidenceAnchor,
    EvidenceLocatorType,
    FormulationFact,
    Sample,
)
from backend.llm.routing.task_types import TaskType
from backend.services.literature.stage3a_pipeline import (
    _dedupe_and_conflict,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3b_validation import validate_relation_graph
from backend.services.literature.stage4b1_llm_review import (
    EvidenceBoundReviewItem,
    _suggestion_from_model_item,
    deterministic_suggestion_for_row,
    generate_llm_review_artifacts,
    validate_suggestion,
)
from backend.services.literature.stage4b1_pipeline import (
    BASELINE_DOC,
    Stage4B1PipelineService,
)
from backend.services.literature.stage4b1_preflight import run_native_text_preflight
from backend.services.literature.stage4b1_rules import (
    claims_must_not_enter_primary_facts,
    detect_inheritance_phrase,
    human_review_sampling_plan,
    sample_code_namespace,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _anchor(evidence_id: str = "EVD-1", quote: str = "实施例1 PTMG 100g") -> EvidenceAnchor:
    return EvidenceAnchor(
        evidence_id=evidence_id,
        document_id="DOC-1",
        pdf_page_index=1,
        source_quote=quote,
        evidence_method="test",
        canonical_locator=CanonicalEvidenceLocator(
            locator_type=EvidenceLocatorType.LOGICAL_LINE,
            pdf_page_index=1,
            line_start=1,
            line_end=1,
        ),
    )


def _package() -> DocumentPackage:
    return DocumentPackage(
        package_id="PKG-1",
        root_dir=".",
        document=Document(
            document_id="DOC-1",
            filename="x.pdf",
            source_path="x.pdf",
            sha256="a" * 64,
            language="zh",
            document_type="patent",
            page_count=2,
        ),
        evidence_anchors=[_anchor()],
        samples=[
            Sample(
                sample_id="SMP-1",
                document_id="DOC-1",
                sample_code="实施例1",
                normalized_sample_code="实施例1",
                creation_basis="exact_sample_code",
                identity_evidence_ids=["EVD-1"],
                evidence=[_anchor()],
                schema_version=PU_SEMANTIC_SCHEMA_VERSION,
                field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
            )
        ],
        formulation_facts=[
            FormulationFact(
                fact_id="FF-1",
                document_id="DOC-1",
                sample_id="SMP-1",
                material_name_raw="PTMG",
                canonical_field_code="formulation.polyol",
                raw_value=100,
                raw_unit="g",
                evidence_ids=["EVD-1"],
                schema_version=PU_SEMANTIC_SCHEMA_VERSION,
                field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
            )
        ],
    )


def test_native_text_preflight_rejects_empty_critical_pages(tmp_path: Path) -> None:
    # Minimal PDF with essentially no extractable body text → unsupported, 0 calls.
    import pymupdf

    pdf = tmp_path / "empty.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "封面")
    doc.new_page()  # blank critical page
    doc.save(pdf)
    doc.close()
    report = run_native_text_preflight(
        document_id="DOC-EMPTY",
        pdf_path=pdf,
        quality_config=PageQualityConfig(minimum_native_characters=40),
    )
    assert report.status.value == "unsupported_for_current_pilot"
    assert report.provider_calls == 0
    assert report.ocr_required is False


def test_claims_isolation_and_inheritance_helpers() -> None:
    assert claims_must_not_enter_primary_facts(
        source_scope="primary",
        section_text="权利要求1：一种组合物，包含A 10-50份",
        entity_type="formulation_fact",
    )
    assert not claims_must_not_enter_primary_facts(
        source_scope="primary",
        section_text="实施例1：PTMG 100g",
        entity_type="formulation_fact",
    )
    assert detect_inheritance_phrase("其余同实施例1，不同的是加入催化剂0.1g")
    assert sample_code_namespace("S1", "第3章") != sample_code_namespace("S1", "第4章")


def test_patent_inheritance_cycle_and_dangling_rejected() -> None:
    a = Sample(
        sample_id="SMP-A",
        document_id="DOC-1",
        sample_code="实施例1",
        normalized_sample_code="实施例1",
        creation_basis="exact_sample_code",
        identity_evidence_ids=["EVD-1"],
        evidence=[_anchor()],
        schema_version=PU_SEMANTIC_SCHEMA_VERSION,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )
    b = Sample(
        sample_id="SMP-B",
        document_id="DOC-1",
        sample_code="实施例2",
        normalized_sample_code="实施例2",
        creation_basis="exact_sample_code",
        identity_evidence_ids=["EVD-1"],
        evidence=[_anchor()],
        schema_version=PU_SEMANTIC_SCHEMA_VERSION,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )
    cycle = [
        SampleRelationEdge(
            relation_id="REL-AB",
            document_id="DOC-1",
            source_sample_id="SMP-A",
            target_sample_id="SMP-B",
            relation_type=SampleRelationType.MODIFIED_FROM,
            evidence_ids=["EVD-1"],
        ),
        SampleRelationEdge(
            relation_id="REL-BA",
            document_id="DOC-1",
            source_sample_id="SMP-B",
            target_sample_id="SMP-A",
            relation_type=SampleRelationType.PREPARED_SIMILARLY_TO,
            evidence_ids=["EVD-1"],
        ),
    ]
    issues = validate_relation_graph(document_id="DOC-1", samples=[a, b], relations=cycle)
    assert any(issue.issue_code.value == "inheritance_cycle" for issue in issues)
    dangling = SampleRelationEdge(
        relation_id="REL-D",
        document_id="DOC-1",
        source_sample_id="SMP-A",
        target_sample_id="SMP-MISSING",
        relation_type=SampleRelationType.MODIFIED_FROM,
        evidence_ids=["EVD-1"],
    )
    issues2 = validate_relation_graph(
        document_id="DOC-1", samples=[a], relations=[dangling]
    )
    assert any(issue.issue_code.value == "dangling_sample_id" for issue in issues2)


def test_thesis_sample_code_namespace_not_auto_merged() -> None:
    left = sample_code_namespace("WBPU-1", "chapter3")
    right = sample_code_namespace("WBPU-1", "chapter4")
    assert left != right


def test_secondary_review_literature_not_source_fact() -> None:
    assert claims_must_not_enter_primary_facts(
        source_scope="primary",
        section_text="文献综述：前人报道剥离强度 5 N/mm",
        entity_type="measurement",
    )
    assert claims_must_not_enter_primary_facts(
        source_scope="primary",
        section_text="参考文献 [12] tensile strength 32 MPa",
        entity_type="measurement",
    )


def test_same_id_different_payload_rejected_by_validator(tmp_path: Path) -> None:
    shared = "CAND-MEAS-SAME"
    rows = [
        ExtractionCandidate(
            candidate_id=shared,
            candidate_type=CandidateType.MEASUREMENT,
            document_id="DOC-1",
            context_pack_id="CTX-1",
            extraction_batch_id="B1",
            raw_payload={"local_ref": "A", "raw_value": 1},
            evidence_ids=["EVD-1"],
            source_scope=CandidateSourceScope.PRIMARY,
            validation_status=CandidateValidationStatus.DROPPED,
            disposition=CandidateDisposition.HALLUCINATED_OR_EVIDENCE_INVALID,
            prompt_version="test",
            routing_policy_version="ds-routing-v1.4",
            local_ref="A",
            artifact_version=LITERATURE_V2_STAGE3A_ARTIFACT_VERSION,
        ),
        ExtractionCandidate(
            candidate_id=shared,
            candidate_type=CandidateType.MEASUREMENT,
            document_id="DOC-1",
            context_pack_id="CTX-1",
            extraction_batch_id="B2",
            raw_payload={"local_ref": "B", "raw_value": 2},
            evidence_ids=["EVD-1"],
            source_scope=CandidateSourceScope.PRIMARY,
            validation_status=CandidateValidationStatus.DROPPED,
            disposition=CandidateDisposition.HALLUCINATED_OR_EVIDENCE_INVALID,
            prompt_version="test",
            routing_policy_version="ds-routing-v1.4",
            local_ref="B",
            artifact_version=LITERATURE_V2_STAGE3A_ARTIFACT_VERSION,
        ),
    ]
    out = _dedupe_and_conflict(rows, [], "DOC-1")
    assert len({item.candidate_id for item in out}) == 2
    stage3a = tmp_path / "stage3a"
    stage3a.mkdir()
    (stage3a / "extraction_candidates.jsonl").write_text(
        "".join(json.dumps(item.model_dump(mode="json")) + "\n" for item in rows),
        encoding="utf-8",
    )
    (stage3a / "extraction_issues.jsonl").write_text("", encoding="utf-8")
    (stage3a / "extraction_coverage.json").write_text(
        json.dumps({"document_id": "DOC-1", "table_row_coverage": []}),
        encoding="utf-8",
    )
    (stage3a / "usage_report.json").write_text(
        json.dumps({"fallback_calls": 0}), encoding="utf-8"
    )
    (stage3a / "stage3a_report.json").write_text(
        json.dumps(
            {
                "document_id": "DOC-1",
                "status": "extracted",
                "artifact_version": LITERATURE_V2_STAGE3A_ARTIFACT_VERSION,
            }
        ),
        encoding="utf-8",
    )
    result = validate_stage3a_artifact_set(stage3a)
    assert result["valid"] is False


def test_llm_suggestion_never_writes_human_decision(tmp_path: Path) -> None:
    package = _package()
    pkg_path = tmp_path / "normalized_document_package.json"
    pkg_path.write_text(
        json.dumps(package.model_dump(mode="json"), ensure_ascii=False),
        encoding="utf-8",
    )
    wb_path = tmp_path / "review_workbook.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Formulation"
    headers = [
        "review_row_id",
        "entity_id",
        "entity_type",
        "raw_value",
        "source_quote",
        "evidence_ids",
        "review_decision",
        "validation_status",
    ]
    for idx, name in enumerate(headers, start=1):
        sheet.cell(1, idx).value = name
    sheet.cell(2, 1).value = "RR-1"
    sheet.cell(2, 2).value = "FF-1"
    sheet.cell(2, 3).value = "formulation_fact"
    sheet.cell(2, 4).value = 100
    sheet.cell(2, 5).value = "实施例1 PTMG 100g"
    sheet.cell(2, 6).value = "EVD-1"
    sheet.cell(2, 7).value = None
    sheet.cell(2, 8).value = "ok"
    workbook.save(wb_path)

    report = generate_llm_review_artifacts(
        document_id="DOC-1",
        workbook_path=wb_path,
        stage3c_package_path=pkg_path,
        output_dir=tmp_path / "out",
        allow_real_llm=False,
    )
    assert report["provider_calls"] == 0
    provisional = json.loads(
        (tmp_path / "out/llm_provisional_document_package.json").read_text()
    )
    assert provisional["document_package"]["document"]["document_id"] == "DOC-1"
    assert len(provisional["llm_review_suggestions"]) == 1
    assert report["never_wrote_human_review_decision"] is True
    from openpyxl import load_workbook

    loaded = load_workbook(wb_path)
    sheet = loaded["Formulation"]
    headers = {cell.value: idx for idx, cell in enumerate(sheet[1], start=1)}
    assert sheet.cell(2, headers["review_decision"]).value is None
    assert "llm_suggested_decision" in headers
    assert sheet.cell(2, headers["llm_suggestion_status"]).value in {
        LLMSuggestionStatus.LLM_VALIDATED_PROVISIONAL.value,
        LLMSuggestionStatus.LLM_SUGGESTED.value,
        LLMSuggestionStatus.UNRESOLVED.value,
    }
    for column in LLM_SUGGESTION_COLUMNS:
        assert column in headers

    (tmp_path / "out/llm_review_report.json").write_text(
        json.dumps(
            {
                "provider_calls": 7,
                "input_tokens": 700,
                "output_tokens": 70,
                "cache_hits": 2,
            }
        ),
        encoding="utf-8",
    )
    resumed = generate_llm_review_artifacts(
        document_id="DOC-1",
        workbook_path=wb_path,
        stage3c_package_path=pkg_path,
        output_dir=tmp_path / "out",
        allow_real_llm=False,
    )
    assert resumed["provider_calls"] == 7
    assert resumed["input_tokens"] == 700
    assert resumed["output_tokens"] == 70
    assert resumed["current_run_provider_calls"] == 0


def test_validate_suggestion_rejects_unknown_evidence() -> None:
    package = _package()
    row = {
        "entity_id": "FF-1",
        "entity_type": "formulation_fact",
        "source_quote": "实施例1 PTMG 100g",
        "evidence_ids": "EVD-1",
        "raw_value": 100,
    }
    bad = LLMReviewSuggestion(
        suggestion_id="S1",
        document_id="DOC-1",
        review_row_id="RR-1",
        entity_id="FF-1",
        entity_type="formulation_fact",
        suggested_decision="accept",
        suggested_evidence_ids=["EVD-FAKE"],
        reason="x",
        confidence=0.9,
    )
    out = validate_suggestion(bad, package=package, row=row)
    assert out.suggestion_status == LLMSuggestionStatus.UNRESOLVED
    assert out.suggested_decision == "defer"
    assert "python_rejected_suggestion" in out.risk_flags


def test_validate_suggestion_recovers_existing_entity_evidence_ids() -> None:
    package = _package()
    row = {
        "entity_id": "FF-1",
        "entity_type": "formulation_fact",
        "source_quote": "实施例1 PTMG 100g",
        "evidence_ids": "EVD-1",
        "raw_value": 100,
    }
    suggestion = LLMReviewSuggestion(
        suggestion_id="S-RECOVER",
        document_id="DOC-1",
        review_row_id="RR-1",
        entity_id="FF-1",
        entity_type="formulation_fact",
        suggested_decision="accept",
        suggested_evidence_ids=[],
        reason="quote supports the fact",
        confidence=0.9,
    )
    out = validate_suggestion(suggestion, package=package, row=row)
    assert out.suggested_evidence_ids == ["EVD-1"]
    assert out.suggestion_status == LLMSuggestionStatus.LLM_VALIDATED_PROVISIONAL
    assert "evidence_ids_recovered_from_entity_binding" in out.risk_flags


def test_ambiguous_route_forces_python_owned_high_risk() -> None:
    package = _package()
    row = {
        "review_row_id": "RR-1",
        "entity_id": "FF-1",
        "entity_type": "formulation_fact",
        "source_quote": "实施例1 PTMG 100g",
        "evidence_ids": "EVD-1",
        "raw_value": 100,
    }
    item = EvidenceBoundReviewItem(
        review_row_id="RR-1",
        suggested_decision="accept",
        suggested_evidence_ids=["EVD-1"],
        reason="evidence matches",
        confidence=0.9,
        risk_flags=[],
    )
    out = _suggestion_from_model_item(
        document_id="DOC-1",
        row=row,
        package=package,
        item=item,
        route=TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS.value,
    )
    assert "high_risk" in out.risk_flags
    assert "low_risk" not in out.risk_flags


def test_validate_suggestion_rejects_evidence_not_on_entity() -> None:
    package = _package()
    package.evidence_anchors.append(
        _anchor("EVD-2", quote="无关句子")
    )
    row = {
        "entity_id": "FF-1",
        "entity_type": "formulation_fact",
        "source_quote": "实施例1 PTMG 100g",
        "evidence_ids": "EVD-1",
        "raw_value": 100,
    }
    bad = LLMReviewSuggestion(
        suggestion_id="S2",
        document_id="DOC-1",
        review_row_id="RR-1",
        entity_id="FF-1",
        entity_type="formulation_fact",
        suggested_decision="accept",
        suggested_evidence_ids=["EVD-2"],
        reason="uses other entity evidence",
        confidence=0.8,
    )
    out = validate_suggestion(bad, package=package, row=row)
    assert out.suggested_decision == "defer"
    assert "evidence_not_bound_to_entity" in out.risk_flags


def test_apply_suggestions_never_mutates_human_decision(tmp_path: Path) -> None:
    from openpyxl import Workbook

    from backend.services.literature.stage4b1_llm_review import (
        apply_suggestions_to_workbook,
    )

    wb_path = tmp_path / "wb.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Formulation"
    for idx, name in enumerate(
        ["review_row_id", "review_decision", "reviewer_comment"], start=1
    ):
        sheet.cell(1, idx).value = name
    sheet.cell(2, 1).value = "RR-1"
    sheet.cell(2, 2).value = None
    sheet.cell(2, 3).value = "keep-me"
    workbook.save(wb_path)
    suggestion = LLMReviewSuggestion(
        suggestion_id="S1",
        document_id="DOC-1",
        review_row_id="RR-1",
        entity_id="FF-1",
        entity_type="formulation_fact",
        suggested_decision="accept",
        suggested_evidence_ids=["EVD-1"],
        reason="ok",
        confidence=0.7,
        suggestion_status=LLMSuggestionStatus.LLM_VALIDATED_PROVISIONAL,
    )
    apply_suggestions_to_workbook(wb_path, [suggestion])
    loaded = load_workbook(wb_path)
    sheet = loaded["Formulation"]
    headers = {cell.value: idx for idx, cell in enumerate(sheet[1], start=1)}
    assert sheet.cell(2, headers["review_decision"]).value is None
    assert sheet.cell(2, headers["reviewer_comment"]).value == "keep-me"
    assert sheet.cell(2, headers["llm_suggestion_status"]).value == (
        LLMSuggestionStatus.LLM_VALIDATED_PROVISIONAL.value
    )


def test_empty_entity_sheets_are_valid_noop_review_scope(tmp_path: Path) -> None:
    package = _package()
    pkg_path = tmp_path / "normalized_document_package.json"
    pkg_path.write_text(
        json.dumps(package.model_dump(mode="json"), ensure_ascii=False),
        encoding="utf-8",
    )
    workbook_path = tmp_path / "review_workbook.xlsx"
    workbook = Workbook()
    workbook.active.title = "Samples"
    workbook.create_sheet("Formulation")
    workbook.create_sheet("Test_Methods")
    workbook.save(workbook_path)

    report = generate_llm_review_artifacts(
        document_id="DOC-1",
        workbook_path=workbook_path,
        stage3c_package_path=pkg_path,
        output_dir=tmp_path / "out",
        allow_real_llm=False,
    )

    assert report["provider_calls"] == 0
    assert report["human_review_required_rows"] == 0
    assert (tmp_path / "out/llm_review_suggestions.jsonl").read_text() == ""


def test_human_review_sampling_policy() -> None:
    plan = human_review_sampling_plan(
        [
            {
                "review_row_id": "H1",
                "risk_flags": ["high_risk"],
                "extractor_reviewer_agree": True,
            },
            {
                "review_row_id": "L1",
                "risk_flags": ["low_risk"],
                "extractor_reviewer_agree": True,
            },
            {
                "review_row_id": "D1",
                "risk_flags": ["low_risk"],
                "extractor_reviewer_agree": False,
            },
        ]
    )
    assert "H1" in plan["must_human_review_rows"]
    assert "D1" in plan["must_human_review_rows"]
    assert plan["human_review_required_rows"] >= 2
    assert len(plan["low_risk_sample_rows"]) == plan["low_risk_sample_count"]


def test_human_review_sampling_rate_rounds_up_to_at_least_ten_percent() -> None:
    plan = human_review_sampling_plan(
        [
            {
                "review_row_id": f"L{index}",
                "risk_flags": ["low_risk"],
                "extractor_reviewer_agree": True,
            }
            for index in range(11)
        ]
    )
    assert plan["low_risk_sample_count"] == 2
    assert len(plan["low_risk_sample_rows"]) == 2


@pytest.mark.artifact_data(
    "data/real_data/literature/07_stage3c/documents/real/"
    "LIT-1424950D5CED/normalized_document_package.json"
)
def test_baseline_lit_hashes_readable() -> None:
    settings = Settings(project_root=PROJECT_ROOT)
    service = Stage4B1PipelineService(settings)
    hashes = service.baseline_hashes()
    assert BASELINE_DOC
    # Baseline artifacts must exist for regression gate.
    assert "stage3c" in hashes
    assert len(hashes["stage3c"]) == 64


def test_default_provider_calls_zero_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AQUAPU_ALLOW_REAL_API", raising=False)
    settings = Settings(_env_file=None, project_root=PROJECT_ROOT)
    assert settings.aquapu_allow_real_api is False
    suggestion = deterministic_suggestion_for_row(
        document_id="DOC-1",
        row={
            "review_row_id": "RR-1",
            "entity_id": "FF-1",
            "entity_type": "formulation_fact",
            "raw_value": 100,
            "source_quote": "实施例1 PTMG 100g",
            "evidence_ids": "EVD-1",
            "validation_status": "ok",
        },
        package=_package(),
    )
    assert suggestion.provider_route == "deterministic_local"
