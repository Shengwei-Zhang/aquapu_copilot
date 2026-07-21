from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from backend.domain.unified_extraction_schemas import (
    Document,
    DocumentPackage,
    EvidenceAnchor,
    Measurement,
    ProcedureStep,
    Sample,
    SynthesisProcedure,
    Table,
)
from backend.services.literature.llm_runner import UnifiedStructuredExtractionRunner
from backend.services.literature.unified_linking import (
    normalize_sample_code,
    validate_package,
)
from backend.services.literature.unified_pipeline import _task_invocations
from backend.services.literature.unified_router import classify_sections


def test_sample_requires_explicit_identity() -> None:
    with pytest.raises(ValidationError):
        Sample(
            sample_id="DOC-method",
            document_id="DOC",
            sample_code="test method",
            normalized_sample_code="TESTMETHOD",
            creation_basis="section_title",
        )


def test_table_detects_inconsistent_columns() -> None:
    table = Table(
        table_id="T1",
        document_id="DOC",
        pdf_page_index=0,
        headers=["sample", "value"],
        rows=[["S1"]],
        extraction_method="native",
    )
    assert table.column_count_valid is False


def test_router_excludes_review_and_method_sections() -> None:
    document = Document(
        document_id="LIT-BCAE462C8926",
        filename="paper.pdf",
        source_path="paper.pdf",
        sha256="abc",
        language="en",
        document_type="journal_article",
        page_count=15,
    )
    pages = [{"pdf_page_index": index, "cleaned_text": f"page {index}"} for index in range(15)]
    sections = classify_sections(document, pages)
    eligibility = {item.title: item.author_experiment_eligible for item in sections}
    assert eligibility["Introduction"] is False
    assert eligibility["Characterization"] is False
    assert eligibility["Results and Discussion"] is True


def test_sample_code_normalization_handles_presentation_variants() -> None:
    assert normalize_sample_code(" Sample #PSA–1 ".replace("Sample", "")) == "PSA1"
    assert normalize_sample_code("WPU—06") == "WPU06"


def test_validation_flags_generic_time_mapping() -> None:
    document = Document(
        document_id="DOC",
        filename="doc.pdf",
        source_path="doc.pdf",
        sha256="abc",
        language="en",
        document_type="journal_article",
        page_count=1,
    )
    evidence = EvidenceAnchor(
        document_id="DOC",
        pdf_page_index=0,
        source_quote="reacted for a period",
        evidence_method="text",
    )
    package = DocumentPackage(
        package_id="PKG",
        root_dir=Path("."),
        document=document,
        procedures=[
            SynthesisProcedure(
                procedure_id="P1",
                document_id="DOC",
                name="synthesis",
                steps=[
                    ProcedureStep(
                        step_id="STEP1",
                        procedure_id="P1",
                        sequence=1,
                        action="react",
                        duration_min=30,
                        generic_time_raw="30 min",
                        evidence=evidence,
                    )
                ],
            )
        ],
    )
    assert any(
        item.code == "generic_time_mapped_to_specific_step" for item in validate_package(package)
    )


class _Output(BaseModel):
    value: str


class _Client:
    last_call_metrics = None

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        return "{}"

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[_Output],
    ) -> _Output:
        return response_model(value="ok")


def test_unified_runner_records_cache_and_artifact_hashes(tmp_path: Path) -> None:
    runner = UnifiedStructuredExtractionRunner(
        client=_Client(),
        model_name="configured-model",
        cache_dir=tmp_path / "cache",
        usage_report_path=tmp_path / "usage.csv",
    )
    arguments = {
        "document_id": "DOC",
        "task_type": "audit",
        "prompt_version": "p1",
        "schema_version": "s1",
        "source_pages": [0],
        "artifact_hashes": ["table-hash"],
        "system_prompt": "system",
        "user_prompt": "input",
        "response_model": _Output,
    }
    first = runner.run(**arguments)
    second = runner.run(**arguments)
    assert first.task_record.cache_status == "miss"
    assert second.task_record.cache_status == "hit"
    assert second.value.value == "ok"


def test_measurement_keeps_temperature_scope() -> None:
    evidence = EvidenceAnchor(
        document_id="DOC",
        pdf_page_index=0,
        source_quote="PSA1 11.0",
        table_id="T3",
        evidence_method="table",
    )
    measurement = Measurement(
        measurement_id="M1",
        document_id="DOC",
        sample_id="DOC-PSA1",
        property_name="loop_tack",
        raw_value=11.0,
        raw_unit="N/25 mm",
        temperature_c=25,
        measurement_scope="adhesive_performance",
        evidence=evidence,
    )
    assert measurement.temperature_c == 25
    assert measurement.raw_unit == "N/25 mm"


def test_high_volume_extraction_tasks_are_split_by_table() -> None:
    document = Document(
        document_id="LIT-BCAE462C8926",
        filename="paper.pdf",
        source_path="paper.pdf",
        sha256="abc",
        language="en",
        document_type="journal_article",
        page_count=8,
    )
    package = DocumentPackage(
        package_id="PKG",
        root_dir=Path("."),
        document=document,
        tables=[
            Table(
                table_id=f"LIT-BCAE462C8926-TABLE-{index}",
                document_id=document.document_id,
                pdf_page_index=index,
                headers=["sample_code", "value"],
                rows=[["PSA1", "1"]],
                extraction_method="native",
            )
            for index in (1, 2, 3)
        ],
    )
    formulation = _task_invocations("formulation_extraction", package)
    measurements = _task_invocations("measurement_extraction", package)
    assert len(formulation) == 1
    assert len(measurements) == 2
    assert all(len(table_ids or []) == 1 for table_ids, _ in measurements)
