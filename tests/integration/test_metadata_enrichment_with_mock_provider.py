"""Metadata enrichment remains evidence-first with the mock provider."""

from backend.domain.extraction_schemas import ExtractedField, ExtractionStatus
from backend.llm.mock_client import MockLLMClient
from backend.services.literature.artifacts import CorpusManifestRecord, PageArtifact
from backend.services.literature.llm_runner import StructuredExtractionRunner
from backend.services.literature.metadata_enrichment import (
    MetadataFieldsResponse,
    enrich_metadata,
)


def test_metadata_enrichment_with_mock_provider(tmp_path) -> None:
    missing = ExtractedField.not_found("deepseek_metadata")
    response = MetadataFieldsResponse(
        title=ExtractedField(
            raw_value="AquaPU Study",
            normalized_value="AquaPU Study",
            status=ExtractionStatus.EXTRACTED,
            confidence=0.9,
            source_quote="AquaPU Study",
            page_number=1,
            extraction_method="deepseek_metadata",
        ),
        authors=missing,
        year=missing,
        language=missing,
        document_type=missing,
        journal_or_university=missing,
        doi=missing,
        abstract=missing,
        keywords=missing,
        research_topic=missing,
        polymer_system=missing,
        substrate_types=missing,
        target_properties=missing,
    )
    runner = StructuredExtractionRunner(
        client=MockLLMClient({"MetadataFieldsResponse": response}),
        model_name="mock",
        cache_dir=tmp_path / "cache",
        usage_report_path=tmp_path / "usage.csv",
    )
    record = CorpusManifestRecord(
        document_id="DOC-1",
        sha256="a" * 64,
        filename="paper.pdf",
        relative_path="literature/paper.pdf",
        file_size=10,
        page_count=1,
        text_native=True,
        needs_ocr=False,
        parse_status="parsed",
        parser_used="test",
        parse_quality_score=1,
    )
    result = enrich_metadata(
        record=record,
        pages=[
            PageArtifact(
                document_id="DOC-1",
                page_number=1,
                text="AquaPU Study",
                character_count=12,
            )
        ],
        pdf_metadata={},
        runner=runner,
        model_name="mock",
    )
    assert result.title.status == ExtractionStatus.EXTRACTED
    assert result.source_url is None
