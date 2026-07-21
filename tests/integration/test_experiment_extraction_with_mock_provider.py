"""Bounded experiment extraction with an offline fixture response."""

from pathlib import Path

from backend.domain.extraction_schemas import (
    CandidateSection,
    ExtractedField,
    ExtractionStatus,
)
from backend.llm.mock_client import MockLLMClient
from backend.services.literature.artifacts import PageArtifact
from backend.services.literature.experiment_extraction import (
    ProviderExperiment,
    RawProviderExperiment,
    RawProviderExperimentBatch,
    extract_candidate_section,
)
from backend.services.literature.llm_runner import StructuredExtractionRunner
from backend.services.material_normalization import MaterialNormalizer


def test_experiment_extraction_with_mock_provider(tmp_path: Path) -> None:
    missing = ExtractedField.not_found("deepseek_experiment")
    identifier = ExtractedField(
        raw_value="WPU-1",
        normalized_value="WPU-1",
        status=ExtractionStatus.EXTRACTED,
        confidence=0.9,
        source_quote="Sample WPU-1",
        page_number=2,
        extraction_method="deepseek_experiment",
    )
    response = RawProviderExperimentBatch(
        experiments=[
            RawProviderExperiment.model_validate(
                ProviderExperiment(
                    source_experiment_id=identifier,
                    experiment_name=missing,
                    formulation_family=missing,
                    substrate_a=missing,
                    substrate_b=missing,
                ).model_dump()
            )
        ]
    )
    runner = StructuredExtractionRunner(
        client=MockLLMClient({"RawProviderExperimentBatch": response}),
        model_name="mock",
        cache_dir=tmp_path / "cache",
        usage_report_path=tmp_path / "usage.csv",
    )
    result = extract_candidate_section(
        document_id="DOC",
        section=CandidateSection(
            section_id="S1",
            page_start=2,
            page_end=2,
            matched_keywords=["experimental"],
            relevance_score=10,
        ),
        pages=[
            PageArtifact(
                document_id="DOC",
                page_number=2,
                pdf_page_index=1,
                printed_page_label="2",
                text="Sample WPU-1 was prepared.",
                character_count=26,
            )
        ],
        tables=[],
        runner=runner,
        material_normalizer=MaterialNormalizer.from_csv(
            Path("data/registry/material_dictionary.csv")
        ),
        model_name="mock",
    )
    assert result[0].source_experiment_id.status == ExtractionStatus.EXTRACTED
