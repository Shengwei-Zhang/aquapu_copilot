"""Within-document exact-ID linking behavior."""

from backend.domain.extraction_schemas import (
    ExtractedField,
    ExtractionStatus,
    LiteratureExperimentExtraction,
)
from backend.services.literature.experiment_extraction import merge_experiments


def _field(value: str) -> ExtractedField:
    return ExtractedField(
        raw_value=value,
        normalized_value=value,
        status=ExtractionStatus.EXTRACTED,
        confidence=0.9,
        source_quote=f"Sample {value}",
        page_number=1,
        extraction_method="deepseek_experiment",
    )


def _experiment(identifier: str, property_value: str) -> LiteratureExperimentExtraction:
    missing = ExtractedField.not_found("deepseek_experiment")
    return LiteratureExperimentExtraction(
        document_id="DOC-1",
        source_experiment_id=_field(identifier),
        experiment_name=missing,
        formulation_family=missing,
        substrate_a=missing,
        substrate_b=missing,
        characterization_results={"result": _field(property_value)},
        prompt_version="p1",
        schema_version="s1",
        model_name="mock",
    )


def test_cross_table_exact_id_linking_marks_conflicts_ambiguous() -> None:
    merged = merge_experiments(
        "DOC-1",
        [_experiment("WPU-1", "10"), _experiment("wpu 1", "12")],
    )
    assert len(merged) == 1
    assert merged[0].characterization_results["result"].status == ExtractionStatus.AMBIGUOUS
