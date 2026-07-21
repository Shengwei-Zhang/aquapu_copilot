"""Extraction reports include fields nested below the experiment level."""

from backend.domain.extraction_schemas import (
    ExtractedComponent,
    ExtractedField,
    ExtractionStatus,
    LiteratureExperimentExtraction,
)
from backend.services.literature.experiment_extraction import build_extraction_report


def test_extraction_report_counts_component_and_field_map_values() -> None:
    missing = ExtractedField.not_found("test")
    extracted = ExtractedField(
        raw_value=10,
        normalized_value=10,
        status=ExtractionStatus.EXTRACTED,
        source_quote="10 g",
        pdf_page_index=0,
        printed_page_label="1",
        extraction_method="test",
    )
    experiment = LiteratureExperimentExtraction(
        document_id="DOC",
        source_experiment_id=missing,
        experiment_name=missing,
        formulation_family=missing,
        substrate_a=missing,
        substrate_b=missing,
        components=[ExtractedComponent(name_raw="A", mass=extracted)],
        process_conditions={"temperature": extracted},
        characterization_results={"strength": extracted},
        test_conditions={"sample_width_mm": extracted},
        prompt_version="test",
        schema_version="test",
        model_name="mock",
    )

    report = build_extraction_report("DOC", [experiment], [experiment])

    assert report.extracted_field_count == 4
    assert report.not_found_count == 5
