from backend.domain.single_document_pipeline import (
    PIPELINE_STAGES,
    PipelineStage,
)


def test_single_document_pipeline_has_stable_stage_order() -> None:
    assert PIPELINE_STAGES == (
        PipelineStage.PREFLIGHT,
        PipelineStage.INPUT_VALIDATION,
        PipelineStage.PDF_PREPROCESSING,
        PipelineStage.PAGE_MAPPING,
        PipelineStage.TABLE_REGISTRATION,
        PipelineStage.CANDIDATE_EXTRACTION,
        PipelineStage.SEMANTIC_EXTRACTION,
        PipelineStage.ENTITY_LINKING,
        PipelineStage.DETERMINISTIC_VALIDATION,
        PipelineStage.MACHINE_AUDIT,
        PipelineStage.PACKAGE_BUILD,
        PipelineStage.REVIEW_EXPORT,
        PipelineStage.REPORT_GENERATION,
    )
