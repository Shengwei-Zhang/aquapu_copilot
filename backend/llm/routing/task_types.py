"""Task taxonomy used by the DeepSeek scenario router."""

from enum import StrEnum


class TaskType(StrEnum):
    DETERMINISTIC_VALIDATION = "deterministic_validation"
    METADATA_EXTRACTION = "metadata_extraction"
    DOCUMENT_CLASSIFICATION = "document_classification"
    SECTION_CLASSIFICATION = "section_classification"
    FIGURE_CLASSIFICATION = "figure_classification"
    TABLE_SEMANTIC_CLASSIFICATION = "table_semantic_classification"
    SINGLE_TABLE_EXTRACTION = "single_table_extraction"
    MATERIAL_ROLE_CLASSIFICATION = "material_role_classification"
    MATERIAL_NAME_NORMALIZATION = "material_name_normalization"
    SAMPLE_DEFINITION = "sample_definition"
    EXPERIMENT_SERIES_DEFINITION = "experiment_series_definition"
    PROCEDURE_EXTRACTION = "procedure_extraction"
    PROCEDURE_BRANCH_RECONSTRUCTION = "procedure_branch_reconstruction"
    TEST_METHOD_EXTRACTION = "test_method_extraction"
    MEASUREMENT_EXTRACTION = "measurement_extraction"
    CROSS_TABLE_LINKING = "cross_table_linking"
    CROSS_PAGE_LINKING = "cross_page_linking"
    CONFLICT_RESOLUTION = "conflict_resolution"
    EVIDENCE_AUDIT = "evidence_audit"
    FINAL_MACHINE_AUDIT = "final_machine_audit"
    JSON_REPAIR = "json_repair"
