"""Task taxonomy used by the DeepSeek scenario router."""

from enum import StrEnum


class TaskType(StrEnum):
    DETERMINISTIC_VALIDATION = "deterministic_validation"
    METADATA_EXTRACTION = "metadata_extraction"
    DOCUMENT_CLASSIFICATION = "document_classification"
    SECTION_CLASSIFICATION = "section_classification"
    LITERATURE_DOCUMENT_PROFILE = "literature_document_profile"
    LITERATURE_SECTION_MAP = "literature_section_map"
    LITERATURE_CHUNK_CLASSIFICATION = "literature_chunk_classification"
    LITERATURE_CHUNK_CLASSIFICATION_AMBIGUOUS = (
        "literature_chunk_classification_ambiguous"
    )
    LITERATURE_PU_SAMPLE_FORMULATION_EXTRACTION = (
        "literature_pu_sample_formulation_extraction"
    )
    LITERATURE_PU_SAMPLE_FORMULATION_EXTRACTION_COMPLEX = (
        "literature_pu_sample_formulation_extraction_complex"
    )
    LITERATURE_PU_PROCEDURE_EXTRACTION = "literature_pu_procedure_extraction"
    LITERATURE_PU_TEST_MEASUREMENT_EXTRACTION = (
        "literature_pu_test_measurement_extraction"
    )
    LITERATURE_PU_TEST_MEASUREMENT_EXTRACTION_COMPLEX = (
        "literature_pu_test_measurement_extraction_complex"
    )
    LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT = (
        "literature_pu_extraction_completeness_audit"
    )
    LITERATURE_SAMPLE_RELATION_RESOLUTION = (
        "literature_sample_relation_resolution"
    )
    LITERATURE_CROSS_PACK_FACT_RESOLUTION = (
        "literature_cross_pack_fact_resolution"
    )
    LITERATURE_METHOD_MEASUREMENT_LINKAGE = (
        "literature_method_measurement_linkage"
    )
    LITERATURE_RELATION_COMPLETENESS_AUDIT = (
        "literature_relation_completeness_audit"
    )
    LITERATURE_UNIT_BASIS_NORMALIZATION = (
        "literature_unit_basis_normalization"
    )
    LITERATURE_SLASH_EXPRESSION_CLASSIFICATION = (
        "literature_slash_expression_classification"
    )
    LITERATURE_CHEMISTRY_DERIVATION_AUDIT = (
        "literature_chemistry_derivation_audit"
    )
    LITERATURE_EVIDENCE_BOUND_REVIEW = "literature_evidence_bound_review"
    LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS = (
        "literature_evidence_bound_review_ambiguous"
    )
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
