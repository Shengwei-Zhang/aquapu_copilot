"""Synthetic evidence and test-method identity coverage for Stage 1B."""

from datetime import UTC, datetime
from pathlib import Path

from backend.domain.literature_v2 import (
    DocumentLanguage,
    DocumentProfile,
    DocumentType,
    PageTextSource,
    PaginationStatus,
    ParsedDocumentArtifact,
    ParseRunSummary,
    ParseStatus,
    SourceBlock,
    SourceDocument,
    SourceFormat,
    SourcePage,
    SourceTable,
    SourceTableCell,
)
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION
from backend.domain.unified_extraction_schemas import (
    CanonicalEvidenceLocator,
    ConditioningState,
    Document,
    DocumentPackage,
    EvidenceAnchor,
    EvidenceLocatorType,
    EvidenceSourceClassification,
    Measurement,
    ProcedureOperation,
    ProcedureStep,
    Sample,
    SampleRole,
    SynthesisProcedure,
    canonical_document_package_payload,
    document_package_from_canonical_payload,
)
from backend.domain.unified_extraction_schemas import (
    TestMethod as LiteratureTestMethod,
)
from backend.services.literature.evidence_validation import (
    EvidenceMatchBasis,
    EvidenceValidationStatus,
    validate_evidence_anchor,
)


def _parsed_artifact() -> ParsedDocumentArtifact:
    raw = "WPU-A　dry peel was 4.2 N/15 mm at 100 mm/min."
    cells = [
        SourceTableCell(
            cell_id="CELL-H1",
            table_id="TABLE-1",
            document_id="DOC-1",
            page_index=0,
            row_index=0,
            column_index=1,
            raw_text="Peel strength",
            cleaned_text="Peel strength",
            source_checksum="h1",
        ),
        SourceTableCell(
            cell_id="CELL-H2",
            table_id="TABLE-1",
            document_id="DOC-1",
            page_index=0,
            row_index=1,
            column_index=1,
            raw_text="Wet",
            cleaned_text="Wet",
            source_checksum="h2",
        ),
        SourceTableCell(
            cell_id="CELL-V",
            table_id="TABLE-1",
            document_id="DOC-1",
            page_index=0,
            row_index=2,
            column_index=1,
            raw_text="4.2 N/15 mm",
            cleaned_text="4.2 N/15 mm",
            source_checksum="v",
        ),
    ]
    now = datetime.now(UTC)
    return ParsedDocumentArtifact(
        source_document=SourceDocument(
            document_id="DOC-1",
            original_file_name="synthetic.txt",
            relative_path="synthetic.txt",
            source_format=SourceFormat.TXT,
            sha256="1" * 64,
            file_size_bytes=len(raw),
            language=DocumentLanguage.EN,
            document_type=DocumentType.JOURNAL_ARTICLE,
        ),
        profile=DocumentProfile(document_id="DOC-1", source_hash="1" * 64),
        pages=[
            SourcePage(
                document_id="DOC-1",
                source_page_id="PAGE-1",
                page_index=0,
                printed_page_label="S3",
                pagination_status=PaginationStatus.AVAILABLE,
                native_text=raw,
                selected_text=raw,
                cleaned_text="WPU-A dry peel was 4.2 N/15 mm at 100 mm/min.",
                selected_text_source=PageTextSource.NATIVE,
                parse_status=ParseStatus.PARSED,
                source_checksum="page",
            )
        ],
        blocks=[
            SourceBlock(
                block_id="BLOCK-1",
                document_id="DOC-1",
                page_index=0,
                reading_order=0,
                raw_text=raw,
                cleaned_text="WPU-A dry peel was 4.2 N/15 mm at 100 mm/min.",
                source_checksum="block",
            )
        ],
        tables=[
            SourceTable(
                table_id="TABLE-1",
                document_id="DOC-1",
                page_index=0,
                cells=cells,
                row_count=3,
                column_count=2,
                extraction_method="synthetic",
                source_checksum="table",
            )
        ],
        corrections=[],
        summary=ParseRunSummary(
            document_id="DOC-1",
            parser_name="synthetic",
            parser_version="v1",
            source_checksum="1" * 64,
            status=ParseStatus.PARSED,
            page_count=1,
            block_count=1,
            table_count=1,
            started_at=now,
            completed_at=now,
        ),
        parser_version="v1",
    )


def _anchor(
    *,
    quote: str,
    locator: CanonicalEvidenceLocator,
    source: EvidenceSourceClassification = EvidenceSourceClassification.PRIMARY_EXPERIMENT,
) -> EvidenceAnchor:
    return EvidenceAnchor(
        evidence_id="EV-1",
        document_id="DOC-1",
        pdf_page_index=0,
        printed_page_label="S3",
        source_quote=quote,
        evidence_method="native",
        parse_method="native",
        evidence_source=source,
        canonical_locator=locator,
    )


def test_paragraph_evidence_uses_zero_based_index_and_logs_cleaned_match() -> None:
    artifact = _parsed_artifact()
    anchor = _anchor(
        quote="WPU-A dry peel was 4.2 N/15 mm at 100 mm/min.",
        locator=CanonicalEvidenceLocator(
            locator_type=EvidenceLocatorType.SOURCE_BLOCK,
            source_page_id="PAGE-1",
            pdf_page_index=0,
            source_block_id="BLOCK-1",
        ),
    )

    result = validate_evidence_anchor(
        anchor,
        artifact,
        expected_value=4.2,
        expected_unit="N/15 mm",
        expected_sample_terms=["WPU-A"],
        expected_method_terms=["100 mm/min"],
    )

    assert result.status == EvidenceValidationStatus.VALID
    assert result.match_log.basis == EvidenceMatchBasis.CLEANED_EXACT
    assert result.match_log.normalization_version == "literature-text-normalization-v1"
    assert artifact.blocks[0].raw_text.startswith("WPU-A　")
    assert anchor.printed_page_label == "S3"
    assert anchor.canonical_locator.pdf_page_index == 0


def test_table_cell_evidence_resolves_multilevel_header_path() -> None:
    anchor = _anchor(
        quote="4.2 N/15 mm",
        locator=CanonicalEvidenceLocator(
            locator_type=EvidenceLocatorType.TABLE_CELL,
            source_page_id="PAGE-1",
            pdf_page_index=0,
            source_table_id="TABLE-1",
            source_cell_ids=["CELL-V"],
            table_row_index=2,
            table_column_index=1,
            table_header_path=["Peel strength", "Wet"],
        ),
    )

    result = validate_evidence_anchor(
        anchor,
        _parsed_artifact(),
        expected_value=4.2,
        expected_unit="N/15 mm",
    )

    assert result.status == EvidenceValidationStatus.VALID
    assert result.source_object_ids == ["CELL-V"]

    anchor.canonical_locator.table_header_path = ["Peel strength", "Missing header"]
    unresolved = validate_evidence_anchor(anchor, _parsed_artifact())
    assert unresolved.status == EvidenceValidationStatus.TABLE_HEADER_UNRESOLVED


def test_quote_value_and_unit_failures_are_distinct() -> None:
    artifact = _parsed_artifact()
    locator = CanonicalEvidenceLocator(
        locator_type=EvidenceLocatorType.SOURCE_BLOCK,
        source_block_id="BLOCK-1",
    )

    mismatch = validate_evidence_anchor(
        _anchor(quote="not present", locator=locator),
        artifact,
    )
    value = validate_evidence_anchor(
        _anchor(quote="dry peel", locator=locator),
        artifact,
        expected_value=9.9,
    )
    unit = validate_evidence_anchor(
        _anchor(quote="dry peel was 4.2", locator=locator),
        artifact,
        expected_value=4.2,
        expected_unit="MPa",
    )

    assert mismatch.status == EvidenceValidationStatus.QUOTE_MISMATCH
    assert value.status == EvidenceValidationStatus.VALUE_NOT_SUPPORTED
    assert unit.status == EvidenceValidationStatus.UNIT_NOT_SUPPORTED
    assert not mismatch.match_log.fuzzy_matching_used


def test_claims_and_secondary_mentions_are_never_primary_evidence() -> None:
    locator = CanonicalEvidenceLocator(
        locator_type=EvidenceLocatorType.SOURCE_BLOCK,
        source_block_id="BLOCK-1",
    )
    artifact = _parsed_artifact()

    claims = validate_evidence_anchor(
        _anchor(
            quote="dry peel",
            locator=locator,
            source=EvidenceSourceClassification.PATENT_CLAIM,
        ),
        artifact,
    )
    abstract = validate_evidence_anchor(
        _anchor(
            quote="dry peel",
            locator=locator,
            source=EvidenceSourceClassification.ABSTRACT,
        ),
        artifact,
    )

    assert claims.status == EvidenceValidationStatus.CLAIMS_ONLY
    assert abstract.status == EvidenceValidationStatus.SECONDARY_SOURCE_ONLY


def test_missing_locator_sample_method_and_ocr_statuses_are_distinct() -> None:
    artifact = _parsed_artifact()
    locator = CanonicalEvidenceLocator(
        locator_type=EvidenceLocatorType.SOURCE_BLOCK,
        source_block_id="BLOCK-1",
    )
    missing = _anchor(quote="dry peel", locator=locator)
    missing.canonical_locator = CanonicalEvidenceLocator(
        locator_type=EvidenceLocatorType.SOURCE_BLOCK,
        source_block_id="MISSING",
    )
    sample = validate_evidence_anchor(
        _anchor(quote="dry peel", locator=locator),
        artifact,
        expected_sample_terms=["WPU-B"],
    )
    method = validate_evidence_anchor(
        _anchor(quote="dry peel", locator=locator),
        artifact,
        expected_method_terms=["90 degree"],
    )
    ocr_anchor = _anchor(quote="dry peel", locator=locator)
    ocr_anchor.evidence_method = "ocr"
    ocr_anchor.ocr_confidence = 0.75

    assert (
        validate_evidence_anchor(missing, artifact).status
        == EvidenceValidationStatus.MISSING_LOCATOR
    )
    assert sample.status == EvidenceValidationStatus.SAMPLE_MISMATCH
    assert method.status == EvidenceValidationStatus.METHOD_MISMATCH
    assert (
        validate_evidence_anchor(ocr_anchor, artifact).status
        == EvidenceValidationStatus.OCR_REVIEW_REQUIRED
    )


def test_dry_and_wet_peel_share_property_code_but_not_method_identity() -> None:
    evidence = _anchor(
        quote="dry peel",
        locator=CanonicalEvidenceLocator(
            locator_type=EvidenceLocatorType.SOURCE_BLOCK,
            source_block_id="BLOCK-1",
        ),
    )
    common = {
        "document_id": "DOC-1",
        "property_name": "180-degree peel strength",
        "property_family": "adhesion",
        "canonical_property_code": "adhesion.peel_strength",
        "peel_angle": 180.0,
        "substrate_pair": ["PET", "Al"],
        "test_rate": "100 mm/min",
        "evidence": [evidence],
        "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
    }
    dry = LiteratureTestMethod(
        test_method_id="TM-DRY",
        conditioning_state=ConditioningState.DRY,
        **common,
    )
    wet = LiteratureTestMethod(
        test_method_id="TM-WET",
        conditioning_state=ConditioningState.WET,
        conditioning_medium="water",
        conditioning_duration="24 h",
        **common,
    )

    assert dry.canonical_property_code == wet.canonical_property_code
    assert dry.method_identity_key != wet.method_identity_key


def test_legacy_inline_evidence_normalizes_to_reference_only_serialization() -> None:
    evidence = _anchor(
        quote="WPU-A dry peel was 4.2 N/15 mm at 100 mm/min.",
        locator=CanonicalEvidenceLocator(
            locator_type=EvidenceLocatorType.SOURCE_BLOCK,
            source_block_id="BLOCK-1",
        ),
    )
    sample = Sample(
        sample_id="S-1",
        document_id="DOC-1",
        sample_code="WPU-A",
        normalized_sample_code="WPU-A",
        creation_basis="exact_sample_code",
        sample_role=SampleRole.EXAMPLE,
        evidence=[evidence],
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )
    step = ProcedureStep(
        step_id="STEP-1",
        procedure_id="PROC-1",
        sequence=1,
        action="react",
        operation=ProcedureOperation.REACT,
        canonical_field_code="process.synthesis_prepolymerization",
        applies_to_sample_ids=["S-1"],
        evidence=evidence,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )
    method = LiteratureTestMethod(
        test_method_id="TM-1",
        document_id="DOC-1",
        property_name="peel strength",
        canonical_property_code="adhesion.peel_strength",
        evidence=[evidence],
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )
    measurement = Measurement(
        measurement_id="M-1",
        document_id="DOC-1",
        sample_id="S-1",
        test_method_id="TM-1",
        property_name="peel strength",
        canonical_property_code="adhesion.peel_strength",
        raw_value=4.2,
        raw_unit="N/15 mm",
        measurement_scope="sample",
        evidence=evidence,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )
    package = DocumentPackage(
        package_id="PKG-1",
        schema_version="pu-literature-semantic-v1.0",
        root_dir=Path("."),
        document=Document(
            document_id="DOC-1",
            filename="synthetic.txt",
            source_path="synthetic.txt",
            sha256="1" * 64,
            language="en",
            document_type="journal_article",
            page_count=1,
        ),
        samples=[sample],
        procedures=[
            SynthesisProcedure(
                procedure_id="PROC-1",
                document_id="DOC-1",
                name="synthetic",
                steps=[step],
            )
        ],
        test_methods=[method],
        measurements=[measurement],
    )

    payload = canonical_document_package_payload(package)
    restored = document_package_from_canonical_payload(payload)

    assert "evidence" not in payload["procedures"][0]["steps"][0]
    assert "evidence" not in payload["test_methods"][0]
    assert "evidence" not in payload["measurements"][0]
    assert payload["measurements"][0]["evidence_ids"] == ["EV-1"]
    assert restored.measurements[0].evidence.evidence_id == "EV-1"
