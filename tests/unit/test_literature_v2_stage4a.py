"""Stage 4A review workbook export/import tests (provider_calls=0)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from openpyxl import load_workbook

from backend.core.config import Settings
from backend.domain.literature_stage4a import (
    ENTITY_SHEET_COLUMNS_WITH_LLM,
    LITERATURE_REVIEW_WORKBOOK_VERSION,
    MISSING_FACT_COLUMNS,
    MISSING_FACT_DISPOSITIONS,
    WORKBOOK_SHEETS,
    ReviewDecisionRecord,
    ReviewDecisionValue,
)
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION
from backend.domain.unified_extraction_schemas import (
    PU_SEMANTIC_SCHEMA_VERSION,
    CalculationStatus,
    CanonicalEvidenceLocator,
    DerivedFeature,
    Document,
    DocumentPackage,
    EvidenceAnchor,
    EvidenceLocatorType,
    FormulationFact,
    Measurement,
    MissingReason,
    NormalizationStatus,
    ProcedureOperation,
    ProcedureStep,
    Sample,
    SynthesisProcedure,
    TestMethod,
    ValueBasis,
    canonical_document_package_payload,
    document_package_from_canonical_payload,
)
from backend.services.literature.stage4a_import import (
    build_reviewed_package,
    validate_review_decisions,
)
from backend.services.literature.stage4a_pipeline import Stage4APipelineService
from backend.services.literature.stage4a_rows import (
    immutable_payload,
    make_review_row_id,
    procedure_steps,
)
from backend.services.literature.stage4a_safety import escape_excel_text, looks_like_excel_formula
from backend.services.literature.stage4a_workbook import (
    build_workbook_payload,
    read_manifest,
    validate_workbook_structure,
    write_review_workbook,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REAL_STAGE3C = (
    PROJECT_ROOT
    / "data/real_data/literature/07_stage3c/documents/real/LIT-1424950D5CED"
)


def _anchor(evidence_id: str = "EVD-1") -> EvidenceAnchor:
    return EvidenceAnchor(
        evidence_id=evidence_id,
        document_id="DOC-1",
        pdf_page_index=0,
        source_quote="quoted evidence",
        evidence_method="test",
        canonical_locator=CanonicalEvidenceLocator(
            locator_type=EvidenceLocatorType.TABLE_CELL,
            pdf_page_index=0,
            source_table_id="TBL-1",
            source_cell_ids=["CELL-1"],
            table_row_index=1,
            table_column_index=2,
            table_header_path=["sample", "value"],
            source_checksum="a" * 64,
            parse_method="test",
        ),
    )


def _synthetic_package() -> DocumentPackage:
    evidence = _anchor()
    sample = Sample(
        sample_id="SMP-1",
        document_id="DOC-1",
        sample_code="WBPU-1",
        normalized_sample_code="wbpu-1",
        creation_basis="exact_sample_code",
        identity_evidence_ids=["EVD-1"],
        evidence=[evidence],
        schema_version=PU_SEMANTIC_SCHEMA_VERSION,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )
    fact = FormulationFact(
        fact_id="FACT-1",
        document_id="DOC-1",
        sample_id="SMP-1",
        canonical_field_code="formulation.polyol",
        material_name_raw="PTMG",
        raw_value=1.0,
        raw_unit="mol",
        normalized_value=1.0,
        normalized_unit="mol",
        value_basis=ValueBasis.MOLAR,
        evidence_ids=["EVD-1"],
        normalization_status=NormalizationStatus.NORMALIZED,
    )
    step = ProcedureStep(
        step_id="STEP-1",
        procedure_id="PROC-1",
        sequence=1,
        action="prepolymer synthesis",
        temperature_c=80.0,
        duration_min=120.0,
        evidence=evidence,
        evidence_ids=["EVD-1"],
        operation=ProcedureOperation.REACT,
        canonical_field_code="process.synthesis_prepolymerization",
        applies_to_sample_ids=["SMP-1"],
        schema_version=PU_SEMANTIC_SCHEMA_VERSION,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )
    method = TestMethod(
        test_method_id="TM-1",
        document_id="DOC-1",
        property_name="tensile strength",
        standard="ASTM",
        evidence=[evidence],
        evidence_ids=["EVD-1"],
        canonical_property_code="mechanical.tensile_strength",
        schema_version=PU_SEMANTIC_SCHEMA_VERSION,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )
    measurement = Measurement(
        measurement_id="MEAS-1",
        document_id="DOC-1",
        sample_id="SMP-1",
        test_method_id="TM-1",
        property_name="tensile",
        raw_value="32 ± 0.2",
        raw_unit="MPa",
        normalized_value=32.0,
        normalized_unit="MPa",
        uncertainty=0.2,
        measurement_scope="sample",
        evidence=evidence,
        evidence_ids=["EVD-1"],
        canonical_property_code="mechanical.tensile_strength",
        normalization_status=NormalizationStatus.NORMALIZED,
        schema_version=PU_SEMANTIC_SCHEMA_VERSION,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )
    derived_ok = DerivedFeature(
        feature_id="DER-1",
        document_id="DOC-1",
        sample_id="SMP-1",
        canonical_field_code="derived.process.tr1",
        normalized_value="prepolymer synthesis",
        calculation_status=CalculationStatus.COMPUTED,
        formula_version="process-tr-view-v1",
        input_procedure_step_ids=["STEP-1"],
    )
    derived_nc = DerivedFeature(
        feature_id="DER-2",
        document_id="DOC-1",
        sample_id="SMP-1",
        canonical_field_code="derived.nco_oh_ratio",
        calculation_status=CalculationStatus.NOT_COMPUTABLE,
        formula_version="nco-oh-v1",
        missing_reason=MissingReason.NOT_REPORTED,
        input_fact_ids=["FACT-1"],
        calculation_warnings=["missing_equivalent_nco_or_oh_inputs"],
    )
    return DocumentPackage(
        package_id="PKG-1",
        root_dir=Path("."),
        document=Document(
            document_id="DOC-1",
            filename="demo.pdf",
            source_path="papers/demo.pdf",
            sha256="b" * 64,
            language="en",
            document_type="journal_article",
            title="Demo",
            page_count=3,
        ),
        samples=[sample],
        formulation_facts=[fact],
        procedures=[
            SynthesisProcedure(
                procedure_id="PROC-1",
                document_id="DOC-1",
                name="synthesis",
                steps=[step],
            )
        ],
        test_methods=[method],
        measurements=[measurement],
        derived_features=[derived_ok, derived_nc],
        evidence_anchors=[evidence],
    )


def _stage3c_stub(tmp_path: Path, package: DocumentPackage) -> Path:
    root = tmp_path / "stage3c" / "mock-local" / "DOC-1"
    root.mkdir(parents=True)
    payload = canonical_document_package_payload(package)
    (root / "normalized_document_package.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = {
        "document_id": "DOC-1",
        "status": "normalized",
        "schema_version": "literature-stage3c-v1.0",
        "artifact_version": "corpus-v2-stage3c-v1.0",
        "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
        "locator_version": "evidence-locator-v1.0",
        "source_hash": package.document.sha256,
        "formal_counts": {
            "samples": 1,
            "formulation_facts": 1,
            "procedure_steps": 1,
            "test_methods": 1,
            "measurements": 1,
            "derived_features": 2,
        },
        "derived_feature_counts": {"total": 2, "computed": 1, "not_computable": 1},
        "slash_dispositions": {},
        "provider_provenance": "mock",
        "routing_policy_version": "ds-routing-v1.4",
        "patent_inheritance_status": "patent_inheritance_real_pilot_pending",
        "fallback_calls": 0,
    }
    (root / "stage3c_report.json").write_text(json.dumps(report), encoding="utf-8")
    (root / "usage_report.json").write_text(
        json.dumps(
            {
                **report,
                "provider_calls": 0,
                "real_provider_calls": 0,
                "fallback_calls": 0,
                "mock_calls": 0,
                "cache_hits": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "provider_runs": [],
            }
        ),
        encoding="utf-8",
    )
    for name in (
        "measurement_uncertainty_audit.jsonl",
        "slash_expression_disposition.jsonl",
        "normalization_records.jsonl",
        "derived_features.jsonl",
    ):
        (root / name).write_text("", encoding="utf-8")
    (root / "derived_features.jsonl").write_text(
        "\n".join(
            json.dumps(item.model_dump(mode="json"), ensure_ascii=False)
            for item in package.derived_features
        )
        + "\n",
        encoding="utf-8",
    )
    return root


def test_formula_injection_escape() -> None:
    assert looks_like_excel_formula("=1+1")
    assert escape_excel_text("=1+1") == "'=1+1"
    assert escape_excel_text("normal") == "normal"


def test_immutable_payload_matches_importer_whitespace_normalization() -> None:
    payload = immutable_payload({"source_quote": "quoted evidence\n"})
    assert payload["source_quote"] == "quoted evidence"


def test_workbook_sheets_columns_filters_and_dropdown(tmp_path: Path) -> None:
    package = _synthetic_package()
    stage3c = _stage3c_stub(tmp_path, package)
    sheets, manifest, _ = build_workbook_payload(
        package,
        stage3c_dir=stage3c,
        slash_dispositions=[],
        unresolved_resolutions=[],
        stage3c_report=json.loads((stage3c / "stage3c_report.json").read_text()),
    )
    workbook_path = tmp_path / "review_workbook.xlsx"
    write_review_workbook(workbook_path, sheets, manifest)
    issues = validate_workbook_structure(workbook_path)
    assert issues == []
    workbook = load_workbook(workbook_path)
    assert set(WORKBOOK_SHEETS).issubset(set(workbook.sheetnames))
    assert workbook["__Manifest"].sheet_state == "hidden"
    samples = workbook["Samples"]
    headers = [cell.value for cell in samples[1]]
    assert list(ENTITY_SHEET_COLUMNS_WITH_LLM) == headers
    assert samples.freeze_panes == "A2"
    assert samples.auto_filter.ref is not None
    missing = workbook["Missing_Facts"]
    missing_headers = [cell.value for cell in missing[1]]
    assert list(MISSING_FACT_COLUMNS) == missing_headers
    assert missing.freeze_panes == "A2"
    assert missing.auto_filter.ref is not None
    stored = read_manifest(workbook_path)
    assert stored.review_export_version == LITERATURE_REVIEW_WORKBOOK_VERSION
    assert stored.provider_calls == 0


def test_empty_entity_sheets_keep_auto_filters(tmp_path: Path) -> None:
    package = _synthetic_package().model_copy(
        update={
            "samples": [],
            "formulation_facts": [],
            "procedures": [],
            "test_methods": [],
            "measurements": [],
            "derived_features": [],
        }
    )
    stage3c = _stage3c_stub(tmp_path, package)
    sheets, manifest, _ = build_workbook_payload(
        package,
        stage3c_dir=stage3c,
        slash_dispositions=[],
        unresolved_resolutions=[],
        stage3c_report=json.loads((stage3c / "stage3c_report.json").read_text()),
    )
    workbook_path = tmp_path / "review_workbook.xlsx"
    write_review_workbook(workbook_path, sheets, manifest)

    assert validate_workbook_structure(workbook_path) == []
    workbook = load_workbook(workbook_path)
    for sheet_name in (
        "Samples",
        "Formulation",
        "Procedures",
        "Test_Methods",
        "Measurements",
        "Derived_Features",
    ):
        assert workbook[sheet_name].auto_filter.ref is not None


def test_entity_counts_match_package(tmp_path: Path) -> None:
    package = _synthetic_package()
    stage3c = _stage3c_stub(tmp_path, package)
    sheets, manifest, _ = build_workbook_payload(
        package,
        stage3c_dir=stage3c,
        slash_dispositions=[
            {
                "candidate_id": "CAND-1",
                "status": "quarantined",
                "classification": "ambiguous_compound",
                "evidence_ids": ["EVD-1"],
                "reason": "test",
            }
        ],
        unresolved_resolutions=[
            {
                "candidate_id": "CAND-PROC-1",
                "status": "unresolved",
                "disposition": "map_existing_process_field",
                "evidence_ids": ["EVD-1"],
            }
        ],
        stage3c_report=json.loads((stage3c / "stage3c_report.json").read_text()),
    )
    assert len(sheets["Samples"]) == 1
    assert len(sheets["Formulation"]) == 1
    assert len(sheets["Procedures"]) == 1
    assert len(sheets["Measurements"]) == 1
    assert len(sheets["Derived_Features"]) == 2
    assert len(sheets["Unresolved_Quarantined"]) == 2
    assert manifest.summary_counts["quarantined_formulation"] == 1
    assert manifest.summary_counts["unresolved_procedure"] == 1
    assert all(row["evidence_id"] == "EVD-1" for row in sheets["Evidence_Index"])


def _set_decision(workbook_path: Path, review_row_id: str, **fields: str) -> None:
    workbook = load_workbook(workbook_path)
    for sheet_name in (
        "Samples",
        "Formulation",
        "Procedures",
        "Test_Methods",
        "Measurements",
        "Derived_Features",
    ):
        sheet = workbook[sheet_name]
        headers = {cell.value: idx for idx, cell in enumerate(sheet[1], start=1)}
        for row_idx in range(2, sheet.max_row + 1):
            if sheet.cell(row_idx, headers["review_row_id"]).value != review_row_id:
                continue
            for key, value in fields.items():
                sheet.cell(row_idx, headers[key]).value = value
            workbook.save(workbook_path)
            return
    raise AssertionError(f"review_row_id not found: {review_row_id}")


def test_accept_correct_reject_defer_round_trip(tmp_path: Path) -> None:
    package = _synthetic_package()
    stage3c = _stage3c_stub(tmp_path, package)
    settings = Settings(
        project_root=tmp_path,
        literature_v2_stage3c_root=tmp_path / "stage3c",
        literature_v2_stage3b_root=tmp_path / "stage3b",
        literature_v2_stage4a_root=tmp_path / "stage4a",
        literature_v2_corpus_root=tmp_path / "corpus",
    )
    (tmp_path / "stage3b" / "mock-local" / "DOC-1").mkdir(parents=True)
    (
        tmp_path / "stage3b" / "mock-local" / "DOC-1" / "candidate_resolution.jsonl"
    ).write_text("", encoding="utf-8")
    service = Stage4APipelineService(settings)
    report = service.export(document_id="DOC-1", mode="mock-local", stage3c_dir=stage3c)
    assert report.provider_calls == 0
    workbook = Path(report.workbook_path or "")

    sample_rr = make_review_row_id("DOC-1", "sample", "SMP-1")
    fact_rr = make_review_row_id("DOC-1", "formulation_fact", "FACT-1")
    step_rr = make_review_row_id("DOC-1", "procedure_step", "STEP-1")
    method_rr = make_review_row_id("DOC-1", "test_method", "TM-1")
    meas_rr = make_review_row_id("DOC-1", "measurement", "MEAS-1")
    der1_rr = make_review_row_id("DOC-1", "derived_feature", "DER-1")
    der2_rr = make_review_row_id("DOC-1", "derived_feature", "DER-2")

    _set_decision(workbook, sample_rr, review_decision="accept")
    _set_decision(
        workbook,
        fact_rr,
        review_decision="correct",
        corrected_value="1.5",
        corrected_unit="mol",
        corrected_field_code="formulation.polyol",
        replacement_evidence_ids="EVD-1",
        reviewer_comment="adjust polyol moles",
    )
    _set_decision(workbook, step_rr, review_decision="accept")
    _set_decision(workbook, method_rr, review_decision="defer")
    _set_decision(
        workbook,
        meas_rr,
        review_decision="reject",
        reviewer_comment="bad measurement",
    )
    _set_decision(workbook, der1_rr, review_decision="accept")
    _set_decision(workbook, der2_rr, review_decision="accept")

    before = hashlib.sha256(
        (stage3c / "normalized_document_package.json").read_bytes()
    ).hexdigest()
    imported = service.import_decisions(
        document_id="DOC-1",
        workbook=workbook,
        mode="mock-local",
        stage3c_dir=stage3c,
    )
    after = hashlib.sha256(
        (stage3c / "normalized_document_package.json").read_bytes()
    ).hexdigest()
    assert before == after
    assert imported.provider_calls == 0
    assert imported.decision_counts["accept"] >= 1
    assert imported.decision_counts["correct"] == 1
    assert imported.decision_counts["reject"] == 1
    assert imported.decision_counts["defer"] == 1
    reviewed = document_package_from_canonical_payload(
        json.loads(
            (
                tmp_path
                / "stage4a"
                / "mock-local"
                / "DOC-1"
                / "reviewed_document_package.json"
            ).read_text(encoding="utf-8")
        )
    )
    assert len(reviewed.formulation_facts) == 1
    assert reviewed.formulation_facts[0].raw_value == 1.5
    assert reviewed.measurements == []
    assert reviewed.test_methods == []
    # DER-2 accepted not_computable remains; DER-1 may become stale/recomputed after fact correct.
    assert any(f.feature_id == "DER-2" for f in reviewed.derived_features) or any(
        f.canonical_field_code == "derived.nco_oh_ratio" for f in reviewed.derived_features
    )


def test_correct_missing_evidence_rejected(tmp_path: Path) -> None:
    package = _synthetic_package()
    stage3c = _stage3c_stub(tmp_path, package)
    sheets, manifest, hashes = build_workbook_payload(
        package,
        stage3c_dir=stage3c,
        slash_dispositions=[],
        unresolved_resolutions=[],
        stage3c_report=json.loads((stage3c / "stage3c_report.json").read_text()),
    )
    workbook = tmp_path / "wb.xlsx"
    write_review_workbook(workbook, sheets, manifest)
    fact_rr = make_review_row_id("DOC-1", "formulation_fact", "FACT-1")
    _set_decision(
        workbook,
        fact_rr,
        review_decision="correct",
        corrected_value="2",
        reviewer_comment="no evidence",
    )
    expected = {
        "source_hash": package.document.sha256,
        "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
        "locator_version": "evidence-locator-v1.0",
        "artifact_contract_version": "corpus-v2-artifact-v1.0",
        "normalization_version": "literature-text-normalization-v1",
        "calculation_version": (
            "nco-oh-v1|hard-segment-mass-fraction-v1|"
            "theoretical-solids-v1|process-tr-view-v1"
        ),
        "review_export_version": LITERATURE_REVIEW_WORKBOOK_VERSION,
    }
    _decisions, issues = validate_review_decisions(
        workbook_path=workbook,
        package=package,
        expected_manifest=expected,
        stage3c_artifact_hashes=hashes,
    )
    assert any(i.issue_code == "correct_missing_replacement_evidence" for i in issues)


def test_reject_missing_reason_and_bad_field_and_formula(tmp_path: Path) -> None:
    package = _synthetic_package()
    stage3c = _stage3c_stub(tmp_path, package)
    sheets, manifest, hashes = build_workbook_payload(
        package,
        stage3c_dir=stage3c,
        slash_dispositions=[],
        unresolved_resolutions=[],
        stage3c_report=json.loads((stage3c / "stage3c_report.json").read_text()),
    )
    workbook = tmp_path / "wb.xlsx"
    write_review_workbook(workbook, sheets, manifest)
    meas_rr = make_review_row_id("DOC-1", "measurement", "MEAS-1")
    fact_rr = make_review_row_id("DOC-1", "formulation_fact", "FACT-1")
    _set_decision(workbook, meas_rr, review_decision="reject")
    _set_decision(
        workbook,
        fact_rr,
        review_decision="correct",
        corrected_value="1",
        corrected_field_code="not.a.real.field",
        replacement_evidence_ids="EVD-1",
        reviewer_comment="bad code",
    )
    # formula injection in comment
    sample_rr = make_review_row_id("DOC-1", "sample", "SMP-1")
    _set_decision(
        workbook,
        sample_rr,
        review_decision="accept",
        reviewer_comment="=cmd|'/c calc'!A0",
    )
    expected = {
        "source_hash": package.document.sha256,
        "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
        "locator_version": "evidence-locator-v1.0",
        "artifact_contract_version": "corpus-v2-artifact-v1.0",
        "normalization_version": "literature-text-normalization-v1",
        "calculation_version": (
            "nco-oh-v1|hard-segment-mass-fraction-v1|"
            "theoretical-solids-v1|process-tr-view-v1"
        ),
        "review_export_version": LITERATURE_REVIEW_WORKBOOK_VERSION,
    }
    _decisions, issues = validate_review_decisions(
        workbook_path=workbook,
        package=package,
        expected_manifest=expected,
        stage3c_artifact_hashes=hashes,
    )
    codes = {i.issue_code for i in issues}
    assert "reject_missing_reason" in codes
    assert "unknown_corrected_field_code" in codes
    assert "formula_injection_rejected:reviewer_comment" in codes or any(
        "formula_injection" in c for c in codes
    )


def test_stale_workbook_and_duplicate_row_id_rejected(tmp_path: Path) -> None:
    package = _synthetic_package()
    stage3c = _stage3c_stub(tmp_path, package)
    sheets, manifest, hashes = build_workbook_payload(
        package,
        stage3c_dir=stage3c,
        slash_dispositions=[],
        unresolved_resolutions=[],
        stage3c_report=json.loads((stage3c / "stage3c_report.json").read_text()),
    )
    workbook = tmp_path / "wb.xlsx"
    write_review_workbook(workbook, sheets, manifest)
    # tamper manifest source hash
    wb = load_workbook(workbook)
    sheet = wb["__Manifest"]
    for row in sheet.iter_rows(min_row=2):
        if row[0].value == "source_hash":
            row[1].value = "0" * 64
    # duplicate first sample row
    samples = wb["Samples"]
    values = [cell.value for cell in samples[2]]
    samples.append(values)
    wb.save(workbook)
    expected = {
        "source_hash": package.document.sha256,
        "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
        "locator_version": "evidence-locator-v1.0",
        "artifact_contract_version": "corpus-v2-artifact-v1.0",
        "normalization_version": "literature-text-normalization-v1",
        "calculation_version": (
            "nco-oh-v1|hard-segment-mass-fraction-v1|"
            "theoretical-solids-v1|process-tr-view-v1"
        ),
        "review_export_version": LITERATURE_REVIEW_WORKBOOK_VERSION,
    }
    _decisions, issues = validate_review_decisions(
        workbook_path=workbook,
        package=package,
        expected_manifest=expected,
        stage3c_artifact_hashes=hashes,
    )
    codes = {i.issue_code for i in issues}
    assert "source_hash_mismatch" in codes
    assert "duplicate_review_row_id" in codes


def test_derived_feature_stale_propagation() -> None:
    package = _synthetic_package()
    decisions = [
        ReviewDecisionRecord(
            decision_id="D1",
            review_row_id=make_review_row_id("DOC-1", "sample", "SMP-1"),
            document_id="DOC-1",
            entity_id="SMP-1",
            entity_type="sample",
            review_decision=ReviewDecisionValue.ACCEPT,
        ),
        ReviewDecisionRecord(
            decision_id="D2",
            review_row_id=make_review_row_id("DOC-1", "formulation_fact", "FACT-1"),
            document_id="DOC-1",
            entity_id="FACT-1",
            entity_type="formulation_fact",
            review_decision=ReviewDecisionValue.CORRECT,
            corrected_value=2.0,
            corrected_unit="mol",
            replacement_evidence_ids=["EVD-1"],
            reviewer_comment="changed",
        ),
        ReviewDecisionRecord(
            decision_id="D3",
            review_row_id=make_review_row_id("DOC-1", "procedure_step", "STEP-1"),
            document_id="DOC-1",
            entity_id="STEP-1",
            entity_type="procedure_step",
            review_decision=ReviewDecisionValue.ACCEPT,
        ),
        ReviewDecisionRecord(
            decision_id="D4",
            review_row_id=make_review_row_id("DOC-1", "derived_feature", "DER-1"),
            document_id="DOC-1",
            entity_id="DER-1",
            entity_type="derived_feature",
            review_decision=ReviewDecisionValue.ACCEPT,
        ),
        ReviewDecisionRecord(
            decision_id="D5",
            review_row_id=make_review_row_id("DOC-1", "derived_feature", "DER-2"),
            document_id="DOC-1",
            entity_id="DER-2",
            entity_type="derived_feature",
            review_decision=ReviewDecisionValue.ACCEPT,
        ),
    ]
    reviewed, stale_ids = build_reviewed_package(package, decisions)
    assert "DER-2" in stale_ids  # depends on corrected FACT-1
    # Old computed value must not be retained for invalidated chemistry feature.
    for feature in reviewed.derived_features:
        if feature.canonical_field_code == "derived.nco_oh_ratio":
            assert feature.calculation_status in {
                CalculationStatus.NOT_COMPUTABLE,
                CalculationStatus.STALE,
            }
            assert feature.normalized_value is None


def test_import_deterministic(tmp_path: Path) -> None:
    package = _synthetic_package()
    stage3c = _stage3c_stub(tmp_path, package)
    settings = Settings(
        project_root=tmp_path,
        literature_v2_stage3c_root=tmp_path / "stage3c",
        literature_v2_stage3b_root=tmp_path / "stage3b",
        literature_v2_stage4a_root=tmp_path / "stage4a",
        literature_v2_corpus_root=tmp_path / "corpus",
    )
    (tmp_path / "stage3b" / "mock-local" / "DOC-1").mkdir(parents=True)
    (
        tmp_path / "stage3b" / "mock-local" / "DOC-1" / "candidate_resolution.jsonl"
    ).write_text("", encoding="utf-8")
    service = Stage4APipelineService(settings)
    report = service.export(document_id="DOC-1", mode="mock-local", stage3c_dir=stage3c)
    workbook = Path(report.workbook_path or "")
    for entity_type, entity_id in [
        ("sample", "SMP-1"),
        ("formulation_fact", "FACT-1"),
        ("procedure_step", "STEP-1"),
        ("test_method", "TM-1"),
        ("measurement", "MEAS-1"),
        ("derived_feature", "DER-1"),
        ("derived_feature", "DER-2"),
    ]:
        _set_decision(
            workbook,
            make_review_row_id("DOC-1", entity_type, entity_id),
            review_decision="accept",
        )
    service.import_decisions(
        document_id="DOC-1", workbook=workbook, mode="mock-local", stage3c_dir=stage3c
    )
    first = (
        tmp_path / "stage4a/mock-local/DOC-1/reviewed_document_package.json"
    ).read_text(encoding="utf-8")
    service.import_decisions(
        document_id="DOC-1", workbook=workbook, mode="mock-local", stage3c_dir=stage3c
    )
    second = (
        tmp_path / "stage4a/mock-local/DOC-1/reviewed_document_package.json"
    ).read_text(encoding="utf-8")
    assert first == second


def _set_missing_fact(workbook_path: Path, row_idx: int = 2, **fields: str) -> None:
    workbook = load_workbook(workbook_path)
    sheet = workbook["Missing_Facts"]
    headers = {cell.value: idx for idx, cell in enumerate(sheet[1], start=1)}
    for key, value in fields.items():
        sheet.cell(row_idx, headers[key]).value = value
    workbook.save(workbook_path)


def test_missing_facts_add_candidate_round_trip(tmp_path: Path) -> None:
    package = _synthetic_package()
    stage3c = _stage3c_stub(tmp_path, package)
    settings = Settings(
        project_root=tmp_path,
        literature_v2_stage3c_root=tmp_path / "stage3c",
        literature_v2_stage3b_root=tmp_path / "stage3b",
        literature_v2_stage4a_root=tmp_path / "stage4a",
        literature_v2_corpus_root=tmp_path / "corpus",
    )
    (tmp_path / "stage3b" / "mock-local" / "DOC-1").mkdir(parents=True)
    (
        tmp_path / "stage3b" / "mock-local" / "DOC-1" / "candidate_resolution.jsonl"
    ).write_text("", encoding="utf-8")
    service = Stage4APipelineService(settings)
    report = service.export(document_id="DOC-1", mode="mock-local", stage3c_dir=stage3c)
    workbook = Path(report.workbook_path or "")
    # Accept existing entities so reviewed package is non-empty.
    for entity_type, entity_id in [
        ("sample", "SMP-1"),
        ("formulation_fact", "FACT-1"),
        ("procedure_step", "STEP-1"),
        ("test_method", "TM-1"),
        ("measurement", "MEAS-1"),
        ("derived_feature", "DER-1"),
        ("derived_feature", "DER-2"),
    ]:
        _set_decision(
            workbook,
            make_review_row_id("DOC-1", entity_type, entity_id),
            review_decision="accept",
        )
    _set_missing_fact(
        workbook,
        2,
        missing_fact_id="MF-CATALYST-1",
        entity_type="formulation_fact",
        sample_id="SMP-1",
        canonical_field_code="formulation.catalyst",
        raw_value="0.01",
        raw_unit="mol",
        evidence_ids="EVD-1",
        page="0",
        table_id="TBL-1",
        cell_ref="r1c2",
        header_path="sample > value",
        reviewer_comment="catalyst present in table but not extracted",
        disposition="add_candidate",
    )
    _set_missing_fact(
        workbook,
        3,
        missing_fact_id="MF-REPORT-1",
        entity_type="measurement",
        sample_id="SMP-MISSING",
        test_method_id="TM-MISSING",
        canonical_field_code="mechanical.hardness",
        raw_value="80",
        evidence_ids="EVD-1",
        reviewer_comment="hardness exists but sample/method missing",
        disposition="add_candidate",
    )
    before = hashlib.sha256(
        (stage3c / "normalized_document_package.json").read_bytes()
    ).hexdigest()
    imported = service.import_decisions(
        document_id="DOC-1",
        workbook=workbook,
        mode="mock-local",
        stage3c_dir=stage3c,
    )
    after = hashlib.sha256(
        (stage3c / "normalized_document_package.json").read_bytes()
    ).hexdigest()
    assert before == after
    assert imported.provider_calls == 0
    assert imported.missing_fact_counts["added_to_package"] == 1
    assert imported.missing_fact_counts["issue_only"] == 1
    missing_path = tmp_path / "stage4a/mock-local/DOC-1/review_missing_facts.jsonl"
    assert missing_path.is_file()
    rows = [
        json.loads(line)
        for line in missing_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 2
    reviewed = document_package_from_canonical_payload(
        json.loads(
            (
                tmp_path / "stage4a/mock-local/DOC-1/reviewed_document_package.json"
            ).read_text(encoding="utf-8")
        )
    )
    assert any(f.canonical_field_code == "formulation.catalyst" for f in reviewed.formulation_facts)
    assert all(
        m.canonical_property_code != "mechanical.hardness" for m in reviewed.measurements
    )


def test_missing_facts_formula_injection_and_derived_forbidden(tmp_path: Path) -> None:
    package = _synthetic_package()
    stage3c = _stage3c_stub(tmp_path, package)
    sheets, manifest, _hashes = build_workbook_payload(
        package,
        stage3c_dir=stage3c,
        slash_dispositions=[],
        unresolved_resolutions=[],
        stage3c_report=json.loads((stage3c / "stage3c_report.json").read_text()),
    )
    workbook = tmp_path / "wb.xlsx"
    write_review_workbook(workbook, sheets, manifest)
    _set_missing_fact(
        workbook,
        2,
        missing_fact_id="MF-BAD-1",
        entity_type="derived_feature",
        sample_id="SMP-1",
        canonical_field_code="derived.nco_oh_ratio",
        raw_value="1.2",
        evidence_ids="EVD-1",
        disposition="add_candidate",
    )
    _set_missing_fact(
        workbook,
        3,
        missing_fact_id="MF-BAD-2",
        entity_type="formulation_fact",
        sample_id="SMP-1",
        canonical_field_code="formulation.catalyst",
        raw_value="1",
        evidence_ids="EVD-1",
        reviewer_comment="=1+1",
        disposition="report_missing",
    )
    from backend.services.literature.stage4a_missing import read_and_validate_missing_facts

    _records, issues = read_and_validate_missing_facts(
        workbook_path=workbook,
        package=package,
    )
    codes = {issue.issue_code for issue in issues}
    assert "missing_fact_derived_forbidden" in codes
    assert any("formula_injection" in code for code in codes)
    assert set(MISSING_FACT_DISPOSITIONS) == {
        "report_missing",
        "add_candidate",
        "defer",
    }


def test_report_missing_unanchored_allowed_with_quote_and_locator(tmp_path: Path) -> None:
    package = _synthetic_package()
    stage3c = _stage3c_stub(tmp_path, package)
    settings = Settings(
        project_root=tmp_path,
        literature_v2_stage3c_root=tmp_path / "stage3c",
        literature_v2_stage3b_root=tmp_path / "stage3b",
        literature_v2_stage4a_root=tmp_path / "stage4a",
        literature_v2_corpus_root=tmp_path / "corpus",
    )
    (tmp_path / "stage3b" / "mock-local" / "DOC-1").mkdir(parents=True)
    (
        tmp_path / "stage3b" / "mock-local" / "DOC-1" / "candidate_resolution.jsonl"
    ).write_text("", encoding="utf-8")
    service = Stage4APipelineService(settings)
    report = service.export(document_id="DOC-1", mode="mock-local", stage3c_dir=stage3c)
    workbook = Path(report.workbook_path or "")
    manifest_before = read_manifest(workbook)
    for entity_type, entity_id in [
        ("sample", "SMP-1"),
        ("formulation_fact", "FACT-1"),
        ("procedure_step", "STEP-1"),
        ("test_method", "TM-1"),
        ("measurement", "MEAS-1"),
        ("derived_feature", "DER-1"),
        ("derived_feature", "DER-2"),
    ]:
        _set_decision(
            workbook,
            make_review_row_id("DOC-1", entity_type, entity_id),
            review_decision="accept",
        )
    _set_missing_fact(
        workbook,
        2,
        missing_fact_id="MF-REV-UNANCHORED",
        entity_type="procedure_step",
        canonical_field_code="process.curing_drying",
        raw_value="5 min at 100 C",
        evidence_ids="",
        page="3",
        header_path="2.7 Curing of the Coatings",
        source_quote="The optimum curing time and temperature were 5 min and 100 °C, respectively.",
        reviewer_comment="Evidence_Index does not cover this quote",
        disposition="report_missing",
    )
    before = hashlib.sha256(
        (stage3c / "normalized_document_package.json").read_bytes()
    ).hexdigest()
    imported = service.import_decisions(
        document_id="DOC-1",
        workbook=workbook,
        mode="mock-local",
        stage3c_dir=stage3c,
    )
    after = hashlib.sha256(
        (stage3c / "normalized_document_package.json").read_bytes()
    ).hexdigest()
    assert before == after
    assert imported.provider_calls == 0
    assert imported.missing_fact_counts["reported_missing_unanchored"] == 1
    assert imported.missing_fact_counts["report_missing"] == 1
    missing_rows = [
        json.loads(line)
        for line in (
            tmp_path / "stage4a/mock-local/DOC-1/review_missing_facts.jsonl"
        )
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(missing_rows) == 1
    assert missing_rows[0]["import_status"] == "reported_missing_unanchored"
    assert missing_rows[0]["eligible_for_reviewed_package"] is False
    assert missing_rows[0]["evidence_ids"] == []
    issue_rows = [
        json.loads(line)
        for line in (
            tmp_path / "stage4a/mock-local/DOC-1/review_issues.jsonl"
        )
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert any(
        row["issue_code"] == "evidence_anchor_creation_required" for row in issue_rows
    )
    reviewed = document_package_from_canonical_payload(
        json.loads(
            (
                tmp_path / "stage4a/mock-local/DOC-1/reviewed_document_package.json"
            ).read_text(encoding="utf-8")
        )
    )
    # Unanchored report_missing must not create formal entities.
    assert len(procedure_steps(reviewed)) == 1
    # Reviewer edits must not invalidate the immutable fingerprint stored at export.
    assert (
        read_manifest(workbook).immutable_row_fingerprint
        == manifest_before.immutable_row_fingerprint
    )


def test_report_missing_without_locator_rejected(tmp_path: Path) -> None:
    package = _synthetic_package()
    stage3c = _stage3c_stub(tmp_path, package)
    sheets, manifest, _hashes = build_workbook_payload(
        package,
        stage3c_dir=stage3c,
        slash_dispositions=[],
        unresolved_resolutions=[],
        stage3c_report=json.loads((stage3c / "stage3c_report.json").read_text()),
    )
    workbook = tmp_path / "wb.xlsx"
    write_review_workbook(workbook, sheets, manifest)
    _set_missing_fact(
        workbook,
        2,
        missing_fact_id="MF-NO-LOC",
        entity_type="procedure_step",
        canonical_field_code="process.curing_drying",
        raw_value="5 min",
        evidence_ids="",
        source_quote="The optimum curing time and temperature were 5 min and 100 °C, respectively.",
        reviewer_comment="missing locator",
        disposition="report_missing",
    )
    from backend.services.literature.stage4a_missing import read_and_validate_missing_facts

    records, issues = read_and_validate_missing_facts(
        workbook_path=workbook,
        package=package,
    )
    assert records == []
    assert any(
        issue.issue_code == "missing_fact_report_missing_locator_required"
        for issue in issues
    )


def test_add_candidate_without_evidence_still_rejected(tmp_path: Path) -> None:
    package = _synthetic_package()
    stage3c = _stage3c_stub(tmp_path, package)
    sheets, manifest, _hashes = build_workbook_payload(
        package,
        stage3c_dir=stage3c,
        slash_dispositions=[],
        unresolved_resolutions=[],
        stage3c_report=json.loads((stage3c / "stage3c_report.json").read_text()),
    )
    workbook = tmp_path / "wb.xlsx"
    write_review_workbook(workbook, sheets, manifest)
    _set_missing_fact(
        workbook,
        2,
        missing_fact_id="MF-ADD-NO-EVD",
        entity_type="formulation_fact",
        sample_id="SMP-1",
        canonical_field_code="formulation.catalyst",
        raw_value="0.01",
        evidence_ids="",
        page="0",
        source_quote="catalyst 0.01",
        reviewer_comment="still needs evidence",
        disposition="add_candidate",
    )
    from backend.services.literature.stage4a_missing import read_and_validate_missing_facts

    records, issues = read_and_validate_missing_facts(
        workbook_path=workbook,
        package=package,
    )
    assert records == []
    assert any(issue.issue_code == "missing_fact_evidence_required" for issue in issues)


@pytest.mark.skipif(not REAL_STAGE3C.exists(), reason="real Stage 3C artifacts unavailable")
def test_real_stage3c_export_validate_provider_zero(tmp_path: Path) -> None:
    settings = Settings(
        project_root=PROJECT_ROOT,
        literature_v2_stage4a_root=tmp_path / "stage4a",
    )
    service = Stage4APipelineService(settings)
    report = service.export(
        document_id="LIT-1424950D5CED",
        mode="real",
        stage3c_dir=REAL_STAGE3C,
        output=tmp_path / "stage4a/real/LIT-1424950D5CED/review_workbook.xlsx",
    )
    assert report.provider_calls == 0
    assert report.summary_counts["samples"] == 5
    assert report.summary_counts["formulation_facts"] == 49
    assert report.summary_counts["procedure_steps"] == 10
    assert report.summary_counts["measurements"] == 15
    assert report.summary_counts["derived_features"] == 30
    assert report.summary_counts["computed_derived"] == 15
    assert report.summary_counts["not_computable"] == 15
    assert report.summary_counts["unresolved_procedure"] == 3
    assert report.summary_counts["quarantined_formulation"] == 1
    result = service.validate(
        document_id="LIT-1424950D5CED",
        workbook=Path(report.workbook_path or ""),
        mode="real",
        stage3c_dir=REAL_STAGE3C,
    )
    assert result["valid"] is True
    assert result["provider_calls"] == 0
