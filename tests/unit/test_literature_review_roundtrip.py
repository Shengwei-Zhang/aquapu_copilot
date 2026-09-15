"""Generic Stage 4B workbook round-trip boundary tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import pytest
from openpyxl import load_workbook

from backend.core.config import Settings
from backend.services.literature.release import validate_release_readiness
from backend.services.literature.review_roundtrip import (
    LiteratureReviewRoundtripService,
    _workbook_change_issues,
    validate_authoritative_human_review_artifact_set,
    validate_stage4b_artifact_set,
)
from backend.services.literature.stage4a_pipeline import Stage4APipelineService
from backend.services.literature.stage4a_rows import make_review_row_id
from tests.unit.test_literature_v2_stage4a import (
    _set_decision,
    _set_missing_fact,
    _stage3c_stub,
    _synthetic_package,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        project_root=tmp_path,
        literature_v2_corpus_root=tmp_path / "corpus",
        literature_v2_stage3b_root=tmp_path / "stage3b",
        literature_v2_stage3c_root=tmp_path / "stage3c",
        literature_v2_stage4a_root=tmp_path / "stage4a",
        literature_v2_stage4b_root=tmp_path / "stage4b",
        literature_release_root=tmp_path / "releases",
    )


def _reference_workbook(tmp_path: Path) -> tuple[Settings, Path]:
    settings = _settings(tmp_path)
    stage3c_generated = _stage3c_stub(tmp_path, _synthetic_package())
    stage3c = tmp_path / "stage3c" / "real" / "DOC-1"
    stage3c.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(stage3c_generated, stage3c)
    report = Stage4APipelineService(settings).export(
        document_id="DOC-1",
        mode="real",
        stage3c_dir=stage3c,
    )
    return settings, Path(report.workbook_path or "")


def test_preflight_rejects_llm_or_immutable_column_change(tmp_path: Path) -> None:
    settings, reference = _reference_workbook(tmp_path)
    submitted = tmp_path / "filled.xlsx"
    shutil.copy2(reference, submitted)
    workbook = load_workbook(submitted)
    sheet = workbook["Samples"]
    headers = {cell.value: index for index, cell in enumerate(sheet[1], start=1)}
    sheet.cell(2, headers["llm_suggestion_reason"]).value = "tampered suggestion"
    workbook.save(submitted)

    result = LiteratureReviewRoundtripService(settings).preflight(
        document_id="DOC-1",
        workbook_content=submitted.read_bytes(),
        filename=submitted.name,
    )

    assert result.valid is False
    assert result.issue_counts["llm_suggestion_modified"] == 1


def test_preflight_accepts_empty_string_serialization(tmp_path: Path) -> None:
    settings, reference = _reference_workbook(tmp_path)
    submitted = tmp_path / "empty_strings.xlsx"
    workbook = load_workbook(reference)
    sheet = workbook["Samples"]
    headers = {cell.value: cell.column for cell in sheet[1]}
    cells = [sheet.cell(2, headers[name]) for name in ("raw_unit", "llm_suggestion_reason")]
    assert all(cell.value is None for cell in cells)
    # Reproduce an external writer's explicit empty inline string. openpyxl
    # alone normalizes an assigned empty string back to None on save/reload.
    with ZipFile(reference) as source, ZipFile(submitted, "w") as target:
        for member in source.infolist():
            data = source.read(member.filename)
            if member.filename == "xl/worksheets/sheet3.xml":
                from xml.etree import ElementTree as ET

                root = ET.fromstring(data)
                ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
                for cell in cells:
                    element = root.find(f".//{ns}c[@r='{cell.coordinate}']")
                    assert element is not None
                    for child in list(element):
                        element.remove(child)
                    element.set("t", "inlineStr")
                    ET.SubElement(ET.SubElement(element, f"{ns}is"), f"{ns}t").text = ""
                data = ET.tostring(root)
            target.writestr(member, data)
    reloaded = load_workbook(submitted)["Samples"]
    assert all(reloaded[cell.coordinate].value == "" for cell in cells)
    assert _workbook_change_issues(reference, submitted) == []
    assert _workbook_change_issues(submitted, reference) == []
    result = LiteratureReviewRoundtripService(settings).preflight(
        document_id="DOC-1", workbook_content=submitted.read_bytes(), filename=submitted.name,
    )
    assert result.valid is True


@pytest.mark.parametrize("value", [" ", 0, False, '=IF(1=1,"","")', "changed"])
@pytest.mark.parametrize("column", ["raw_unit", "llm_suggestion_reason"])
def test_blank_equivalence_still_rejects_actual_changes(
    tmp_path: Path, value: object, column: str,
) -> None:
    _settings_value, reference = _reference_workbook(tmp_path)
    submitted = tmp_path / "changed.xlsx"
    workbook = load_workbook(reference)
    sheet = workbook["Samples"]
    headers = {cell.value: cell.column for cell in sheet[1]}
    sheet.cell(2, headers[column]).value = value
    workbook.save(submitted)
    issues = _workbook_change_issues(reference, submitted)
    assert len(issues) == 1
    assert issues[0]["column"] == column


def test_roundtrip_is_append_only_valid_and_idempotent(tmp_path: Path) -> None:
    settings, reference = _reference_workbook(tmp_path)
    submitted = tmp_path / "filled.xlsx"
    shutil.copy2(reference, submitted)
    for entity_type, entity_id in (
        ("sample", "SMP-1"),
        ("formulation_fact", "FACT-1"),
        ("procedure_step", "STEP-1"),
        ("test_method", "TM-1"),
        ("measurement", "MEAS-1"),
        ("derived_feature", "DER-1"),
        ("derived_feature", "DER-2"),
    ):
        _set_decision(
            submitted,
            make_review_row_id("DOC-1", entity_type, entity_id),
            review_decision="accept",
        )
    service = LiteratureReviewRoundtripService(settings)
    preflight = service.preflight(
        document_id="DOC-1",
        workbook_content=submitted.read_bytes(),
        filename=submitted.name,
    )
    first = service.import_review(
        document_id="DOC-1",
        workbook_content=submitted.read_bytes(),
        filename=submitted.name,
    )
    second = service.import_review(
        document_id="DOC-1",
        workbook_content=submitted.read_bytes(),
        filename=submitted.name,
    )

    assert preflight.valid is True
    assert first.review_status == "reviewed_complete"
    assert first.reviewed_package_sha256 == second.reviewed_package_sha256
    assert first.revision_id == second.revision_id
    assert validate_stage4b_artifact_set(Path(first.artifact_dir))["valid"] is True
    assert (Path(first.artifact_dir) / "resume_proof.json").is_file()
    reviewed_payload = json.loads(
        (Path(first.artifact_dir) / "reviewed_document_package.json").read_text(
            encoding="utf-8"
        )
    )
    assert validate_release_readiness(reviewed_payload)["valid"] is True
    assert all(
        item["data_release_status"] == "eda_ready"
        for collection in (
            "samples",
            "test_methods",
            "measurements",
            "experiment_series",
        )
        for item in reviewed_payload.get(collection, [])
    )
    assert all(
        item["calculation_status"] == "computed"
        for item in reviewed_payload.get("derived_features", [])
    )


@pytest.mark.parametrize("sample_id", ["", "SMP-UNKNOWN", "SMP-1"])
def test_procedure_candidates_preserve_unassigned_records_through_import(
    tmp_path: Path, sample_id: str,
) -> None:
    settings, reference = _reference_workbook(tmp_path)
    submitted = tmp_path / "procedure_candidates.xlsx"
    shutil.copy2(reference, submitted)
    workbook = load_workbook(submitted)
    for sheet in workbook:
        if sheet.title == "Unresolved_Quarantined":
            continue
        headers = {cell.value: cell.column for cell in sheet[1]}
        if "review_decision" in headers:
            for row in range(2, sheet.max_row + 1):
                sheet.cell(row, headers["review_decision"]).value = "accept"
    workbook.save(submitted)
    for index in range(6):
        _set_missing_fact(
            submitted, index + 2, missing_fact_id=f"MF-PROC-{index}",
            entity_type="procedure_step", sample_id=sample_id,
            canonical_field_code="process.curing_drying", raw_value="40 C drying",
            evidence_ids="EVD-1", disposition="add_candidate",
            reviewer_comment="Omitted process step",
        )
    source_path = (
        settings.literature_v2_stage3c_root / "real/DOC-1/normalized_document_package.json"
    )
    source_before = source_path.read_bytes()
    service = LiteratureReviewRoundtripService(settings)
    result = service.preflight(
        document_id="DOC-1", workbook_content=submitted.read_bytes(), filename=submitted.name,
    )
    assert result.valid is True
    assigned = sample_id == "SMP-1"
    assert result.issue_counts.get("missing_fact_procedure_deps", 0) == (0 if assigned else 6)
    assert not any(item.get("severity") == "error" for item in result.issues)
    imported = service.import_review(
        document_id="DOC-1", workbook_content=submitted.read_bytes(), filename=submitted.name,
    )
    assert imported.review_status == ("reviewed_complete" if assigned else "reviewed_with_pending")
    assert imported.unresolved_count == (0 if assigned else 6)
    assert imported.entity_counts["procedure_steps"] == (7 if assigned else 1)
    out = Path(imported.artifact_dir)
    records = [
        json.loads(line)
        for line in (out / "review_missing_facts.jsonl").read_text().splitlines()
    ]
    assert len(records) == 6
    for record in records:
        assert record["disposition"] == "add_candidate"
        assert record["raw_value"] == "40 C drying"
        assert record["evidence_ids"] == ["EVD-1"]
        assert record["import_status"] == ("added_to_package" if assigned else "issue_only")
        if not assigned:
            assert record["eligible_for_reviewed_package"] is False
            assert record["created_entity_id"] is None
    assert source_before == source_path.read_bytes()
    assert validate_stage4b_artifact_set(out)["valid"] is True
    assert validate_release_readiness(
        json.loads((out / "reviewed_document_package.json").read_text())
    )["valid"] is True


def test_procedure_candidate_cannot_use_source_only_sample() -> None:
    from backend.domain.literature_stage4a import MissingFactRecord
    from backend.services.literature.stage4a_missing import apply_missing_fact_candidates

    source = _synthetic_package()
    reviewed = source.model_copy(deep=True)
    reviewed.samples = []
    original_procedures = reviewed.model_dump()["procedures"]
    candidate = MissingFactRecord(
        missing_fact_id="MF-REJECTED-SAMPLE", document_id="DOC-1",
        entity_type="procedure_step", sample_id="SMP-1",
        canonical_field_code="process.curing_drying", raw_value="40 C drying",
        evidence_ids=["EVD-1"], disposition="add_candidate",
    )
    package, records, issues = apply_missing_fact_candidates(reviewed, source, [candidate])
    assert package.model_dump()["procedures"] == original_procedures
    assert records[0].import_status == "issue_only"
    assert issues[0].issue_code == "missing_fact_procedure_deps"


def test_authoritative_validator_accepts_hashed_legacy_layout(tmp_path: Path) -> None:
    settings, reference = _reference_workbook(tmp_path)
    submitted = tmp_path / "filled.xlsx"
    shutil.copy2(reference, submitted)
    for entity_type, entity_id in (
        ("sample", "SMP-1"),
        ("formulation_fact", "FACT-1"),
        ("procedure_step", "STEP-1"),
        ("test_method", "TM-1"),
        ("measurement", "MEAS-1"),
    ):
        _set_decision(
            submitted,
            make_review_row_id("DOC-1", entity_type, entity_id),
            review_decision="accept",
        )
    result = LiteratureReviewRoundtripService(settings).import_review(
        document_id="DOC-1",
        workbook_content=submitted.read_bytes(),
        filename=submitted.name,
    )

    assert validate_authoritative_human_review_artifact_set(
        Path(result.artifact_dir)
    )["valid"] is True


def test_legacy_human_review_migration_is_append_only(tmp_path: Path) -> None:
    settings, reference = _reference_workbook(tmp_path)
    submitted = tmp_path / "filled.xlsx"
    shutil.copy2(reference, submitted)
    for entity_type, entity_id in (
        ("sample", "SMP-1"),
        ("formulation_fact", "FACT-1"),
        ("procedure_step", "STEP-1"),
        ("test_method", "TM-1"),
        ("measurement", "MEAS-1"),
    ):
        _set_decision(
            submitted,
            make_review_row_id("DOC-1", entity_type, entity_id),
            review_decision="accept",
        )
    service = LiteratureReviewRoundtripService(settings)
    imported = service.import_review(
        document_id="DOC-1",
        workbook_content=submitted.read_bytes(),
        filename=submitted.name,
    )
    imported_dir = Path(imported.artifact_dir)
    legacy_dir = settings.literature_v2_stage4a_root / "real" / "DOC-1" / "legacy"
    legacy_dir.mkdir(parents=True)
    names = {
        "submitted_workbook.xlsx": "review_workbook_filled.xlsx",
        "reviewed_document_package.json": "reviewed_document_package.json",
        "human_decisions.jsonl": "review_decisions.jsonl",
        "review_issues.jsonl": "review_issues.jsonl",
        "review_missing_facts.jsonl": "review_missing_facts.jsonl",
        "review_report.json": "review_report.json",
    }
    for source_name, target_name in names.items():
        shutil.copy2(imported_dir / source_name, legacy_dir / target_name)
    report_path = legacy_dir / "review_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["stage3c_package_hash"] = service._context("DOC-1")["hashes"][
        "normalized_document_package.json"
    ]
    report_path.write_text(
        json.dumps(report, ensure_ascii=False), encoding="utf-8"
    )

    migrated = service.migrate_legacy_human_review(
        document_id="DOC-1", legacy_dir=legacy_dir
    )

    migrated_dir = Path(migrated.artifact_dir)
    assert migrated.reviewed_package_sha256 == imported.reviewed_package_sha256
    assert validate_stage4b_artifact_set(migrated_dir)["valid"] is True
    assert imported_dir.is_dir()
    assert (legacy_dir / "review_workbook_filled.xlsx").is_file()
