"""Generic Stage 4B workbook round-trip boundary tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from openpyxl import load_workbook

from backend.core.config import Settings
from backend.services.literature.release import validate_release_readiness
from backend.services.literature.review_roundtrip import (
    LiteratureReviewRoundtripService,
    validate_authoritative_human_review_artifact_set,
    validate_stage4b_artifact_set,
)
from backend.services.literature.stage4a_pipeline import Stage4APipelineService
from backend.services.literature.stage4a_rows import make_review_row_id
from tests.unit.test_literature_v2_stage4a import (
    _set_decision,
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
