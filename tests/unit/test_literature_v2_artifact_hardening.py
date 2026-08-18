"""Formal/legacy corpus-v2 artifact compatibility and child validation."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from backend.core.config import Settings
from backend.domain.audit_schemas import ArtifactManifest
from backend.domain.literature_v2 import (
    ArtifactValidationStatus,
    DocumentProfile,
    ParsedDocumentArtifact,
    ParseRunSummary,
    ParseStatus,
    SourceDocument,
    SourceFormat,
    SourcePage,
)
from backend.services.artifact_manifest import ArtifactManifestService
from backend.services.literature.artifacts import (
    validate_v2_artifact_directory,
    write_v2_parsed_artifact,
)


def _artifact() -> ParsedDocumentArtifact:
    now = datetime.now(UTC)
    return ParsedDocumentArtifact(
        source_document=SourceDocument(
            document_id="DOC-FORMAL",
            original_file_name="synthetic.txt",
            relative_path="synthetic.txt",
            source_format=SourceFormat.TXT,
            sha256="a" * 64,
            file_size_bytes=9,
        ),
        profile=DocumentProfile(document_id="DOC-FORMAL", source_hash="a" * 64),
        pages=[
            SourcePage(
                document_id="DOC-FORMAL",
                page_index=0,
                native_text="synthetic",
                selected_text="synthetic",
                cleaned_text="synthetic",
                parse_status=ParseStatus.PARSED,
                source_checksum="page",
            )
        ],
        blocks=[],
        tables=[],
        corrections=[],
        summary=ParseRunSummary(
            document_id="DOC-FORMAL",
            parser_name="synthetic",
            parser_version="parser-v1",
            source_checksum="a" * 64,
            status=ParseStatus.PARSED,
            page_count=1,
            started_at=now,
            completed_at=now,
        ),
        parser_version="parser-v1",
    )


def _write(tmp_path: Path) -> Path:
    return write_v2_parsed_artifact(_artifact(), parsed_root=tmp_path / "parsed")


def _manifest(path: Path) -> dict[str, object]:
    return json.loads((path / "artifact_manifest.json").read_text(encoding="utf-8"))


def _replace_manifest(path: Path, payload: dict[str, object]) -> None:
    (path / "artifact_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def test_formal_artifact_pins_supported_versions(tmp_path: Path) -> None:
    path = _write(tmp_path)

    report = validate_v2_artifact_directory(path)

    assert report.status == ArtifactValidationStatus.VALID
    assert report.checks["source_hash_matches_source_document"]
    assert report.checks["execution_provenance_complete"]


def test_missing_required_version_is_incomplete(tmp_path: Path) -> None:
    path = _write(tmp_path)
    payload = _manifest(path)
    payload["field_dictionary_version"] = None
    _replace_manifest(path, payload)

    report = validate_v2_artifact_directory(path)

    assert report.status == ArtifactValidationStatus.INCOMPLETE


def test_unsupported_future_and_mismatched_versions_are_incompatible(
    tmp_path: Path,
) -> None:
    future = _write(tmp_path / "future")
    future_payload = _manifest(future)
    future_payload["artifact_contract_version"] = "corpus-v2-artifact-v99"
    _replace_manifest(future, future_payload)

    mismatch = _write(tmp_path / "mismatch")
    mismatch_payload = _manifest(mismatch)
    mismatch_payload["field_dictionary_version"] = "pu-literature-fields-v99"
    _replace_manifest(mismatch, mismatch_payload)

    assert validate_v2_artifact_directory(future).status == ArtifactValidationStatus.INCOMPATIBLE
    assert validate_v2_artifact_directory(mismatch).status == ArtifactValidationStatus.INCOMPATIBLE


def test_existing_v2_manifest_uses_explicit_legacy_compatibility(tmp_path: Path) -> None:
    path = _write(tmp_path)
    payload = _manifest(path)
    for key in (
        "artifact_type",
        "field_dictionary_version",
        "locator_version",
        "artifact_contract_version",
        "source_hash",
        "normalization_version",
        "execution_provenance",
        "provider_name",
        "prompt_version",
        "routing_policy_version",
    ):
        payload.pop(key, None)
    _replace_manifest(path, payload)

    report = validate_v2_artifact_directory(path)

    assert report.status == ArtifactValidationStatus.VALID_LEGACY


def test_artifact_with_frozen_gold_source_hash_is_excluded(tmp_path: Path) -> None:
    path = _write(tmp_path)

    report = validate_v2_artifact_directory(
        path,
        excluded_gold_hashes=["a" * 64],
    )

    assert report.status == ArtifactValidationStatus.EXCLUDED_GOLD


def test_missing_required_child_is_incomplete(tmp_path: Path) -> None:
    path = _write(tmp_path)
    (path / "tables.jsonl").unlink()

    report = validate_v2_artifact_directory(path)

    assert report.status == ArtifactValidationStatus.INCOMPLETE


def test_unknown_semantic_evidence_reference_is_corrupt(tmp_path: Path) -> None:
    path = _write(tmp_path)
    semantic = path / "semantic_package.json"
    semantic.write_text(
        json.dumps(
            {
                "evidence_anchors": [
                    {
                        "evidence_id": "EV-1",
                        "locator": {
                            "locator_type": "pdf_page",
                            "pdf_page_index": 0,
                        },
                    }
                ],
                "measurements": [{"evidence_ids": ["EV-MISSING"]}],
            }
        ),
        encoding="utf-8",
    )
    payload = _manifest(path)
    files = payload["files"]
    assert isinstance(files, list)
    files.append(
        {
            "relative_path": semantic.name,
            "sha256": hashlib.sha256(semantic.read_bytes()).hexdigest(),
            "record_count": 1,
        }
    )
    _replace_manifest(path, payload)

    report = validate_v2_artifact_directory(path)

    assert report.status == ArtifactValidationStatus.CORRUPT
    assert any("Unknown evidence references" in issue for issue in report.issues)


def test_child_corruption_is_visible_to_top_level_artifact_validator(
    tmp_path: Path,
) -> None:
    parsed_root = tmp_path / "parsed"
    path = write_v2_parsed_artifact(_artifact(), parsed_root=parsed_root)
    (path / "pages.jsonl").write_text('{"corrupt": true}\n', encoding="utf-8")
    config = tmp_path / "literature.yaml"
    config.write_text("gold_compatibility:\n  excluded_source_hashes: []\n", encoding="utf-8")
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        literature_v2_parsed_root=parsed_root,
        literature_v2_config=config,
        evaluation_output_dir=tmp_path / "evaluation",
    )
    manifest = ArtifactManifest(
        generated_at=datetime.now(UTC).isoformat(),
        current_schema_version=settings.current_extraction_schema_version,
        current_routing_policy_version=settings.current_routing_policy_version,
        artifacts=[],
    )

    rows = ArtifactManifestService(settings).validate(manifest)
    child = next(row for row in rows if row["check_code"] == "v2_child_artifact_status")

    assert not child["passed"]
    assert "corrupt" in child["details"]
