"""Manifest contract, stable-ID, duplicate, and compatibility tests."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.domain.literature_v2 import (
    CorpusManifestEntry,
    DocumentLanguage,
    DocumentType,
    ManifestStatus,
    SourceFormat,
)
from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.services.literature.corpus_manifest import (
    discover_corpus_entries,
    load_literature_v2_config,
    stable_document_id,
    validate_manifest,
    write_manifest,
)
from backend.services.literature.parsers.base import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_stable_document_id_uses_type_prefix_and_hash() -> None:
    digest = "12ab34cd56ef" + "0" * 52

    assert stable_document_id(DocumentType.PATENT, digest) == "PAT-12AB34CD56EF"
    assert stable_document_id(DocumentType.MASTER_THESIS, digest) == "THS-12AB34CD56EF"


def test_discovery_preserves_existing_id_after_rename(tmp_path: Path) -> None:
    corpus_root = tmp_path / "corpus"
    corpus_root.mkdir()
    renamed = corpus_root / "renamed.md"
    renamed.write_text("# Synthetic\n", encoding="utf-8")
    digest = sha256_file(renamed)
    existing = _entry(
        document_id="PAT-CUSTOM000001",
        relative_path="old-name.md",
        digest=digest,
        size=renamed.stat().st_size,
        document_type=DocumentType.PATENT,
        source_format=SourceFormat.MARKDOWN,
    )

    proposed, _ = discover_corpus_entries(
        corpus_root=corpus_root,
        config=_config(),
        existing_entries=[existing],
    )

    assert len(proposed) == 1
    assert proposed[0].document_id == existing.document_id
    assert proposed[0].relative_path == "renamed.md"


def test_discovery_collapses_duplicate_sha_without_new_id(tmp_path: Path) -> None:
    corpus_root = tmp_path / "corpus"
    corpus_root.mkdir()
    (corpus_root / "first.txt").write_text("same synthetic content", encoding="utf-8")
    (corpus_root / "second.txt").write_text("same synthetic content", encoding="utf-8")

    proposed, duplicates = discover_corpus_entries(
        corpus_root=corpus_root,
        config=_config(),
        existing_entries=[],
    )

    assert len(proposed) == 1
    assert proposed[0].document_id.startswith("UNK-")
    assert sum(len(paths) for paths in duplicates.values()) == 1


def test_validate_manifest_checks_parent_and_gold_exclusion(tmp_path: Path) -> None:
    corpus_root = tmp_path / "corpus"
    corpus_root.mkdir()
    source = corpus_root / "gold.txt"
    source.write_text("synthetic", encoding="utf-8")
    entry = _entry(
        document_id="LIT-BF8CB545F1A3",
        relative_path=source.name,
        digest=sha256_file(source),
        size=source.stat().st_size,
        parent_document_id="LIT-MISSING00001",
    )
    manifest = corpus_root / "01_manifest" / "corpus_manifest.csv"
    write_manifest(manifest, [entry])

    report, _ = validate_manifest(
        manifest_path=manifest,
        corpus_root=corpus_root,
        config=_config(),
        project_root=tmp_path,
    )

    codes = {issue.code for issue in report.issues}
    assert not report.valid
    assert "gold_document_excluded" in codes
    assert "parent_document_missing" in codes


def test_manifest_rejects_absolute_source_path() -> None:
    with pytest.raises(ValidationError):
        _entry(
            document_id="UNK-12AB34CD56EF",
            relative_path="/tmp/source.txt",
            digest="1" * 64,
            size=1,
        )


def test_old_document_package_json_remains_readable() -> None:
    payload = {
        "package_id": "PKG-LEGACY",
        "root_dir": ".",
        "document": {
            "document_id": "LIT-LEGACY",
            "filename": "legacy.pdf",
            "source_path": "legacy.pdf",
            "sha256": "0" * 64,
            "language": "en",
            "document_type": "journal_article",
            "page_count": 1,
        },
    }

    package = DocumentPackage.model_validate(payload)

    assert package.package_id == "PKG-LEGACY"
    assert package.samples == []
    assert package.measurements == []


def _config():
    return load_literature_v2_config(PROJECT_ROOT / "config/literature_extraction_v2.yaml")


def _entry(
    *,
    document_id: str,
    relative_path: str,
    digest: str,
    size: int,
    document_type: DocumentType = DocumentType.UNKNOWN,
    source_format: SourceFormat = SourceFormat.TXT,
    parent_document_id: str | None = None,
) -> CorpusManifestEntry:
    return CorpusManifestEntry(
        document_id=document_id,
        original_file_name=Path(relative_path).name,
        relative_path=relative_path,
        sha256=digest,
        file_size_bytes=size,
        language=DocumentLanguage.UNKNOWN,
        document_type=document_type,
        parent_document_id=parent_document_id,
        status=ManifestStatus.PENDING,
        source_format=source_format,
    )
