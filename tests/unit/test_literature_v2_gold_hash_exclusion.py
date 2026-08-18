"""Frozen Gold exclusion follows source bytes, not names, paths, or metadata."""

from pathlib import Path

from backend.domain.literature_v2 import (
    CorpusManifestEntry,
    DocumentLanguage,
    DocumentType,
    GoldCompatibilityConfig,
    ManifestStatus,
    SourceFormat,
)
from backend.services.literature.corpus_manifest import (
    discover_corpus_entries,
    load_literature_v2_config,
    validate_manifest,
    write_manifest,
)
from backend.services.literature.parsers.base import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _config(gold_hash: str):
    config = load_literature_v2_config(PROJECT_ROOT / "config/literature_extraction_v2.yaml")
    return config.model_copy(
        update={
            "gold_compatibility": GoldCompatibilityConfig(
                excluded_document_ids=["LIT-FROZENGOLD01"],
                excluded_source_hashes=[gold_hash],
            )
        }
    )


def _entry(path: Path, root: Path, document_id: str, **metadata: object):
    return CorpusManifestEntry(
        document_id=document_id,
        original_file_name=path.name,
        relative_path=path.relative_to(root).as_posix(),
        sha256=sha256_file(path),
        file_size_bytes=path.stat().st_size,
        language=metadata.get("language", DocumentLanguage.EN),
        document_type=metadata.get("document_type", DocumentType.JOURNAL_ARTICLE),
        status=ManifestStatus.PENDING,
        source_format=SourceFormat.MARKDOWN,
    )


def _validate_one(
    tmp_path: Path,
    source: Path,
    document_id: str,
    config,
    **metadata: object,
) -> set[str]:
    manifest = tmp_path / f"{document_id}.csv"
    write_manifest(
        manifest,
        [_entry(source, tmp_path, document_id, **metadata)],
    )
    report, _ = validate_manifest(
        manifest_path=manifest,
        corpus_root=tmp_path,
        config=config,
        project_root=tmp_path,
    )
    return {issue.code for issue in report.issues}


def test_renamed_copied_and_reidentified_gold_bytes_remain_excluded(
    tmp_path: Path,
) -> None:
    content = b"# frozen synthetic Gold bytes\n"
    original = tmp_path / "original.md"
    renamed = tmp_path / "renamed.md"
    copied = tmp_path / "another" / "copied.md"
    original.write_bytes(content)
    renamed.write_bytes(content)
    copied.parent.mkdir()
    copied.write_bytes(content)
    config = _config(sha256_file(original))

    renamed_codes = _validate_one(tmp_path, renamed, "LIT-RENAMED0001", config)
    copied_codes = _validate_one(tmp_path, copied, "PAT-COPIED00001", config)
    reidentified_codes = _validate_one(
        tmp_path,
        original,
        "THS-DIFFERENT01",
        config,
        language=DocumentLanguage.ZH,
        document_type=DocumentType.MASTER_THESIS,
    )

    assert "gold_source_hash_excluded" in renamed_codes
    assert "gold_source_hash_excluded" in copied_codes
    assert "gold_source_hash_excluded" in reidentified_codes


def test_duplicate_gold_content_with_different_metadata_is_excluded_in_discovery(
    tmp_path: Path,
) -> None:
    source = tmp_path / "metadata-changed.md"
    source.write_bytes(b"same frozen bytes")
    config = _config(sha256_file(source))

    proposed, _ = discover_corpus_entries(
        corpus_root=tmp_path,
        config=config,
        existing_entries=[],
    )

    assert len(proposed) == 1
    assert proposed[0].status == ManifestStatus.EXCLUDED_GOLD


def test_genuinely_different_bytes_are_not_excluded(tmp_path: Path) -> None:
    gold = tmp_path / "gold.md"
    different = tmp_path / "different.md"
    gold.write_bytes(b"frozen bytes")
    different.write_bytes(b"genuinely different bytes")
    config = _config(sha256_file(gold))

    codes = _validate_one(tmp_path, different, "LIT-DIFFERENT01", config)

    assert "gold_source_hash_excluded" not in codes
