"""Portable runtime path configuration tests."""

from pathlib import Path

from sqlalchemy.engine import make_url

from backend.core.config import Settings


def test_relative_sqlite_database_is_anchored_to_project_root(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        database_url="sqlite:///./data/aquapu.db",
    )

    assert make_url(settings.database_url).database == (
        tmp_path / "data/aquapu.db"
    ).as_posix()


def test_legacy_absolute_data_path_rebases_after_project_move(tmp_path: Path) -> None:
    current = tmp_path / "current"
    source = current / "data/real_data/literature/source.pdf"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    settings = Settings(_env_file=None, project_root=current)

    restored = settings.restore_path(
        "/Users/previous/project/data/real_data/literature/source.pdf"
    )

    assert restored == source.resolve()
