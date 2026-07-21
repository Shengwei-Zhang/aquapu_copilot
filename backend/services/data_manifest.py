"""Load and validate licensed data-source manifests."""

import hashlib
import json
from pathlib import Path

from backend.core.exceptions import ImportFileError
from backend.domain.data_sources import DataSourceEntry, DataSourceManifest


def load_manifest(path: Path) -> DataSourceManifest:
    """Validate manifest structure, licenses, local paths, and checksums."""

    try:
        manifest = DataSourceManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ImportFileError(f"Invalid data-source manifest: {exc}") from exc
    root = path.parent.resolve()
    seen_ids: set[str] = set()
    for source in manifest.sources:
        if source.source_id in seen_ids:
            raise ImportFileError(f"Duplicate source_id '{source.source_id}'.")
        seen_ids.add(source.source_id)
        if not source.license_name.strip() or source.license_name.lower() == "unknown":
            raise ImportFileError(f"Source '{source.source_id}' has no usable license.")
        local_path = (root / source.local_path).resolve()
        if not local_path.is_relative_to(root):
            raise ImportFileError(f"Source '{source.source_id}' escapes the manifest directory.")
        if not local_path.is_file():
            raise ImportFileError(f"Source file does not exist: {local_path}.")
        digest = hashlib.sha256(local_path.read_bytes()).hexdigest()
        if digest.lower() != source.sha256.lower():
            raise ImportFileError(f"Checksum mismatch for source '{source.source_id}'.")
    return manifest


def require_redistributable(source: DataSourceEntry) -> None:
    """Prevent a public build from packaging restricted source content."""

    if not source.redistributable:
        raise ImportFileError(
            f"Source '{source.source_id}' is not approved for public redistribution."
        )
