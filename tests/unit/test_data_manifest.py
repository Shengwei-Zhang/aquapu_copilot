"""Licensed source-manifest validation tests."""

import hashlib
import json
from pathlib import Path

from backend.services.data_manifest import load_manifest


def test_manifest_validates_license_path_and_checksum(tmp_path: Path) -> None:
    source = tmp_path / "dataset.csv"
    source.write_text("experiment_id\nREAL-1\n", encoding="utf-8")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "manifest_version": 1,
                "sources": [
                    {
                        "source_id": "real-open-data",
                        "kind": "experiment_dataset",
                        "title": "Open polymer data",
                        "license_name": "CC BY 4.0",
                        "redistributable": True,
                        "sha256": digest,
                        "local_path": "dataset.csv",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    manifest = load_manifest(manifest_path)
    assert manifest.sources[0].license_name == "CC BY 4.0"
