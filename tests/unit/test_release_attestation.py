import hashlib
import json
from pathlib import Path

import pytest

from backend.services.artifact_manifest import ArtifactManifestService
from backend.services.release_candidate import ReleaseCandidateService

pytestmark = pytest.mark.pilot_assets


def _checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_release_attestation_binds_current_manifest() -> None:
    ReleaseCandidateService().generate()
    service = ArtifactManifestService()
    path = service.settings.evaluation_path("release_attestation.json")
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["manifest_checksum"] == _checksum(
        service.manifest_path
    )
    assert payload["release_candidate_status"] == (
        "ready_for_human_review"
    )
    assert payload["real_api_calls"] == 0
    assert payload["database_writes"] == 0
    assert payload["literature_reextracted"] is False
