import json
from pathlib import Path

import pytest

from backend.services.literature.production_expansion_pre_scale_r2_product_closure_r1 import (
    ProductClosureError,
    _entity_counts,
    _write_once_json,
)


def test_entity_counts_use_procedure_steps_not_containers() -> None:
    package = {
        "samples": [{"sample_id": "S1"}],
        "formulation_facts": [{"fact_id": "F1"}],
        "procedures": [
            {"procedure_id": "P1", "steps": [{"step_id": "A"}, {"step_id": "B"}]}
        ],
        "test_methods": [{"test_method_id": "T1"}],
        "measurements": [{"measurement_id": "M1"}],
        "derived_features": [],
        "experiment_series": [],
    }

    counts = _entity_counts(package)

    assert counts["procedures"] == 1
    assert counts["procedure_steps"] == 2
    assert counts["formal_entities"] == 6


def test_write_once_json_accepts_identical_payload(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.json"

    _write_once_json(artifact, {"value": "原文", "count": 1})
    original = artifact.read_bytes()
    _write_once_json(artifact, {"count": 1, "value": "原文"})

    assert artifact.read_bytes() == original
    assert json.loads(original) == {"count": 1, "value": "原文"}


def test_write_once_json_rejects_changed_payload(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.json"
    _write_once_json(artifact, {"value": 1})

    with pytest.raises(ProductClosureError, match="write-once artifact mismatch"):
        _write_once_json(artifact, {"value": 2})
