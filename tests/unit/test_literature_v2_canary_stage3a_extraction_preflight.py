from __future__ import annotations

import json
from pathlib import Path

from backend.services.literature.canary_stage3a_extraction_preflight import run


def test_request_identity_mismatch_fails_before_provider(tmp_path: Path) -> None:
    result = run(output_root=tmp_path)
    assert result["status"] == "request_identity_contract_mismatch"
    assert result["identity_mismatch_units"] == 40
    assert result["cache_key_mismatches"] == 0
    assert result["route_mismatches"] == 0
    assert result["provider_calls"] == 0
    assert result["candidate_artifacts_written"] is False
    rows = [
        json.loads(line)
        for line in (
            tmp_path / "canary_stage3a_extraction_request_identity_mismatch.jsonl"
        ).read_text().splitlines()
    ]
    assert len(rows) == 40
    assert all(row["same_request_object"] for row in rows)
    assert all(row["planner_hash_matches_frozen"] for row in rows)
    assert all(not row["executor_hash_matches_frozen"] for row in rows)
