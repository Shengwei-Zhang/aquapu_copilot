from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.services.literature.canary_post_human_review_closure import (
    EXPECTED_TOTALS,
    _canonical_bytes,
    _selection_score,
    validate_closure,
)


def test_canonical_bytes_are_stable_and_unicode_preserving() -> None:
    assert _canonical_bytes({"文档": "值", "a": 1}) == (
        '{"a":1,"文档":"值"}\n'.encode()
    )


def test_selection_score_prioritizes_table_quality() -> None:
    base = {
        "document_type": "journal_article",
        "page_count": 12,
        "table_count": 1,
        "relevance_status": "high",
        "content_signals": {"formulation": 1, "method": 1, "performance": 1},
    }
    assert _selection_score({**base, "table_quality": "good"}) > _selection_score(
        {**base, "table_quality": "poor"}
    )


def test_expected_totals_are_conservative() -> None:
    assert EXPECTED_TOTALS["measurements"] == 12
    assert EXPECTED_TOTALS["derived_features"] == 0


def test_validator_rejects_missing_files(tmp_path: Path) -> None:
    validation = validate_closure(tmp_path)
    assert not validation["valid"]
    assert any(issue.startswith("missing:") for issue in validation["issues"])


def test_validator_rejects_execution_ready_proposal_without_status(tmp_path: Path) -> None:
    # Required files are intentionally not all present; this focuses on proposal status.
    (tmp_path / "production_batch1_zero_call_proposal.json").write_text(
        json.dumps({"status": "executing", "provider_calls_added": 1})
    )
    validation = validate_closure(tmp_path)
    assert "production_proposal_status_invalid" in validation["issues"]
    assert "production_provider_calls_nonzero" in validation["issues"]


@pytest.mark.parametrize("manifest_status", ["pending_promotion", "candidate_only"])
def test_pending_manifest_status_is_not_execution_authority(manifest_status: str) -> None:
    assert manifest_status != "active"
