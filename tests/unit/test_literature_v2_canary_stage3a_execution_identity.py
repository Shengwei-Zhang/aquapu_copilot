from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from backend.llm.routing.executor import (
    _payload_hash,
    canonical_request_payload_bytes,
    canonical_request_payload_hash,
)
from backend.services.literature.canary_stage3a_execution_identity import (
    identity_changes,
    run,
    strict_single_lf_equivalence,
)


def test_public_request_hash_matches_executor_private_alias() -> None:
    payload = {"unicode": "聚氨酯", "nested": {"b": 2, "a": 1}}
    assert canonical_request_payload_hash(payload) == _payload_hash(payload)
    assert canonical_request_payload_bytes(payload).endswith(b"}")
    assert not canonical_request_payload_bytes(payload).endswith(b"\n")


@pytest.mark.parametrize(
    ("legacy", "executor", "error"),
    [
        (b'{"a":1}\r\n', b'{"a":1}', "legacy_has_crlf"),
        (b'{"a":1}\n\n', b'{"a":1}', "legacy_has_multiple_trailing_lf"),
        (b'{"a": 1}\n', b'{"a":1}', "bytes_differ_beyond_single_terminal_lf"),
        (
            '{"a":"e\u0301"}\n'.encode(),
            '{"a":"é"}'.encode(),
            "bytes_differ_beyond_single_terminal_lf",
        ),
    ],
)
def test_strict_lf_proof_rejects_other_byte_differences(
    legacy: bytes,
    executor: bytes,
    error: str,
) -> None:
    result = strict_single_lf_equivalence(legacy, executor)
    assert result["eligible"] is False
    assert error in result["errors"]


def test_strict_lf_proof_accepts_exactly_one_lf() -> None:
    executor = canonical_request_payload_bytes({"a": "聚氨酯", "b": 2})
    result = strict_single_lf_equivalence(executor + b"\n", executor)
    assert result["eligible"] is True
    assert result["removed_byte_hex"] == "0a"


@pytest.mark.parametrize(
    "mutation",
    [
        {"target_ids": ["changed"]},
        {"evidence_whitelist": ["EVD-changed"]},
        {"thinking": "enabled"},
        {"cache_key": "changed"},
    ],
)
def test_frozen_identity_changes_are_rejected(mutation: dict[str, Any]) -> None:
    original = {
        "execution_id": "E",
        "document_id": "D",
        "task_type": "task",
        "task_family": "family",
        "target_ids": ["T"],
        "context_pack_ids": ["P"],
        "evidence_whitelist": ["EVD"],
        "table_whitelist": ["TBL"],
        "prompt_version": "p1",
        "schema_version": "s1",
        "routing_version": "r1",
        "model": "m",
        "model_tier": "pro",
        "thinking": "disabled",
        "reasoning_effort": None,
        "cache_key": "cache",
    }
    rebuilt = {**original, **mutation}
    assert identity_changes(original, rebuilt)


@pytest.fixture(scope="module")
def identity_revision(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    root = tmp_path_factory.mktemp("canary-stage3a-execution-identity")
    return run(output_root=root), root


@pytest.mark.artifact_data(
    "data/real_data/literature/11_scale_readiness/canary_stage2_execution_r2/"
    "canary_stage2_r2_aggregate_ledger.json"
)
def test_all_40_migrations_are_stable_and_zero_call(
    identity_revision: tuple[dict[str, Any], Path],
) -> None:
    result, root = identity_revision
    rows = [
        json.loads(line)
        for line in (root / "request_identity_migration.jsonl").read_text().splitlines()
    ]
    proof = json.loads((root / "execution_identity_stability_proof.json").read_text())
    assert len(rows) == 40
    assert all(row["strict_byte_equivalence"]["eligible"] for row in rows)
    assert all(row["removed_byte_hex"] == "0a" for row in rows)
    assert len({row["executor_request_sha256"] for row in rows}) == 40
    assert proof["write_once_noop_proven"] is True
    assert len(set(proof["run_payload_sha256"])) == 1
    assert result["provider_calls"] == 0
    assert result["mock_calls"] == 0
    assert result["fallback_calls"] == 0
    assert result["ocr_calls"] == 0


@pytest.mark.artifact_data(
    "data/real_data/literature/11_scale_readiness/canary_stage2_execution_r2/"
    "canary_stage2_r2_aggregate_ledger.json"
)
def test_rebuild_is_a_write_once_noop(
    identity_revision: tuple[dict[str, Any], Path],
) -> None:
    first, root = identity_revision
    before = {path.name: path.read_bytes() for path in root.iterdir() if path.is_file()}
    second = run(output_root=root)
    after = {path.name: path.read_bytes() for path in root.iterdir() if path.is_file()}
    assert first == second
    assert before == after
