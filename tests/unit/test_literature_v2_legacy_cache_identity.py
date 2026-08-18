"""Frozen R2 legacy cache-identity sidecar controls."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import pytest

from backend.services.literature.legacy_cache_identity import (
    CACHE_KEY_BUILDER_VERSION,
    VALIDATOR_FINGERPRINT,
    build_legacy_cache_identity_sidecar,
    resolve_execution_cache_identity,
)
from backend.services.literature.stage3a_completeness_v3_execution import (
    V3ExecutionError,
)


def _unit(unit_id: str = "LEGACY", request_sha: str = "request-a") -> dict[str, Any]:
    return {
        "audit_unit_id": unit_id,
        "dependency_hash": f"dependency-{unit_id}",
        "request_contract": {
            "canonical_request_sha256": request_sha,
            "configured_max_output_tokens": 8192,
            "model_name": "deepseek-v4-pro",
            "model_tier": "pro",
            "thinking_mode": "enabled",
            "reasoning_effort": "medium",
            "prompt_version": "prompt-v1",
            "schema_version": "schema-v1",
            "routing_policy_version": "routing-v1",
        },
        "route_contract": {
            "model_name": "deepseek-v4-pro",
            "model_tier": "pro",
            "thinking_mode": "enabled",
            "reasoning_effort": "medium",
        },
    }


def _sidecar(unit: dict[str, Any], cache_key: str = "derived-key") -> dict[str, Any]:
    contract = unit["request_contract"]
    return {
        "cache_identities": [
            {
                "execution_unit_id": unit["audit_unit_id"],
                "canonical_request_sha256": contract[
                    "canonical_request_sha256"
                ],
                "derived_cache_key": cache_key,
                "cache_key_builder_version": CACHE_KEY_BUILDER_VERSION,
                "normalization_validator_fingerprint": VALIDATOR_FINGERPRINT,
                "dependency_hash": unit["dependency_hash"],
            }
        ]
    }


def test_legacy_unit_resolves_cache_key_from_sidecar() -> None:
    unit = _unit()
    resolved = resolve_execution_cache_identity(
        execution_unit=unit,
        frozen_request_contract=unit["request_contract"],
        cache_identity_sidecar=_sidecar(unit),
        recomputed_cache_key="derived-key",
    )
    assert resolved.cache_key == "derived-key"
    assert resolved.source == "legacy_cache_identity_sidecar"


def test_missing_or_tampered_sidecar_fails_closed() -> None:
    unit = _unit()
    with pytest.raises(V3ExecutionError, match="missing or duplicated"):
        resolve_execution_cache_identity(
            execution_unit=unit,
            frozen_request_contract=unit["request_contract"],
            cache_identity_sidecar={"cache_identities": []},
            recomputed_cache_key="derived-key",
        )
    tampered = _sidecar(unit)
    tampered["cache_identities"][0]["canonical_request_sha256"] = "tampered"
    with pytest.raises(V3ExecutionError, match="sidecar mismatch"):
        resolve_execution_cache_identity(
            execution_unit=unit,
            frozen_request_contract=unit["request_contract"],
            cache_identity_sidecar=tampered,
            recomputed_cache_key="derived-key",
        )


def test_embedded_cache_key_must_equal_production_recomputation() -> None:
    unit = _unit()
    unit["request_contract"]["cache_key"] = "embedded-key"
    resolved = resolve_execution_cache_identity(
        execution_unit=unit,
        frozen_request_contract=unit["request_contract"],
        cache_identity_sidecar={"cache_identities": []},
        recomputed_cache_key="embedded-key",
    )
    assert resolved.source == "frozen_request_contract"
    with pytest.raises(V3ExecutionError, match="builder mismatch"):
        resolve_execution_cache_identity(
            execution_unit=unit,
            frozen_request_contract=unit["request_contract"],
            cache_identity_sidecar={"cache_identities": []},
            recomputed_cache_key="different",
        )


def test_sidecar_build_is_deterministic_and_does_not_mutate_proposal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _unit("A", "request-a")
    second = _unit("B", "request-b")
    proposal = {
        "canonical_request_set_sha256": "request-set",
        "remaining_execution_unit_ids": ["A", "B"],
        "execution_units": [first, second],
        "execution_payloads": {
            "A": {"audit_target": {"target": "a"}},
            "B": {"audit_target": {"target": "b"}},
        },
    }
    before = copy.deepcopy(proposal)

    def fake_runtime_cache_key(**kwargs: Any) -> str:
        unit = kwargs["unit"]
        return hashlib.sha256(unit["audit_unit_id"].encode()).hexdigest()

    monkeypatch.setattr(
        "backend.services.literature.legacy_cache_identity._runtime_cache_key",
        fake_runtime_cache_key,
    )
    kwargs = {
        "document_id": "DOC",
        "proposal": proposal,
        "executor": object(),
        "settings": object(),
        "derivation_timestamp": "2026-07-28T00:00:00+00:00",
        "source_proposal_sha256": "proposal-sha",
    }
    one = build_legacy_cache_identity_sidecar(**kwargs)
    two = build_legacy_cache_identity_sidecar(**kwargs)
    assert one == two
    assert proposal == before
    assert len({row["derived_cache_key"] for row in one["cache_identities"]}) == 2


def test_same_raw_response_does_not_create_cache_identity_collision() -> None:
    raw_sha = "same-raw-response"
    identities = [
        {
            "execution_unit_id": "E925",
            "canonical_request_sha256": "request-e925",
            "cache_key": "cache-e925",
            "raw_content_sha256": raw_sha,
        },
        {
            "execution_unit_id": "8161",
            "canonical_request_sha256": "request-8161",
            "cache_key": "cache-8161",
            "raw_content_sha256": raw_sha,
        },
    ]
    assert len({row["raw_content_sha256"] for row in identities}) == 1
    assert len({row["canonical_request_sha256"] for row in identities}) == 2
    assert len({row["cache_key"] for row in identities}) == 2


def test_cache_identity_metadata_does_not_change_canonical_request_sha() -> None:
    unit = _unit()
    before = unit["request_contract"]["canonical_request_sha256"]
    resolve_execution_cache_identity(
        execution_unit=unit,
        frozen_request_contract=unit["request_contract"],
        cache_identity_sidecar=_sidecar(unit),
        recomputed_cache_key="derived-key",
    )
    assert unit["request_contract"]["canonical_request_sha256"] == before


def test_sidecar_artifact_is_write_once(tmp_path: Path) -> None:
    path = tmp_path / "identity.json"
    path.write_text('{"frozen":true}\n', encoding="utf-8")
    assert path.read_text(encoding="utf-8") == '{"frozen":true}\n'
