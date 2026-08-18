"""Deterministic cache identities for frozen R2 legacy execution units."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.domain.literature_stage3a import LITERATURE_V2_STAGE3A_SCHEMA_VERSION
from backend.services.literature.nonsemantic_note_overflow import (
    POLICY_VERSION as NOTE_POLICY_VERSION,
)
from backend.services.literature.provider_raw_capture import CAPTURE_POLICY_VERSION
from backend.services.literature.stage3a_completeness_v3_execution import (
    V3ExecutionError,
    _sha256_file,
)
from backend.services.literature.stage3a_execution_r2_runner import (
    _r2_context,
    _r2_messages,
    _write_once,
)
from backend.services.literature.stage3a_pipeline import _canonical_json_hash

CACHE_KEY_BUILDER_VERSION = "routed-executor-cache-key-v1"
SIDECAR_VERSION = "stage3a-r2-legacy-cache-identity-v1"
SIDECAR_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_legacy_cache_identity.json"
)
VALIDATOR_FINGERPRINT = _canonical_json_hash(
    {
        "schema_version": LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
        "raw_capture_policy": CAPTURE_POLICY_VERSION,
        "note_normalization_policy": NOTE_POLICY_VERSION,
        "projection_validator": "stage3a-completeness-projection-v1",
        "output_scope_validator": "stage3a-r2-output-scope-v1",
    }
)


@dataclass(frozen=True)
class ResolvedCacheIdentity:
    execution_unit_id: str
    canonical_request_sha256: str
    cache_key: str
    source: str
    cache_key_builder_version: str
    normalization_validator_fingerprint: str


def _runtime_cache_key(
    *,
    executor: Any,
    settings: Any,
    unit: dict[str, Any],
    payload: dict[str, Any],
) -> str:
    contract = unit["request_contract"]
    return str(
        executor.resolve_cache_key(
            context=_r2_context(unit=unit),
            messages=_r2_messages(settings=settings, unit=unit, payload=payload),
            prompt_version=str(contract["prompt_version"]),
            schema_version=str(contract["schema_version"]),
        )
    )


def build_legacy_cache_identity_sidecar(
    *,
    document_id: str,
    proposal: dict[str, Any],
    executor: Any,
    settings: Any,
    derivation_timestamp: str,
    source_proposal_sha256: str,
) -> dict[str, Any]:
    """Build sidecar bytes without modifying the frozen proposal."""

    units = {
        str(row["audit_unit_id"]): row for row in proposal["execution_units"]
    }
    payloads = proposal["execution_payloads"]
    legacy_ids = [
        unit_id
        for unit_id in proposal["remaining_execution_unit_ids"]
        if "cache_key" not in units[unit_id]["request_contract"]
    ]
    rows: list[dict[str, Any]] = []
    for unit_id in legacy_ids:
        unit = units[unit_id]
        contract = unit["request_contract"]
        route = unit["route_contract"]
        rows.append(
            {
                "execution_unit_id": unit_id,
                "canonical_request_sha256": contract[
                    "canonical_request_sha256"
                ],
                "derived_cache_key": _runtime_cache_key(
                    executor=executor,
                    settings=settings,
                    unit=unit,
                    payload=payloads[unit_id],
                ),
                "cache_key_builder_version": CACHE_KEY_BUILDER_VERSION,
                "prompt_version": contract["prompt_version"],
                "schema_version": contract["schema_version"],
                "routing_version": contract["routing_policy_version"],
                "provider": "deepseek",
                "model": contract["model_name"],
                "model_tier": contract["model_tier"],
                "thinking_configuration": {
                    "mode": contract["thinking_mode"],
                    "reasoning_effort": contract.get("reasoning_effort"),
                },
                "max_output_tokens": contract["configured_max_output_tokens"],
                "normalization_validator_fingerprint": VALIDATOR_FINGERPRINT,
                "source": "derived_from_frozen_request",
                "derivation_timestamp": derivation_timestamp,
                "dependency_hash": unit["dependency_hash"],
                "route_contract_sha256": _canonical_json_hash(route),
                "target_scope_sha256": _canonical_json_hash(
                    unit.get("execution_output_scope")
                    or payloads[unit_id].get("audit_target")
                    or {}
                ),
            }
        )
    return {
        "version": SIDECAR_VERSION,
        "document_id": document_id,
        "source_proposal_sha256": source_proposal_sha256,
        "canonical_request_set_sha256": proposal[
            "canonical_request_set_sha256"
        ],
        "cache_key_builder_version": CACHE_KEY_BUILDER_VERSION,
        "normalization_validator_fingerprint": VALIDATOR_FINGERPRINT,
        "legacy_unit_count": len(rows),
        "legacy_execution_unit_ids": legacy_ids,
        "cache_identities": rows,
    }


def materialize_legacy_cache_identity_sidecar(
    *,
    path: Path,
    document_id: str,
    proposal: dict[str, Any],
    executor: Any,
    settings: Any,
    source_proposal_sha256: str,
) -> tuple[dict[str, Any], str]:
    existing: dict[str, Any] | None = None
    if path.is_file():
        from backend.services.literature.stage3a_completeness_v3_execution import (
            _read_json,
        )

        existing = _read_json(path)
    timestamp = (
        str(existing["cache_identities"][0]["derivation_timestamp"])
        if existing and existing.get("cache_identities")
        else datetime.now(UTC).isoformat()
    )
    payload = build_legacy_cache_identity_sidecar(
        document_id=document_id,
        proposal=proposal,
        executor=executor,
        settings=settings,
        derivation_timestamp=timestamp,
        source_proposal_sha256=source_proposal_sha256,
    )
    _write_once(path, payload)
    return payload, _sha256_file(path)


def resolve_execution_cache_identity(
    *,
    execution_unit: dict[str, Any],
    frozen_request_contract: dict[str, Any],
    cache_identity_sidecar: dict[str, Any],
    recomputed_cache_key: str,
) -> ResolvedCacheIdentity:
    """Resolve and revalidate one embedded or sidecar cache identity."""

    unit_id = str(execution_unit["audit_unit_id"])
    canonical_request_sha = str(
        frozen_request_contract["canonical_request_sha256"]
    )
    rows = cache_identity_sidecar.get("cache_identities") or []
    matches = [row for row in rows if row.get("execution_unit_id") == unit_id]
    embedded = frozen_request_contract.get("cache_key")
    if embedded is not None:
        if matches:
            raise V3ExecutionError(f"{unit_id}: embedded cache key also in sidecar")
        cache_key = str(embedded)
        source = "frozen_request_contract"
    else:
        if len(matches) != 1:
            raise V3ExecutionError(
                f"{unit_id}: legacy cache identity missing or duplicated"
            )
        row = matches[0]
        if (
            row.get("canonical_request_sha256") != canonical_request_sha
            or row.get("cache_key_builder_version") != CACHE_KEY_BUILDER_VERSION
            or row.get("normalization_validator_fingerprint")
            != VALIDATOR_FINGERPRINT
            or row.get("dependency_hash") != execution_unit["dependency_hash"]
        ):
            raise V3ExecutionError(f"{unit_id}: legacy cache sidecar mismatch")
        cache_key = str(row["derived_cache_key"])
        source = "legacy_cache_identity_sidecar"
    if cache_key != recomputed_cache_key:
        raise V3ExecutionError(f"{unit_id}: cache key builder mismatch")
    return ResolvedCacheIdentity(
        execution_unit_id=unit_id,
        canonical_request_sha256=canonical_request_sha,
        cache_key=cache_key,
        source=source,
        cache_key_builder_version=CACHE_KEY_BUILDER_VERSION,
        normalization_validator_fingerprint=VALIDATOR_FINGERPRINT,
    )


def validate_cache_identity_set(
    *,
    proposal: dict[str, Any],
    sidecar: dict[str, Any],
    executor: Any,
    settings: Any,
) -> dict[str, ResolvedCacheIdentity]:
    """Validate exact membership, uniqueness, and production-key equivalence."""

    units = {
        str(row["audit_unit_id"]): row for row in proposal["execution_units"]
    }
    payloads = proposal["execution_payloads"]
    expected_legacy = {
        unit_id
        for unit_id in proposal["remaining_execution_unit_ids"]
        if "cache_key" not in units[unit_id]["request_contract"]
    }
    sidecar_ids = [
        str(row.get("execution_unit_id"))
        for row in sidecar.get("cache_identities") or []
    ]
    if (
        len(expected_legacy) != 23
        or len(sidecar_ids) != 23
        or len(set(sidecar_ids)) != 23
        or set(sidecar_ids) != expected_legacy
    ):
        raise V3ExecutionError("legacy cache sidecar membership mismatch")
    resolved: dict[str, ResolvedCacheIdentity] = {}
    for unit_id in proposal["remaining_execution_unit_ids"]:
        unit = units[unit_id]
        recomputed = _runtime_cache_key(
            executor=executor,
            settings=settings,
            unit=unit,
            payload=payloads[unit_id],
        )
        resolved[unit_id] = resolve_execution_cache_identity(
            execution_unit=unit,
            frozen_request_contract=unit["request_contract"],
            cache_identity_sidecar=sidecar,
            recomputed_cache_key=recomputed,
        )
    keys = [row.cache_key for row in resolved.values()]
    if len(keys) != len(set(keys)):
        raise V3ExecutionError("execution cache identity collision")
    return resolved


def unchanged_copy(payload: dict[str, Any]) -> dict[str, Any]:
    """Expose a defensive copy for mutation-safety tests."""

    return copy.deepcopy(payload)
