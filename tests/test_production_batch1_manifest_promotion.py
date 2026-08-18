from __future__ import annotations

from backend.services.literature.production_batch1_manifest_promotion import (
    ALLOWED_DOCUMENTS,
    ORIGINAL_LIMITS,
    WAVES,
    _canonical_bytes,
    _planned_units,
)


def test_wave_partition_is_exact() -> None:
    flattened = [document_id for wave in WAVES.values() for document_id in wave]
    assert sorted(flattened) == sorted(ALLOWED_DOCUMENTS)
    assert len(flattened) == len(set(flattened)) == 7


def test_thesis_is_isolated_in_wave3() -> None:
    assert WAVES["wave3"] == ("LIT-75B95F7E59B0",)


def test_original_budget_is_not_expanded() -> None:
    assert ORIGINAL_LIMITS == {
        "max_new_calls": 126,
        "max_new_input_tokens": 1_691_550,
        "max_new_output_tokens": 291_600,
        "cumulative_calls": 354,
        "cumulative_input_tokens": 3_984_080,
        "cumulative_output_tokens": 747_793,
    }


def test_planned_units_are_not_provider_ready() -> None:
    candidates = {
        "DOC-1": {
            "estimated_stage_calls": {"stage2": 1},
            "source_sha256": "a" * 64,
            "recommended_routing_profile": "test",
        }
    }
    units = _planned_units(candidates, "wave1", ("DOC-1",))
    assert len(units) == 1
    assert units[0]["provider_ready"] is False
    assert units[0]["actual_request_sha256"] is None


def test_canonical_bytes_stable() -> None:
    assert _canonical_bytes({"b": 2, "a": 1}) == b'{"a":1,"b":2}\n'
