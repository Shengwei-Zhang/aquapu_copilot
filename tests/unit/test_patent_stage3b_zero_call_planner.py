from __future__ import annotations

from backend.services.literature.patent_stage3b_zero_call_planner import (
    _example_scope,
    _method_identity,
    _sample_preresolution,
    candidate_disposition,
)


def _sample(candidate_id: str, local_ref: str, *, status: str = "validated"):
    return {
        "candidate_id": candidate_id,
        "candidate_type": "sample_mention",
        "validation_status": status,
        "context_pack_id": "CTX-EXAMPLE",
        "evidence_ids": [f"EVD-{candidate_id}"],
        "depends_on_candidate_ids": [],
        "raw_payload": {
            "local_ref": local_ref,
            "sample_code_raw": None,
        },
    }


def test_example_and_comparative_samples_never_cluster() -> None:
    candidates = [
        _sample("CAND-EX1", "EX1-ADHESIVE"),
        _sample("CAND-COMP1", "COMP1-ADHESIVE"),
    ]
    dispositions = {
        row["candidate_id"]: candidate_disposition(
            row,
            packs={
                "CTX-EXAMPLE": {
                    "context_scope": "primary",
                    "categories": ["sample_definition"],
                }
            },
        )
        for row in candidates
    }

    _, mapping, canonical = _sample_preresolution(candidates, dispositions)

    assert mapping["CAND-EX1"] != mapping["CAND-COMP1"]
    assert len(canonical) == 2


def test_claim_candidate_is_excluded_even_if_validated() -> None:
    candidate = _sample("CAND-CLAIM", "SAMP-1")

    disposition = candidate_disposition(
        candidate,
        packs={
            "CTX-EXAMPLE": {
                "context_scope": "primary",
                "categories": ["claims_only"],
            }
        },
    )

    assert disposition["stage3b_preresolution_disposition"] == "excluded_claim"
    assert disposition["eligible_for_formal_relation_resolution"] is False


def test_dropped_candidate_cannot_be_revived() -> None:
    candidate = _sample("CAND-DROPPED", "EX1-ADHESIVE", status="dropped")

    disposition = candidate_disposition(
        candidate,
        packs={
            "CTX-EXAMPLE": {
                "context_scope": "primary",
                "categories": ["sample_definition"],
            }
        },
    )

    assert disposition["stage3b_preresolution_disposition"] == "excluded_dropped"
    assert disposition["provider_required"] is False


def test_unreported_measurement_is_unresolved_table_cell() -> None:
    candidate = {
        "candidate_id": "CAND-MEAS",
        "candidate_type": "measurement",
        "validation_status": "validated",
        "context_pack_id": "CTX-EXAMPLE",
        "evidence_ids": ["EVD-1"],
        "depends_on_candidate_ids": [],
        "raw_payload": {"raw_value": None, "missing_reason": "not_reported"},
    }

    disposition = candidate_disposition(
        candidate,
        packs={
            "CTX-EXAMPLE": {
                "context_scope": "primary",
                "categories": ["measurement"],
            }
        },
    )

    assert (
        disposition["stage3b_preresolution_disposition"]
        == "unresolved_table_cell"
    )
    assert disposition["eligible_for_formal_relation_resolution"] is False


def test_method_identity_includes_standard_instrument_and_value_basis() -> None:
    base = {
        "raw_payload": {
            "canonical_property_code": "adhesion.peel_180_degree",
            "conditioning_state": "dry",
            "standard": "GB/T 15254-2014",
            "instrument": "machine-a",
            "value_basis": "force_per_width",
        }
    }
    changed = {
        "raw_payload": {
            **base["raw_payload"],
            "instrument": "machine-b",
        }
    }

    assert _method_identity(base) != _method_identity(changed)


def test_example_scope_parser_distinguishes_comp_prefix() -> None:
    assert _example_scope(_sample("A", "EX2-ADHESIVE")) == "实施例2"
    assert _example_scope(_sample("B", "COMP2-ADHESIVE")) == "对比例2"
