"""Hard-bound recommendation constraint tests."""

from backend.domain.recommendations import RecommendationRequest
from backend.services.recommendation_service import validate_candidate


def _request(*, allow_crosslinker: bool = False) -> RecommendationRequest:
    return RecommendationRequest(
        substrate_a="PVC",
        substrate_b="textile",
        approved_polyols=["Polyester-2000"],
        approved_diisocyanates=["IPDI"],
        allow_crosslinker=allow_crosslinker,
        minimum_solid_content_pct=35,
        candidate_pool_size=100,
    )


def test_constraint_engine_rejects_unapproved_and_crosslinked_candidate() -> None:
    candidate = {
        "polyol": "Unapproved Polyol",
        "diisocyanate": "IPDI",
        "nco_oh_ratio": 1.5,
        "polyol_wt_pct": 25.0,
        "diisocyanate_wt_pct": 15.0,
        "internal_emulsifier_wt_pct": 2.0,
        "chain_extender_wt_pct": 1.0,
        "crosslinker_wt_pct": 2.0,
    }

    violations = validate_candidate(
        candidate,
        _request(),
        {"nco_oh_ratio": (1.1, 1.8)},
    )

    assert "Polyol is not in the approved list." in violations
    assert "Crosslinker is not allowed." in violations


def test_constraint_engine_accepts_bounded_candidate() -> None:
    candidate = {
        "polyol": "Polyester-2000",
        "diisocyanate": "IPDI",
        "nco_oh_ratio": 1.5,
        "polyol_wt_pct": 25.0,
        "diisocyanate_wt_pct": 15.0,
        "internal_emulsifier_wt_pct": 2.0,
        "chain_extender_wt_pct": 1.0,
        "crosslinker_wt_pct": 0.0,
    }

    assert (
        validate_candidate(
            candidate,
            _request(),
            {"nco_oh_ratio": (1.1, 1.8)},
        )
        == []
    )
