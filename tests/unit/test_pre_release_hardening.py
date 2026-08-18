"""Deterministic formal-release hardening tests."""

from backend.domain.unified_extraction_schemas import canonical_document_package_payload
from backend.services.literature.pre_release_hardening import harden_formal_payload
from tests.unit.test_literature_v2_stage4a import _synthetic_package


def test_hardening_excludes_assessment_only_derived_and_empty_evidence() -> None:
    payload = canonical_document_package_payload(_synthetic_package())
    computed = payload["derived_features"][0]
    not_computable = dict(computed)
    not_computable.update(
        {
            "feature_id": "DER-NOT-COMPUTABLE",
            "calculation_status": "not_computable",
            "value": None,
            "unit": None,
            "missing_reason": "not_reported",
            "input_fact_ids": [],
            "input_procedure_step_ids": [],
        }
    )
    payload["derived_features"].append(not_computable)
    empty = dict(payload["evidence_anchors"][0])
    empty["evidence_id"] = "EVD-EMPTY"
    empty["source_quote"] = ""
    payload["evidence_anchors"].append(empty)
    payload["formulation_facts"][0]["evidence_ids"].append("EVD-EMPTY")

    hardened, report = harden_formal_payload(
        payload,
        review_authority="human_roundtrip",
    )

    assert [item["feature_id"] for item in hardened["derived_features"]] == [
        computed["feature_id"]
    ]
    assert "EVD-EMPTY" not in {
        item["evidence_id"] for item in hardened["evidence_anchors"]
    }
    assert "EVD-EMPTY" not in hardened["formulation_facts"][0]["evidence_ids"]
    assert report["semantic_fact_fields_changed"] is False
    assert report["formal_validation"]["valid"] is True
