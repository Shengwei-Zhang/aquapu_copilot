"""Deterministic adjudication for same-locator completeness assertions."""

from __future__ import annotations

import hashlib
import json
from typing import Any

POLICY_VERSION = "same-locator-reducer-policy-v1"


def _normalized_text(value: Any) -> str | None:
    if value is None:
        return None
    return " ".join(str(value).strip().lower().split())


def semantic_identity_payload(assertion: dict[str, Any]) -> dict[str, Any]:
    """Return the chemistry-bearing identity, excluding prose and provenance."""

    return {
        "document_id": str(assertion["document_id"]),
        "canonical_sample_identity": _normalized_text(assertion.get("canonical_sample_identity")),
        "canonical_field_code": _normalized_text(assertion.get("canonical_field_code")),
        "material_identity": _normalized_text(assertion.get("material_identity")),
        "raw_value": assertion.get("raw_value"),
        "normalized_value": assertion.get("normalized_value"),
        "raw_unit": _normalized_text(assertion.get("raw_unit")),
        "normalized_unit": _normalized_text(assertion.get("normalized_unit")),
        "value_basis": _normalized_text(assertion.get("value_basis")),
        "canonical_evidence_representative": str(assertion["canonical_evidence_representative"]),
    }


def semantic_identity_key(assertion: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            semantic_identity_payload(assertion),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _conflicting_fields(
    left: dict[str, Any],
    right: dict[str, Any],
) -> list[str]:
    left_identity = semantic_identity_payload(left)
    right_identity = semantic_identity_payload(right)
    return [key for key in left_identity if left_identity[key] != right_identity[key]]


def adjudicate_same_locator(
    assertions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Classify compatible roles, duplicates, or substantive conflicts."""

    if len(assertions) != 2:
        raise ValueError("same-locator adjudication requires exactly two assertions")
    left, right = assertions
    if left.get("canonical_evidence_representative") != right.get(
        "canonical_evidence_representative"
    ):
        raise ValueError("assertions do not share one canonical evidence locator")
    roles = {str(left.get("semantic_role")), str(right.get("semantic_role"))}
    chemistry_fields = (
        "canonical_sample_identity",
        "material_identity",
        "raw_value",
        "normalized_value",
        "raw_unit",
        "normalized_unit",
        "value_basis",
        "canonical_evidence_representative",
    )
    role_chemistry_conflicts = [key for key in chemistry_fields if left.get(key) != right.get(key)]
    if roles == {"sample_mention", "formulation_fact"} and not role_chemistry_conflicts:
        return {
            "policy_version": POLICY_VERSION,
            "disposition": "compatible_multi_role_evidence",
            "formal_assertions": assertions,
            "aliases": [],
            "quarantined_assertions": [],
            "human_review_issues": [],
            "parent_execution_blocked": False,
        }
    identity_keys = [semantic_identity_key(assertion) for assertion in assertions]
    if identity_keys[0] == identity_keys[1]:
        identity = semantic_identity_payload(left)
        canonical_fingerprint = f"CANON-{identity_keys[0][:20].upper()}"
        canonical = {
            **identity,
            "semantic_role": left.get("semantic_role"),
            "assertion_fingerprint": canonical_fingerprint,
            "canonicalization_basis": "structured_semantic_identity",
        }
        return {
            "policy_version": POLICY_VERSION,
            "disposition": "duplicate_cross_child_assertion",
            "semantic_identity_key": identity_keys[0],
            "formal_assertions": [canonical],
            "aliases": [
                {
                    "assertion_fingerprint": assertion["assertion_fingerprint"],
                    "canonical_assertion_fingerprint": canonical_fingerprint,
                    "child_provenance": assertion.get("child_provenance"),
                }
                for assertion in assertions
            ],
            "quarantined_assertions": [],
            "human_review_issues": [],
            "parent_execution_blocked": False,
        }
    conflicts = _conflicting_fields(left, right)
    return {
        "policy_version": POLICY_VERSION,
        "disposition": "cross_child_same_locator_conflict",
        "formal_assertions": [],
        "aliases": [],
        "quarantined_assertions": assertions,
        "human_review_issues": [
            {
                "issue_code": "cross_child_same_locator_conflict",
                "risk_level": "high",
                "conflicting_fields": conflicts,
                "evidence_id": left["canonical_evidence_representative"],
                "requires_human_review": True,
            }
        ],
        "parent_execution_blocked": False,
    }


def parent_completed(adjudications: list[dict[str, Any]]) -> bool:
    allowed = {
        "compatible_multi_role_evidence",
        "duplicate_cross_child_assertion",
        "cross_child_same_locator_conflict",
    }
    return bool(adjudications) and all(
        row.get("disposition") in allowed and not row.get("parent_execution_blocked", False)
        for row in adjudications
    )
