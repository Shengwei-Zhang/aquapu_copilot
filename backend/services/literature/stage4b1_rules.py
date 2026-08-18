"""Deterministic patent/thesis isolation helpers for Stage 4B-1 pilots."""

from __future__ import annotations

import hashlib
import math
import random
import re
from typing import Any

_CLAIMS = re.compile(r"(权利要求|claims?\b)", re.I)
_SECONDARY = re.compile(
    r"(摘要|发明内容|文献综述|参考文献|总结与展望|结论|abstract|references?)",
    re.I,
)
_INHERIT = re.compile(
    r"(其余同实施例|按实施例.+方法|除.+外.?其余相同|制备方法同上一章)",
)


def is_claims_context(text: str) -> bool:
    return bool(_CLAIMS.search(text or ""))


def is_secondary_context(text: str) -> bool:
    return bool(_SECONDARY.search(text or ""))


def claims_must_not_enter_primary_facts(
    *,
    source_scope: str | None,
    section_text: str,
    entity_type: str,
) -> bool:
    """Return True when a fact from claims/secondary must be rejected as primary."""

    if entity_type not in {"formulation_fact", "measurement", "procedure_step"}:
        return False
    if is_claims_context(section_text) or is_secondary_context(section_text):
        return (source_scope or "").lower() in {"primary", "primary_source", ""}
    return False


def sample_code_namespace(sample_code: str, series_or_chapter: str) -> str:
    """Chapter/ExperimentSeries namespace — same code across chapters stays distinct."""

    return f"{series_or_chapter.strip()}::{sample_code.strip()}"


def detect_inheritance_phrase(text: str) -> bool:
    return bool(_INHERIT.search(text or ""))


def human_review_sampling_plan(
    suggestions: list[dict[str, Any]],
    *,
    low_risk_sample_rate: float = 0.10,
) -> dict[str, Any]:
    """Stage 4B human review policy (advisory counts only)."""

    must_review: list[str] = []
    low_risk_agree: list[str] = []
    for row in suggestions:
        rid = str(row.get("review_row_id") or "")
        flags = {str(item) for item in (row.get("risk_flags") or [])}
        agree = row.get("extractor_reviewer_agree")
        high = bool(flags & {"high_risk", "patent_inheritance", "multi_evidence", "derived"})
        if high or agree is False:
            must_review.append(rid)
        elif agree is True and "low_risk" in flags:
            low_risk_agree.append(rid)
    sample_n = (
        max(1, math.ceil(len(low_risk_agree) * low_risk_sample_rate))
        if low_risk_agree
        else 0
    )
    seed_material = "\n".join(sorted(low_risk_agree)).encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big")
    sampled = list(low_risk_agree)
    random.Random(seed).shuffle(sampled)
    sampled = sampled[:sample_n]
    return {
        "must_human_review_rows": must_review,
        "low_risk_agree_pool": low_risk_agree,
        "low_risk_sample_count": sample_n,
        "low_risk_sample_rows": sampled,
        "human_review_rows": [*must_review, *sampled],
        "human_review_required_rows": len(must_review) + sample_n,
        "sampling_method": "deterministic_sha256_seeded_random",
        "policy": (
            "all high-risk + extractor/reviewer disagree; sample >=10% "
            "low-risk agree; escalate sample rate or stop auto-pass if errors "
            "are found"
        ),
    }
