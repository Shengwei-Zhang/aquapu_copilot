"""Deterministic routing between structured data and document retrieval."""

import re

from backend.domain.enums import QueryRoute

OUT_OF_SCOPE_TERMS = {
    "weather",
    "stock price",
    "sports score",
    "recipe",
    "production safety",
    "safety approval",
    "天气",
    "股票",
    "菜谱",
    "安全批准",
}
INTERPRETIVE_TERMS = {
    "why",
    "mechanism",
    "explain",
    "literature",
    "strategy",
    "water resistance",
    "viscosity drift",
    "为什么",
    "机理",
    "文献",
    "解释",
    "策略",
}
STRUCTURED_TERMS = {
    "highest",
    "lowest",
    "average",
    "between",
    "greater than",
    "less than",
    "how many",
    "最高",
    "最低",
    "平均",
    "多少",
    "介于",
}


def route_query(question: str) -> QueryRoute:
    """Route using transparent cues that are stable in offline tests."""

    normalized = question.lower().strip()
    if any(term in normalized for term in OUT_OF_SCOPE_TERMS):
        return QueryRoute.OUT_OF_SCOPE
    has_experiment_id = bool(re.search(r"\bEXP-\d+\b", question, flags=re.IGNORECASE))
    has_interpretive = any(term in normalized for term in INTERPRETIVE_TERMS)
    has_structured = any(term in normalized for term in STRUCTURED_TERMS)
    if has_experiment_id and has_interpretive:
        return QueryRoute.MIXED_ANALYSIS
    if has_structured and not has_interpretive:
        return QueryRoute.STRUCTURED_DATA
    if has_interpretive:
        return QueryRoute.LITERATURE_RAG
    if has_experiment_id:
        return QueryRoute.STRUCTURED_DATA
    return QueryRoute.LITERATURE_RAG
