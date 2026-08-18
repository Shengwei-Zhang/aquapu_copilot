from __future__ import annotations

from backend.services.literature.cross_pilot_scale_readiness import (
    _canonical_sha,
    _infer_document_type,
    estimate_document_budget,
    production_policy,
    select_canaries,
)


def _item(document_id: str, document_type: str, pages: int, language: str = "en"):
    item = {
        "document_id": document_id,
        "document_type": document_type,
        "page_count": pages,
        "native_text_length": pages * 3000,
        "table_count": 4,
        "content_signals": {"formulation": 20, "method": 20, "performance": 20},
        "language": language,
        "eligible_for_canary": True,
        "recommended_routing_profile": "test",
        "source_path": f"data/{document_id}.pdf",
        "source_sha256": document_id.lower().ljust(64, "0")[:64],
    }
    item["estimated_budget"] = estimate_document_budget(item)
    return item


def test_policy_prohibits_default_pro_high_and_accepts_unresolved() -> None:
    policy = production_policy()
    assert policy["routing"]["default_pro_high_prohibited"] is True
    assert policy["output_contract"]["unresolved_is_legal_terminal_state"] is True
    assert policy["tables"]["ocr_required_disposition"] == "excluded_current_capability"


def test_document_type_inference_distinguishes_thesis_and_journal() -> None:
    assert _infer_document_type("paper.pdf", "Journal abstract") == "journal_article"
    assert _infer_document_type("论文.pdf", "硕士学位论文\n材料学") == "thesis"
    assert _infer_document_type("patent.pdf", "", patent=True) == "patent"


def test_budget_is_stable_and_has_no_pro_high() -> None:
    item = _item("LIT-A", "journal_article", 12)
    first = estimate_document_budget(item)
    second = estimate_document_budget(item)
    assert first == second
    assert first["pro_high_calls"] == 0
    assert (
        first["recommended_max_input_tokens"]
        == (first["serialized_input_tokens"] * 135 + 99) // 100
    )


def test_canary_selection_is_deterministic_and_type_complete() -> None:
    inventory = [
        _item("LIT-J", "journal_article", 12),
        _item("PAT-P", "patent", 12, "zh"),
        _item("LIT-T", "thesis", 80, "zh"),
    ]
    first = select_canaries(inventory)
    second = select_canaries(inventory)
    assert first == second
    assert [row["canary_category"] for row in first] == [
        "journal",
        "chinese_patent",
        "thesis",
    ]
    assert _canonical_sha(first) == _canonical_sha(second)
