"""Evaluation refuses to claim targets without approved gold records."""

import runpy


def test_extraction_evaluation_report_marks_missing_gold() -> None:
    evaluate = runpy.run_path("scripts/evaluate_literature_extraction.py")["evaluate"]
    report = evaluate([], [], {}, {})
    assert report["target_met"] is False
    assert report["limitations"]
    assert report["approved_gold_counts"]["metadata"] == 0
