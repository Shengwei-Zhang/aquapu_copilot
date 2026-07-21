from pathlib import Path


def test_no_hardcoded_project_paths() -> None:
    for filename in (
        "generate_pilot_report.py",
        "export_pilot_human_review.py",
        "validate_review_workbook.py",
        "sync_human_review_log.py",
        "apply_human_review.py",
    ):
        source = (Path("scripts") / filename).read_text(encoding="utf-8")
        assert "/Users/" not in source
        assert 'Path("data/review' not in source
        assert 'Path("data/evaluation' not in source
