"""Real-source checks that a split or extraction change cannot silently undo."""

import csv
from collections import Counter
from pathlib import Path

import pytest

from scripts.prepare_literature_ml import SOURCE, build, read_lines


@pytest.mark.artifact_data("outputs/全库文献处理/peel/sample_measurements.jsonl")
def test_source_coverage_and_no_cross_layer_or_split_leakage(tmp_path: Path) -> None:
    output = tmp_path / "bundle"
    report = build(SOURCE, output, archive=False)
    observations = read_lines(output / "trace/observations.jsonl")
    exact = {r["row_id"]: r for r in observations if r["disposition"] == "exact"}

    def csv_rows(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    assert len(csv_rows(output / "文献覆盖.csv")) == 45
    assert report["published_ingredients_reviewed"] == 171
    assert report["peel_candidates_reviewed"] == 204
    assert not report["unresolved_evidence_ids_in_export"]
    ingredients = csv_rows(output / "配方原料.csv")
    assert any(int(r["合并前记录数"]) > 1 for r in ingredients)
    assert not any(r["身份类型"] == "formulation_parameter" for r in ingredients)
    for r in ingredients:
        if r["可作配方输入"] == "是":
            assert r["单位"] and float(r["原始用量"]) >= 0
    for r in exact.values():
        assert r["relation"] == "=" and r["formulation_features"] and r["feature_evidence"]
    copies = [r for r in observations if r["disposition"] == "duplicate"]
    assert len(copies) >= 36  # 15 patent peel, 15 WBPU/MLA mechanical, 6 PAWPU contact angles
    for copy in copies:
        assert copy["duplicate_of"] in {r["row_id"] for r in observations}
    ids = []
    for task in csv_rows(output / "任务目录.csv"):
        matrix = csv_rows(output / task["file"])
        ids.extend(row["row_id"] for row in matrix)
        train = {r["study_group"] for r in matrix if r["split"] == "train"}
        test = {r["study_group"] for r in matrix if r["split"] == "test"}
        assert train.isdisjoint(test)
        assert len({r["unit"] for r in matrix}) == 1
        for row in matrix:
            assert float(row["y"]) == exact[row["row_id"]]["target_value"]
            assert "x__sample" not in row and "x__y" not in row
    assert Counter(ids) == Counter(exact.keys())

    starter = csv_rows(output / "软包装T型剥离_配方留出.csv")
    assert len(starter) == 32
    assert len({row["formulation_group"] for row in starter}) == 16
    assert {r["formulation_group"] for r in starter if r["split"] == "train"}.isdisjoint(
        r["formulation_group"] for r in starter if r["split"] == "test"
    )
    for r in starter:
        source = exact[r["row_id"]]
        assert float(r["y"]) == pytest.approx(source["source_value"] / 15)
