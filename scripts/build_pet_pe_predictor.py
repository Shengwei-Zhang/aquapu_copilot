"""Fit the reviewed PET/PE split, check the held-out predictions, and export an offline tool."""

import csv
import json
import math
from pathlib import Path
from statistics import mean

from scripts.evaluate_peel_expansion import encode_features, fit_forest, is_protocol, read_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/剥离强度复核"
OUTPUT = ROOT / "outputs/PET_PE预测/PET_PE剥离强度预测.html"
LABELS = {
    "pud_emulsion_feed_wt_pct": "聚氨酯分散体（PUD）占两种湿乳液投料的质量（%）",
    "pa_emulsion_feed_wt_pct": "聚丙烯酸酯（PA）占两种湿乳液投料的质量（%）",
    "input_pud_grade": "PUD 原料牌号",
    "adhesive_preparation": "胶黏剂制备方式",
    "diisocyanate": "二异氰酸酯",
    "substrate_pair": "贴合薄膜",
    "specimen_width_mm": "试样宽度（mm）",
    "polyol": "多元醇",
    "polyol_nominal_mw_da": "多元醇标称分子量（Da）",
    "polyester_mole_fraction_of_diols": "聚酯二醇占二醇总量的摩尔分数（0–1）",
    "a_mol_pct_of_residual_nco": "潘文交联剂 A 占剩余 NCO 的摩尔百分比（%）",
    "b_mol_pct_of_residual_nco": "潘文交联剂 B 占剩余 NCO 的摩尔百分比（%）",
    "pud_seed_dispersion_feed_g": "种子乳液投料质量（g）",
    "pud_to_acrylate_feed_wt_pct_of_pair": "种子工艺中 PUD 占 PUD 与丙烯酸酯配料的质量（%）",
    "aa_feed_g": "丙烯酸投料（g）",
    "ba_feed_g": "丙烯酸丁酯投料（g）",
    "mma_feed_g": "甲基丙烯酸甲酯投料（g）",
    "target_solids_wt_pct": "设计固含量（质量 %）",
}


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def build():
    source = DATA / "PET_PE_外测子集.csv"
    subset = load_csv(source)
    rows = {r["row_id"]: r for r in read_matrix(source)}
    train = [rows[r["row_id"]] for r in subset if r["external_role"] == "previous_train"]
    test = [rows[r["row_id"]] for r in subset if r["external_role"] == "external_test"]
    if (len(train), len(test)) != (23, 10) or {r["study_group"] for r in train} & {
        r["study_group"] for r in test
    }:
        raise ValueError("Unexpected fit/validation split")
    schema, vectorizer, forest = fit_forest(train, lambda _: True)
    forecasts = forest.predict(vectorizer.transform(encode_features(test, schema)))
    archived = {r["row_id"]: r for r in load_csv(DATA / "PET_PE_外测预测.csv")}
    for row, pred in zip(test, forecasts, strict=True):
        if not math.isclose(
            pred, float(archived[row["row_id"]]["forest_prediction"]), abs_tol=1e-12
        ):
            raise ValueError("Export no longer reproduces the evaluated model")

    fields = []
    for key, label in LABELS.items():
        vals = {r["x"][key] for r in train if key in r["x"]}
        val = schema[key]
        field = dict(key=key, label=label, role="protocol" if is_protocol(key) else "recipe")
        if val is None:
            field.update(kind="category", categories=sorted(vals))
        else:
            numbers = [float(s) for s in vals]
            field.update(kind="number", min=min(numbers), max=max(numbers), median=val)
        fields.append(field)
    if set(schema) != set(LABELS):
        raise ValueError("Predictor labels need updating")
    trees = []
    for estimator in forest.estimators_:
        t = estimator.tree_
        trees.append(
            dict(
                left=t.children_left.tolist(),
                right=t.children_right.tolist(),
                threshold=t.threshold.tolist(),
                feature=t.feature.tolist(),
                value=t.value[:, 0, 0].tolist(),
            )
        )

    def inputs(row_id):
        return {
            k: float(v) if schema[k] is not None else v
            for k, v in rows[row_id]["x"].items()
            if k in schema
        }

    candidate = inputs("obs-eb476e4338dbd9bb")
    candidate.update(pud_emulsion_feed_wt_pct=60, pa_emulsion_feed_wt_pct=40)
    presets = [
        dict(
            name="假设配方 · 51UD 与 PA 湿乳液 60/40",
            values=candidate,
            note="沿用马超论文 PET/PE40 物理共混系列的工艺，仅变更湿乳液质量比。"
            "原试验单面涂布 2.5 g/m²，60 ℃ 复合，剥离速度 250 mm/min。"
            "相邻 50/50 与 75/25 的实测值分别为 0.151 和 0.158 N/mm。60/40 缺少实测值。",
        ),
        dict(
            name="留出文献 · 合肥工业大学专利实施例 1",
            values=inputs("web-b6840329c329468c"),
            note="CN104087236B 表 1，PET/PE。"
            "此样品独立于训练集，原文实测 3.0 N/15 mm，即 0.200 N/mm。"
            "液化 MDI 与 PPG 的原文字段按原样输入，两种类别均未见于训练集。"
            "已报告多元醇标称分子量为 2,000 Da。",
        ),
    ]
    payload = dict(
        fields=fields,
        presets=presets,
        names=vectorizer.get_feature_names_out().tolist(),
        trees=trees,
        external_mae=mean(abs(p - r["y"]) for p, r in zip(forecasts, test, strict=True)),
    )
    template = Path(__file__).with_name("pet_pe_predictor.html").read_text()
    marker = "__PET_PE_PAYLOAD__"
    if template.count(marker) != 1:
        raise ValueError("Missing or repeated export placeholder")
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(template.replace(marker, data.replace("<", r"\u003c")), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    build()
