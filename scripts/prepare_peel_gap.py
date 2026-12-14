"""Rebuild the evidence-backed peel data and the independent packaging validation."""

import json
import shutil
from pathlib import Path

from scripts.evaluate_peel_expansion import evaluate
from scripts.peel_gap_external import run_external
from scripts.peel_gap_patch import apply_patches
from scripts.peel_gap_report import finish, read_rows
from scripts.prepare_literature_ml import digest, dump_lines, save_csv
from scripts.prepare_peel_expansion import META, TASKS
from scripts.prepare_peel_expansion import OUT as PREVIOUS

OUT = PREVIOUS.parent / "剥离强度复核"
FEATURES = [
    "polyol",
    "diisocyanate",
    "nco_oh_molar_ratio",
    "polyol_nominal_mw_da",
    "test_rate_mm_min",
    "coat_weight_g_m2",
    "coat_weight_min_g_m2",
    "specimen_width_mm",
    "condition_time_h",
]


def build(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    matrices = {g: read_rows(PREVIOUS / (name + ".csv")) for g, (name, _) in TASKS.items()}
    trace = {
        r["row_id"]: r for line in (PREVIOUS / "观测来源.jsonl").open() if (r := json.loads(line))
    }
    previous = set(trace)
    totals = []
    for geom, rows in matrices.items():
        for k in FEATURES:
            totals.append(
                dict(geometry=geom, field=k, original=sum(bool(r.get("x__" + k)) for r in rows))
            )
    changes = apply_patches(matrices, trace)
    save_csv(out / "补录清单.csv", changes, list(changes[0]))
    for t in totals:
        t["revised_original"] = sum(
            r.get("x__" + t["field"]) not in (None, "") for r in matrices[t["geometry"]]
        )
    refs = []
    for file in ("peel_gap_new.json", "peel_gap_apu.json"):
        for raw in json.loads(Path(__file__).with_name(file).read_bytes()):
            info = dict(raw)
            factor = {"N/15 mm": 1 / 15, "N/25 mm": 1 / 25}[info["raw_unit"]]
            doc, sample = info["study"], info["sample"]
            key = digest(
                json.dumps([doc, sample, info["substrate"], info["locator"]], ensure_ascii=False)
            )
            row_id = "web-" + key
            if row_id in trace or info["relation"] != "=":
                raise ValueError(info)
            features = dict(info["feature_values"], substrate_pair=info["substrate"])
            if info.get("test_standard"):
                features["test_standard"] = info["test_standard"]
            row = dict(
                row_id=row_id,
                document_id=doc,
                sample=sample,
                study_group=info["study_group"],
                formulation_group="mix-" + digest(doc + "|" + sample),
                unit="N/mm",
                y=info["raw_value"] * factor,
            )
            row.update({"x__" + k: v for k, v in features.items()})
            matrices[info["geometry"]].append(row)
            trace[row_id] = dict(
                info,
                feature_values=features,
                row_id=row_id,
                y_n_mm=row["y"],
                conversion_factor=factor,
            )
            refs.append(
                {
                    k: info[k]
                    for k in (
                        "study",
                        "study_group",
                        "sample",
                        "substrate",
                        "raw_value",
                        "raw_unit",
                        "locator",
                        "url",
                        "title",
                    )
                }
                | {"row_id": row_id}
            )
    save_csv(out / "新增专利观测.csv", refs, list(refs[0]))
    for t in totals:
        t["all_rows_nonmissing"] = sum(
            r.get("x__" + t["field"]) not in (None, "") for r in matrices[t["geometry"]]
        )
    save_csv(out / "字段覆盖.csv", totals, list(totals[0]))
    for g, (name, _) in TASKS.items():
        rows = matrices[g]
        names = sorted({k for r in rows for k in r if k.startswith("x__")})
        save_csv(out / (name + ".csv"), rows, [*META, *names])
    ids = [r["row_id"] for rows in matrices.values() for r in rows]
    if len(set(ids)) != len(ids) or set(ids) != set(trace):
        raise ValueError("Inconsistent measurement references")
    dump_lines(out / "观测来源.jsonl", trace.values())
    for name in ("原库文献索引.csv", "新增文献.csv"):
        shutil.copyfile(PREVIOUS / name, out / name)
    evaluate(out)
    external = run_external(out, previous)
    archive = finish(out)
    print(archive, len(changes), len(refs), external["pooled"])


if __name__ == "__main__":
    build()
