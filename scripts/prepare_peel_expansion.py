"""Integrate source-linked web measurements with the prepared literature peel tasks."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from scripts.prepare_literature_ml import digest, save_csv

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/文献扩充来源"
BASE = ROOT / "outputs/文献机器学习数据"
OUT = ROOT / "outputs/剥离强度文献扩充"
TASKS = {"T": ("T型剥离", "peel_t_n_mm"), "180": ("180度剥离", "peel_180_n_mm")}
FACTORS = {"kgf/2 cm": 9.80665 / 20, "N/cm": 0.1, "N/25 mm": 0.04, "kN/m": 1.0, "N/mm": 1.0}
META = [
    "row_id",
    "document_id",
    "sample",
    "study_group",
    "formulation_group",
    "protocol_group",
    "y",
    "unit",
]


def build():
    OUT.mkdir(exist_ok=True)
    matrices = {}
    additions = defaultdict(list)
    trace = []
    for geometry, (_, code) in TASKS.items():
        with (BASE / "tasks" / (code + ".csv")).open(encoding="utf-8-sig") as f:
            matrices[geometry] = list(csv.DictReader(f))
    seen = set()
    for path in sorted(SOURCE.glob("*.json")):
        for source in json.loads(path.read_bytes()):
            if source.get("relation", "=") != "=" or not source["feature_values"]:
                raise ValueError(f"Ineligible exact observation in {path}")
            info = dict(source)
            geom, sample = str(info["geometry"]), info["sample"]
            if geom not in TASKS or info["raw_unit"] not in FACTORS:
                raise ValueError((geom, info["raw_unit"]))
            factor = FACTORS[info["raw_unit"]]
            target = float(info["raw_value"]) * factor
            if not math.isfinite(target) or target < 0:
                raise ValueError(info)
            doc = info["doi"] or info["url"]
            predictors = dict(info["feature_values"], substrate_pair=info["substrate"])
            signature = json.dumps(
                [doc, geom, sample, predictors], sort_keys=True, ensure_ascii=False
            )
            if signature in seen:
                raise ValueError(
                    f"Duplicate measurement or unresolved test conditions: {signature}"
                )
            seen.add(signature)
            observation = "web-" + digest(signature)
            row = dict(
                row_id=observation,
                document_id=info["study"],
                sample=sample,
                study_group=info["study_group"],
                formulation_group="mix-" + digest(doc + "|" + sample),
                y=target,
                unit="N/mm",
            )
            row.update({"x__" + name: value for name, value in predictors.items()})
            matrices[geom].append(row)
            additions[doc].append(info)
            trace.append(dict(info, row_id=observation, conversion_factor=factor, y_n_mm=target))
    counts = []
    for geom, matrix in matrices.items():
        name, code = TASKS[geom]
        cols = sorted({k for r in matrix for k in r if k.startswith("x__")})
        assert len({r["row_id"] for r in matrix}) == len(matrix)
        save_csv(OUT / (name + ".csv"), matrix, [*META, *cols])
        web = [r for r in matrix if r["row_id"].startswith("web-")]
        counts.append(
            dict(
                geometry=name,
                original_rows=len(matrix) - len(web),
                new_rows=len(web),
                rows=len(matrix),
                documents=len({r["document_id"] for r in matrix}),
                study_groups=len({r["study_group"] for r in matrix}),
                formulations=len({r["formulation_group"] for r in matrix}),
            )
        )
    refs = [
        dict(
            title=batch[0]["title"],
            doi=batch[0]["doi"],
            url=batch[0]["url"],
            document_id=batch[0]["study"],
            study_group=batch[0]["study_group"],
            measurements=len(batch),
            samples=len({r["sample"] for r in batch}),
            geometry=batch[0]["geometry"],
        )
        for batch in additions.values()
    ]
    save_csv(OUT / "新增文献.csv", refs, list(refs[0]))
    save_csv(OUT / "数据规模.csv", counts, list(counts[0]))
    trace_path = OUT / "观测来源.jsonl"
    old_ids = {
        r["row_id"]
        for matrix in matrices.values()
        for r in matrix
        if not r["row_id"].startswith("web-")
    }
    with (
        trace_path.open("w", encoding="utf-8") as target,
        (BASE / "trace/observations.jsonl").open() as old,
    ):
        for line in old:
            record = json.loads(line)
            if record["row_id"] in old_ids:
                target.write(line)
                old_ids.remove(record["row_id"])
        if old_ids:
            raise ValueError("Missing original observation references")
        for record in trace:
            target.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    build()
