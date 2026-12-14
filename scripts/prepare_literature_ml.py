"""Prepare traceable, single-endpoint ML tables from the local literature snapshot.

Run from the repository root with python -m scripts.prepare_literature_ml.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import tempfile
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from scripts.literature_ml_dispersion import build_additional, reviewed_pua_recipe
from scripts.literature_ml_ingredients import align_published_ingredients, write_ingredients
from scripts.literature_ml_peel import build_peel
from scripts.literature_ml_released import build_released

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/全库文献处理"
DESTINATION = ROOT / "outputs/文献机器学习数据"
ALIASES = {
    "mechanical.tensile_strength": "tensile_strength_mpa",
    "mechanical.elongation_at_break": "elongation_pct",
    "elongation_at_break_pct": "elongation_pct",
    "youngs_modulus_mpa": "young_modulus_mpa",
    "mechanical.modulus": "young_modulus_mpa",
    "water.absorption": "water_absorption_pct",
    "dispersion.solids_content": "solid_content_pct",
    "solids_content_pct": "solid_content_pct",
    "dispersion.particle_size": "particle_size_nm",
    "dispersion.viscosity": "viscosity_mpas",
    "water.contact_angle": "water_contact_angle_deg",
    "adhesion.peel_180_degree": "peel_180_n_mm",
    "peel_strength_180_n_mm": "peel_180_n_mm",
}
META = [
    "row_id",
    "document_id",
    "sample",
    "study_group",
    "formulation_group",
    "split",
    "protocol_group",
    "y",
    "unit",
]
CROSS_LAYER_CHECK = {"1424950d", "be96ea1b", "666252d8"}  # same original tables in two extracts


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def dump_lines(path, records):
    with path.open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(
                json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"
            )


def save_csv(path, records, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()[:16]


def study_group(doc):
    # The reflective-fabric thesis and article name the same supervisor/coauthor,
    # institution and application. Keep their measurements in the same evaluation group.
    if doc.startswith(("06d61c06", "6ce9f328")):
        return "study-xian-reflective-fabric"
    if doc.startswith(("10744598", "15246aea")):
        return "study-zhongtai-202512"
    return "study-" + doc[:12]


def sample_key(value):
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    value = re.sub(r"^ex(\d+)-adhesive$", r"实施例\1", value)
    value = re.sub(r"^comp(\d+)-adhesive$", r"对比例\1", value)
    return re.sub(r"\s+", "", value)


def standard_unit(unit):
    return {
        "degree": "deg",
        "°": "deg",
        "degrees": "deg",
        "℃": "°C",
        "mPa.s": "mPa·s",
        "mPa*s": "mPa·s",
        "dimensionless": "1",
    }.get(unit, unit)


def canonical_outcome(raw, layer, docs):
    row = dict(raw)
    row["layer"] = layer
    row["observation_id"] = str(raw.get("observation_id") or raw["entity_id"])
    doc = raw["source_sha256"]
    row["document_id"] = docs[doc]["document_id"]
    row["study_group"] = study_group(doc)
    sample = str(raw.get("sample") or raw.get("sample_id") or "")
    row["sample"] = sample
    group = raw.get("formulation_group_id") or sample_key(sample)
    row["formulation_group"] = "mix-" + digest(doc + "|" + group)
    features = {k: v for k, v in raw.get("feature_values", {}).items() if v is not None and v != ""}
    target = raw.get("target_code") or ""
    unit = standard_unit(raw.get("target_unit"))
    value = raw.get("target_value")
    if layer == "peel":
        value = raw["target_n_per_mm"]
        unit = "N/mm"
        geometry = raw.get("peel_geometry") or features.get("peel_geometry")
        target = {"T": "peel_t_n_mm", "180°": "peel_180_n_mm", "180": "peel_180_n_mm"}.get(
            str(geometry), "peel_unspecified_n_mm"
        )
    target = ALIASES.get(target, target)
    if target == "peel_strength_n_per_mm" and doc.startswith("666252d8"):
        target = "peel_180_n_mm"
    row.update(target_code=target, target_value=value, target_unit=unit, feature_values=features)
    # Source adapters verify eligibility; this export also checks units and feature scope.
    form = set(row["formulation_features"]).intersection(features)
    if raw.get("eligible_exact") is True:
        if not form or not raw.get("feature_evidence") or not sample or not target or not unit:
            raise ValueError(f"Incomplete eligible record {row['observation_id']}")
        if not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError(f"Non-finite target for {row['observation_id']}")
        if row.get("relation") != "=":
            raise ValueError(f"Censored target marked exact {row['observation_id']}")
        if target in features:
            raise ValueError(f"Target in inputs: {target}")
    for name, v in features.items():
        if re.search(
            r"(?:^|_)(?:sample_id|source_sha256|sample_code|document_id|observation_id|row_id|evidence_id|target_value)(?:$|_)",
            name,
        ):
            raise ValueError(f"Identifier used as model input: {name}")
        if not isinstance(v, (int, float, str)) or isinstance(v, float) and not math.isfinite(v):
            raise ValueError(f"Non-scalar or non-finite feature {name}: {v}")
    row["formulation_features"] = sorted(form)
    row["disposition"] = "review"
    if row["relation"] in {">", ">=", "≥", "<", "<=", "≤"}:
        row["disposition"] = "bound"
    elif raw["eligible_exact"]:
        row["disposition"] = "exact"
    # Unknown peel geometries stay available in the review file.
    if row["disposition"] == "exact" and target == "peel_unspecified_n_mm":
        row["disposition"] = "review"
        row["eligibility_reason"] = "原文未确定剥离几何，保留数值供复核"
    row["row_id"] = "obs-" + digest("|".join((doc, layer, row["observation_id"])))
    return row


def merge_repeated_observations(rows):
    """Collapse only independently identified copies of the same printed outcome."""
    groups = {r["row_id"]: r["row_id"] for r in rows}

    def root(key):
        while groups[key] != key:
            key = groups[key]
        return key

    def link(left, right):
        if left["source_sha256"] != right["source_sha256"]:
            raise ValueError("Cross-document duplicate claim lacks shared source evidence")
        groups[root(left["row_id"])] = root(right["row_id"])

    indexed = {(r["source_sha256"], r["observation_id"]): r for r in rows}
    cells, observations = {}, {}
    for row in rows:
        doc = row["source_sha256"]
        other = indexed.get((doc, row.get("duplicate_of")))
        if other:
            link(row, other)
        eid = row.get("value_evidence_id")
        if eid:
            key = (doc, eid, row["target_code"])
            if key in cells and cells[key]["layer"] != row["layer"]:
                link(row, cells[key])
            cells[key] = row
        if doc[:8] not in CROSS_LAYER_CHECK or row.get("target_value") is None:
            continue
        # These three tables each have one entry per sample/property, except the substrate
        # columns of patent 666252. Within each sample those three values are distinct.
        key = (
            doc,
            sample_key(row["sample"]),
            row["target_code"],
            row["target_unit"],
            row["target_value"],
        )
        if key in observations and observations[key]["layer"] != row["layer"]:
            link(row, observations[key])
        observations[key] = row
    bundles = defaultdict(list)
    for row in rows:
        bundles[root(row["row_id"])].append(row)
    preference = {"table": 0, "peel": 1, "released": 2, "additional_table": 3}
    for group in bundles.values():
        if len(group) == 1:
            continue
        values = {(r["target_value"], r["target_unit"], r["relation"]) for r in group}
        if len(values) > 1:
            raise ValueError(f"Source-linked copies disagree: {[r['row_id'] for r in group]}")
        group.sort(key=lambda r: (r["disposition"] != "exact", preference[r["layer"]], r["row_id"]))
        keep = group[0]
        keep.pop("duplicate_of", None)
        for other in group[1:]:
            # Complementary verified measurements of the feed are useful even where
            # the response has been recorded twice. Only project explicit source inputs.
            if other["disposition"] == "exact":
                for name in other["formulation_features"]:
                    x = other["feature_values"][name]
                    if name in keep["feature_values"]:
                        if x != keep["feature_values"][name]:
                            raise ValueError(f"Conflicting source-linked predictor: {name}")
                        continue
                    keep["feature_values"][name] = x
                    keep["formulation_features"].append(name)
                    keep["feature_evidence"][name] = {
                        "linked_row_id": other["row_id"],
                        "support": other["feature_evidence"].get(name, other["feature_evidence"]),
                    }
            other["disposition"] = "duplicate"
            other["duplicate_of"] = keep["row_id"]
            other["eligibility_reason"] = "同一文献原表的同一样品和测试数值在两个提取来源中出现"
    for row in rows:
        row["source_eligible_exact"] = row["eligible_exact"]
        row["eligible_exact"] = row["disposition"] == "exact"


def task_slug(code):
    return re.sub(r"[^a-z0-9_]+", "_", code.casefold()).strip("_")


def protocol_key(row):
    f = row["feature_values"]
    content = {k: v for k, v in f.items() if k not in row["formulation_features"]}
    # Within a paper, keep its test method and all reported setup conditions together.
    return "protocol-" + digest(
        json.dumps(
            [row["source_sha256"], row["target_code"], content], ensure_ascii=False, sort_keys=True
        )
    )


def assemble_matrix(rows, *, split_by, fixed_holdout=None):
    """Assign whole groups, independent of label values. Preserve blanks for unreported inputs."""
    counts = Counter(r[split_by] for r in rows)
    holdout = set(fixed_holdout or ())
    if len(counts) > 1 and not holdout:
        holdout.add(min(counts, key=lambda group: (abs(counts[group] - len(rows) * 0.2), group)))
    columns = sorted(set().union(*(row["feature_values"] for row in rows)))
    units = {r["target_unit"] for r in rows}
    if len(units) != 1:
        raise ValueError(f"Attempt to mix target units {units} in {rows[0]['target_code']}")
    matrix = []
    for row in sorted(rows, key=lambda r: (r["source_sha256"], r["sample"], r["row_id"])):
        split = (
            "single_study" if len(counts) == 1 else "test" if row[split_by] in holdout else "train"
        )
        matrix.append(
            {
                **{
                    k: row[k]
                    for k in ["row_id", "document_id", "sample", "study_group", "formulation_group"]
                },
                "split": split,
                "protocol_group": protocol_key(row),
                "y": row["target_value"],
                "unit": row["target_unit"],
                **{f"x__{k}": v for k, v in row["feature_values"].items()},
            }
        )
    by_id = {r["row_id"]: r for r in rows}
    train_inputs = {
        k
        for r in matrix
        if r["split"] == "train"
        for k in by_id[r["row_id"]]["formulation_features"]
    }
    test_inputs = {
        k
        for r in matrix
        if r["split"] == "test"
        for k in by_id[r["row_id"]]["formulation_features"]
    }
    split_counts = Counter(r["split"] for r in matrix)
    info = {
        "observations": len(rows),
        "source_documents": len({r["document_id"] for r in rows}),
        "study_groups": len({r["study_group"] for r in rows}),
        "formulation_groups": len({r["formulation_group"] for r in rows}),
        "unit": next(iter(units)),
        "features": len(columns),
        "split_by": split_by,
        "train_rows": split_counts["train"],
        "test_rows": split_counts["test"],
        "single_study_rows": split_counts["single_study"],
        "shared_formulation_columns": len(train_inputs & test_inputs),
    }
    return matrix, [*META, *("x__" + name for name in columns)], info


def matrix_dictionary(rows):
    by_feature = defaultdict(list)
    for r in rows:
        for k, val in r["feature_values"].items():
            by_feature[k].append((r, val))
    result = []
    for k, entries in sorted(by_feature.items()):
        kinds = {"categorical" if isinstance(val, str) else "numeric" for _, val in entries}
        if len(kinds) != 1:
            raise ValueError(f"Mixed types in predictor {k}: {kinds}")
        result.append(
            {
                "column": "x__" + k,
                "type": next(iter(kinds)),
                "roles": "|".join(
                    sorted(
                        {
                            "formulation_or_process"
                            if k in r["formulation_features"]
                            else "test_condition"
                            for r, _ in entries
                        }
                    )
                ),
                "populated_rows": len(entries),
                "documents": len({r["document_id"] for r, _ in entries}),
                "example": entries[0][1],
                "example_row_id": entries[0][0]["row_id"],
            }
        )
    return result


def input_checks(source, docs, peel_audit, grid_audit, released_ingredients, released_outcomes):
    def assert_covered(expected, actual, label):
        if Counter(expected) != Counter(actual):
            raise ValueError(f"Incomplete or duplicate source coverage: {label}")

    assert_covered(
        (r["entity_id"] for r in read_lines(source / "released/material_identities.jsonl")),
        (r["entity_id"] for r in released_ingredients),
        "published ingredients",
    )
    assert_covered(
        (
            r["entity_id"]
            for r in read_lines(source / "released/entities.jsonl")
            if r["entity_type"] == "measurement"
        ),
        (r.get("observation_id") or r["entity_id"] for r in released_outcomes),
        "published outcomes",
    )
    assert_covered(
        (r["observation_id"] for r in read_lines(source / "peel/sample_measurements.jsonl")),
        (r["observation_id"] for r in peel_audit),
        "peel candidates",
    )
    expected = {
        r["value_evidence_id"] for r in read_lines(source / "native_sample_observations.jsonl")
    }
    seen = [
        r.get("value_evidence_id") for r in grid_audit if r.get("value_evidence_id") in expected
    ]
    assert_covered(expected, seen, "sample table cells")
    for sha, doc in docs.items():
        archive = source / "native" / f"{sha}.json"
        header = json.loads(archive.read_bytes())["summary"]
        if header["sha256"] != sha or header["pages"] != doc["pages"]:
            raise ValueError(f"Source archive mismatch: {sha}")


def source_counts(docs, rows, ingredients, source):
    published = {r["source_sha256"]: r for r in read_lines(source / "released/by_source.jsonl")}
    for sha, doc in docs.items():
        subset = [r for r in rows if r["source_sha256"] == sha]
        counts = Counter(r["disposition"] for r in subset)
        historic = published[sha]["historical_records"]
        yield {
            "document_id": doc["document_id"],
            "source_sha256": sha,
            "study_group": study_group(sha),
            "title": doc["title"],
            "pdf_path": doc["path"],
            "pages": doc["pages"],
            "ingested_files": len(doc["copies"]),
            "exact": counts["exact"],
            "bounds": counts["bound"],
            "review": counts["review"],
            "duplicates": counts["duplicate"],
            "ingredient_records_before_dedup": sum(
                r.get("source_sha256") == sha for r in ingredients
            ),
            "other_legacy_candidates": historic.get("legacy_experiment_candidates", 0)
            + sum(historic.get("package_counts", {}).values()),
            "disposition": "有配方与定量结果关联"
            if counts["exact"]
            else "本批样品及证据尚未形成可用确值配对",
        }


def write_tasks(out, exact):
    tasks = defaultdict(list)
    for row in exact:
        tasks[row["target_code"]].append(row)
    (out / "tasks").mkdir()
    index = []
    for code, batch in sorted(tasks.items()):
        f = "tasks/" + task_slug(code) + ".csv"
        matrix, cols, info = assemble_matrix(batch, split_by="study_group")
        save_csv(out / f, matrix, cols)
        index.append({"task": code, "file": f, **info})
    if len({x["file"] for x in index}) != len(index):
        raise ValueError("Colliding task filenames")
    save_csv(out / "任务目录.csv", index, list(index[0]))
    return index


def write_trace(out, source, rows, ingredients, grid_audit, peel_audit, ledger_evidence):
    directory = out / "trace"
    directory.mkdir()
    dump_lines(directory / "observations.jsonl", rows)
    dump_lines(directory / "ingredients.jsonl", ingredients)
    dump_lines(directory / "original_table_cells.jsonl", grid_audit)
    dump_lines(directory / "original_peel_candidates.jsonl", peel_audit)
    # Resolve referenced cell/quote IDs locally. Plain page/table citations remain in the rows.
    refs = set(re.findall(r"EVD-[A-Fa-f0-9]+", json.dumps([rows, ingredients, grid_audit])))
    refs.update(ledger_evidence)
    evidence = {}
    for item in read_lines(source / "released/evidence.jsonl"):
        if item["evidence_id"] in refs:
            evidence[item["evidence_id"]] = item
    for file in sorted((source / "native").glob("*.json")):
        if file.name == "summary.json":
            continue
        doc = json.loads(file.read_bytes())
        for block in doc["source_blocks"]:
            eid = block["evidence_id"]
            if eid in refs:
                evidence[eid] = {"source_sha256": file.stem, **block}
        for table in doc["tables"]:
            for cell in table["physical_cells"]:
                eid = cell["evidence_id"]
                if eid in refs:
                    evidence[eid] = {
                        "source_sha256": file.stem,
                        "page": table["page"],
                        "table_id": table["table_id"],
                        **cell,
                    }
    dump_lines(directory / "evidence.jsonl", (evidence[k] for k in sorted(evidence)))
    return sorted(refs.difference(evidence))


def write_starter(out, exact):
    # Same paper, test method and two explicit substrates. Hold out entire physical recipes.
    batch = [
        r
        for r in exact
        if r["source_sha256"].startswith("32a2ee2f") and r["target_code"] == "peel_t_n_mm"
    ]
    groups = sorted({r["formulation_group"] for r in batch})
    if len(groups) < 3:
        return {}
    count = max(1, round(0.2 * len(groups)))
    matrix, cols, info = assemble_matrix(
        batch, split_by="formulation_group", fixed_holdout=groups[:count]
    )
    save_csv(out / "软包装T型剥离_配方留出.csv", matrix, cols)
    return info


def save_working_set(source, out):
    from scripts.literature_ml_tables import build_tables

    inventory = json.loads((source / "文献目录.json").read_bytes())
    docs = {d["sha256"]: d for d in inventory}
    if len(docs) != len(inventory):
        raise ValueError("Source inventory contains duplicate content hashes")
    pub_ingredients, pub_rows = build_released(source)
    grid_ingredients, grid_rows, grid_audit = build_tables(source)
    align_published_ingredients(grid_ingredients, pub_ingredients)
    peel_rows, peel_audit = build_peel(source)
    extra_ingredients, extra_rows = build_additional(source)
    if not any(r.get("sample") == "PUA-4" for r in grid_ingredients):
        extra_ingredients.extend(reviewed_pua_recipe(source))
    input_checks(source, docs, peel_audit, grid_audit, pub_ingredients, pub_rows)
    rows = [
        canonical_outcome(r, layer, docs)
        for layer, outcomes in (
            ("released", pub_rows),
            ("peel", peel_rows),
            ("table", grid_rows),
            ("additional_table", extra_rows),
        )
        for r in outcomes
    ]
    if len(rows) != len({r["row_id"] for r in rows}):
        raise ValueError("An observation ID maps to multiple output rows")
    merge_repeated_observations(rows)
    rows.sort(key=lambda r: r["row_id"])
    ingredients = [
        {**item, "layer": layer}
        for layer, batch in (
            ("released", pub_ingredients),
            ("table", grid_ingredients),
            ("additional_table", extra_ingredients),
        )
        for item in batch
    ]
    exact = [r for r in rows if r["disposition"] == "exact"]
    review = [r for r in rows if r["disposition"] != "exact"]
    fields = [
        "row_id",
        "document_id",
        "layer",
        "sample",
        "target_code",
        "pdf_page",
        "locator",
        "source_value",
        "source_unit",
        "relation",
        "target_value",
        "target_unit",
        "disposition",
        "eligibility_reason",
        "duplicate_of",
    ]
    save_csv(out / "观测处置.csv", review, fields)
    field_index = matrix_dictionary(exact)
    save_csv(out / "特征目录.csv", field_index, list(field_index[0]))
    coverage = list(source_counts(docs, rows, ingredients, source))
    save_csv(out / "文献覆盖.csv", coverage, list(coverage[0]))
    ledger = write_ingredients(out, ingredients, docs)
    index = write_tasks(out, exact)
    starter = write_starter(out, exact)
    missing_evidence = write_trace(
        out,
        source,
        rows,
        ingredients,
        grid_audit,
        peel_audit,
        ledger.get("supplemental_evidence_ids", []),
    )
    totals = Counter(r["disposition"] for r in rows)
    report = {
        "source_documents": len(docs),
        "source_pages": sum(d["pages"] for d in docs.values()),
        "included_documents": len({r["document_id"] for r in exact}),
        "included_study_groups": len({r["study_group"] for r in exact}),
        "included_formulation_groups": len({r["formulation_group"] for r in exact}),
        "raw_outcomes_by_source": dict(Counter(r["layer"] for r in rows)),
        "outcome_dispositions": dict(totals),
        "published_ingredients_reviewed": len(pub_ingredients),
        "published_ingredient_inputs": sum(
            i["usable_as_formulation_input"] for i in pub_ingredients
        ),
        "previously_unresolved_ingredients": dict(
            Counter(
                i["identity_kind"]
                for i in pub_ingredients
                if i["previous_identity_status"] == "unresolved"
            )
        ),
        "previously_unresolved_now_with_smiles": sum(
            bool(i.get("smiles"))
            for i in pub_ingredients
            if i["previous_identity_status"] == "unresolved"
        ),
        "peel_candidates_reviewed": len(peel_audit),
        "native_grid_audit_rows": len(grid_audit),
        "exact_regression_tasks": len(index),
        "ingredient_ledger": ledger,
        "ingredient_records_by_source": dict(Counter(r["layer"] for r in ingredients)),
        "starter": starter,
        "unresolved_evidence_ids_in_export": missing_evidence,
    }
    (out / "质量报告.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report, index


def write_readme(out, report, tasks):
    counts = report["outcome_dispositions"]
    starter = report["starter"]
    single = sum(t["study_groups"] == 1 for t in tasks)
    no_common = sum(t["study_groups"] > 1 and not t["shared_formulation_columns"] for t in tasks)
    outside = report["source_documents"] - report["included_documents"]
    texts = [
        "# 文献机器学习数据",
        f"已核对 {report['source_documents']} 篇原始文献与专利。"
        f"其中 {report['included_documents']} 篇可关联样品配方或工艺与定量结果，"
        f"共 {counts['exact']} 条观测、{len(tasks)} 个回归任务。"
        "同一配方的多个指标分别进入对应的任务。",
        "## 直接使用",
    ]
    if starter:
        texts.extend(
            [
                f"软包装 T 型剥离子集来自马超论文的 {starter['formulation_groups']} 组配方。"
                f"训练集 {starter['train_rows']} 条，留出集 {starter['test_rows']} 条。"
                "同一配方在 BOPP/VMCPP 和 PET/PE40 上的读数一起分组。"
                "可用于同篇的新配方测试。子集与全库 T 型剥离表共享行编号。"
                " [下载子集](./软包装T型剥离_配方留出.csv)",
                "用 pandas 读入后可直接取出特征和目标值。编码和填补缺失值都在训练部分拟合。",
                "```python\nfrom pathlib import Path\nimport pandas as pd\n\n"
                "folder = Path('outputs/文献机器学习数据')\n"
                "table = pd.read_csv(folder / '软包装T型剥离_配方留出.csv')\n"
                "features = table.filter(regex=r'^x__')\n"
                "train = table['split'].eq('train')\n"
                "test = table['split'].eq('test')\n"
                "X_train, y_train = features.loc[train], table.loc[train, 'y']\n"
                "X_test, y_test = features.loc[test], table.loc[test, 'y']\n```",
            ]
        )
    texts.extend(
        [
            "## 选择任务与输入列",
            "每个任务的 `y` 为回归目标，`unit` 为单位，`x__` 开头的列为配方、工艺或测试设置。"
            "空白表示未报告或不适用，显式零表示零用量或零水平。"
            "文献、样品和分组标识用于回查及评估。",
            "任务目录给出每个 CSV 的样本量、来源、单位与划分。多来源任务整组留出，"
            "选取观测数最接近总量 20% 的一个研究组作为测试集。"
            "单来源任务标为 `single_study`，可用于研究内拟合。"
            "多任务训练需要按 `study_group` 统一重分。 [任务目录](./任务目录.csv)",
            f"在 {len(tasks)} 个任务中，{single} 个仅有一个研究组。"
            f"当前划分下，{no_common} 个多来源任务的训练集与测试集没有共同报告的配方或工艺列。"
            "需要评估跨文献预测时，可以先在任务目录筛选有共同输入的性质，再逐列核对原料定义、用量基准与测试方法。",
            "反光织物学位论文和同课题组期刊论文共用研究组。"
            "中泰的两项专利也因申请人、发明人和研究方向相同而共用研究组。"
            "其他来源按 PDF 分组。",
            "剥离性质按几何区分，基材、初粘与终粘、浸水和养护条件均可能影响数值。"
            "`protocol_group` 表示同篇且已记录的测试条件相同，未报告的条件仍然未知。",
            "`shared_formulation_columns` 是训练与留出侧均报告的配方或工艺列数。"
            "牌号、分子量和用量基准仍需一致。共同特征很少的任务适合检验流程，"
            "留出误差的跨文献解释有限。",
            "## 覆盖与证据",
            f"其余 {outside} 篇仍列在文献覆盖表中。"
            "增加训练样本时，优先查找同一篇文献中样品编号一致的配方表和性能表，以及图中数据的原始数值。"
            "没有报告的用量保留为空，只有原文明示的零用量才编码为 0。",
            "- 各篇来源的样品配对、待核及历史候选数量见[文献覆盖](./文献覆盖.csv)。\n"
            "- 输入列的数据类型、用途及样例见[特征目录](./特征目录.csv)。\n"
            "- 界限值、缺少依据的记录和重复项见[观测处置](./观测处置.csv)。"
            "重复项通过 `duplicate_of` 指向保留记录。\n"
            "- 以 `row_id` 查原单位、页码、表号、特征依据及处理决定。"
            " [观测记录](./trace/observations.jsonl) · [证据摘录](./trace/evidence.jsonl)\n"
            "- [配方原料清单](./配方原料.csv) 可按样品、用量基准、结构和证据筛选。"
            "跨来源的原始提取记录另见[原料明细](./trace/ingredients.jsonl)。\n"
            "- 原提取记录可逐项回查。 [表格](./trace/original_table_cells.jsonl)"
            " · [剥离候选](./trace/original_peel_candidates.jsonl)\n"
            "- 核对计数与回归任务规模见[质量报告](./质量报告.json)。",
            "在项目根目录运行 `.venv/bin/python -m scripts.prepare_literature_ml` 即可复现。"
            "输入为同仓库的全库文献处理快照。详表中的 PDF 路径相对于项目根目录。",
        ]
    )
    (out / "使用说明.md").write_text("\n\n".join(texts) + "\n", encoding="utf-8")


def file_hashes(folder, exclude=()):
    return {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name not in exclude
    }


def build(source, output, archive=True):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        report, tasks = save_working_set(source, stage)
        write_readme(stage, report, tasks)
        manifest = {
            "schema_version": 1,
            "files": file_hashes(stage),
            "input_snapshot_files": file_hashes(source, exclude=(".DS_Store",)),
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        )
        if not output.exists():
            stage.rename(output)
        elif file_hashes(output, exclude=(".DS_Store",)) != file_hashes(stage):
            raise FileExistsError(
                f"Output path holds a different snapshot. Select a new --output: {output}"
            )
        if archive:
            temp_zip = Path(tmp) / "data.zip"
            with zipfile.ZipFile(temp_zip, "w") as z:
                for name in [*sorted(manifest["files"]), "manifest.json"]:
                    info = zipfile.ZipInfo(output.name + "/" + name, (1980, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    z.writestr(info, (output / name).read_bytes())
            with zipfile.ZipFile(temp_zip) as z:
                if z.testzip() is not None:
                    raise ValueError("Corrupt output archive")
            shutil.move(temp_zip, output.with_suffix(".zip"))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output), ensure_ascii=False, indent=2))
