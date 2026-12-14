"""Evaluate the two peel geometries separately on whole unseen studies and formulations."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import LeaveOneGroupOut

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "outputs/剥离强度文献扩充"
GEOMETRIES = ("T型剥离", "180度剥离")
IDENTIFIERS = ("row_id", "document_id", "study_group", "formulation_group")
FOREST = dict(n_estimators=96, random_state=42, min_samples_leaf=2, n_jobs=1)
MODELS = ("forest", "protocol_only", "training_median")
# The protocol-only forest uses joint preparation, pretreatment and test settings.
# The names refer to physical quantities. Group labels are never predictors.
PROTOCOL_PREFIXES = (
    "test_",
    "condition_",
    "conditioning_",
    "substrate_",
    "specimen_",
    "immersion_",
    "press_",
    "postpress_",
    "postbond_",
    "prebond_",
    "activation_",
    "lamination_",
    "coat_",
    "replicate_count_",
    "cure_",
    "plasma_",
    "freeze_",
    "aging_",
    "agingtime_",
)
PROTOCOL_NAMES = {"peel_geometry", "replicate_count", "water_condition", "substrate"}
MODES = ("leave_study_out", "leave_formulation_out_within_document")


def is_protocol(name):
    return name in PROTOCOL_NAMES or name.startswith(PROTOCOL_PREFIXES)


def numeric(text):
    try:
        value = float(text)
        return value if math.isfinite(value) else None
    except ValueError:
        return None


def read_matrix(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {*IDENTIFIERS, "y", "unit"}
        names = reader.fieldnames or []
        if required - set(names) or len(set(names)) != len(names):
            raise ValueError(f"Missing or duplicate columns in {path.name}")
        features = [name[3:] for name in names if name.startswith("x__")]
        if not features or set(features) & (required | {"sample", "protocol_group", "split"}):
            raise ValueError(f"Missing predictors or metadata leakage in {path.name}")
        rows = []
        for record in reader:
            if (
                any(not record[key] for key in IDENTIFIERS)
                or record["unit"].strip() != "N/mm"
                or numeric(record["y"]) is None
            ):
                raise ValueError(f"Invalid observation {record['row_id']} in {path.name}")
            rows.append(
                {
                    **{key: record[key] for key in IDENTIFIERS},
                    "y": float(record["y"]),
                    "x": {
                        name: value.strip()
                        for name in features
                        if (value := record["x__" + name]).strip()
                    },
                }
            )
    if len(rows) != len({r["row_id"] for r in rows}) or not rows:
        raise ValueError(f"Duplicate observations or empty inputs in {path.name}")
    by_doc = defaultdict(set)
    for r in rows:
        by_doc[r["document_id"]].add(r["study_group"])
    if any(len(groups) != 1 for groups in by_doc.values()):
        raise ValueError(f"A document appears in multiple study groups in {path.name}")
    return rows


def fit_forest(train, allowed):
    """All feature selection, type inference, imputation and category encoding use train only."""
    observed = defaultdict(list)
    for row in train:
        for name, value in row["x"].items():
            if allowed(name):
                observed[name].append(value)
    schema = {}
    for name, values in observed.items():
        unique = set(values)
        if len(unique) < 2:
            continue
        if all(numeric(v) is not None for v in unique):
            converted = [float(v) for v in values]
            if min(converted) != max(converted):
                schema[name] = median(converted)
        else:
            schema[name] = None
    if not schema:
        return schema, None, None
    vectorizer = DictVectorizer()
    x_train = vectorizer.fit_transform(encode_features(train, schema))
    forest = RandomForestRegressor(**FOREST).fit(x_train, [r["y"] for r in train])
    return schema, vectorizer, forest


def encode_features(rows, schema):
    for row in rows:
        encoded = {}
        for name, replacement in schema.items():
            raw = row["x"].get(name)
            if replacement is None:
                if raw is not None:
                    encoded[name] = raw
                continue
            number = None if raw is None else numeric(raw)
            encoded[name] = replacement if number is None else number
            encoded[name + "__missing"] = float(number is None)
        yield encoded


def fit_predict(train, test, allowed):
    schema, vectorizer, forest = fit_forest(train, allowed)
    if not schema:
        return [median(r["y"] for r in train)] * len(test), [], []
    shared = sorted(k for k in schema if any(k in row["x"] for row in test))
    matrix = vectorizer.transform(encode_features(test, schema))
    return forest.predict(matrix).tolist(), sorted(schema), shared


def mean_errors(rows):
    return {model + "_mae": fmean(r[model + "_abs_error"] for r in rows) for model in MODELS}


def evaluate_fold(geometry, mode, scope, held_out, train, test):
    full, available, shared = fit_predict(train, test, lambda _: True)
    protocol, protocol_used, _ = fit_predict(train, test, is_protocol)
    baseline = median(r["y"] for r in train)
    fold_info = {"geometry": geometry, "mode": mode, "scope": scope, "held_out": held_out}
    predictions = []
    for row, y_rf, y_protocol in zip(test, full, protocol, strict=True):
        estimates = {"forest": y_rf, "protocol_only": y_protocol, "training_median": baseline}
        predictions.append(
            {
                **fold_info,
                **{key: row[key] for key in IDENTIFIERS},
                "y": row["y"],
                "unit": "N/mm",
                **{key + "_prediction": pred for key, pred in estimates.items()},
                **{key + "_abs_error": abs(pred - row["y"]) for key, pred in estimates.items()},
            }
        )
    fold = {
        **fold_info,
        "n_train": len(train),
        "n_test": len(test),
        "n_train_studies": len({r["study_group"] for r in train}),
        "n_train_formulations": len({(r["document_id"], r["formulation_group"]) for r in train}),
        "n_variable_train_features": len(available),
        "n_shared_features": len(shared),
        "n_shared_recipe_features": sum(not is_protocol(k) for k in shared),
        "shared_features": "|".join(shared),
        "protocol_only_training_columns": "|".join(protocol_used),
        **mean_errors(predictions),
    }
    return fold, predictions


def evaluate_scope(geometry, mode, scope, rows, grouping, predictions, folds):
    groups = [row[grouping] for row in rows]
    if len(set(groups)) < 2:
        return False
    for train_idx, test_idx in LeaveOneGroupOut().split(np.zeros(len(rows)), groups=groups):
        train = [rows[i] for i in train_idx]
        test = [rows[i] for i in test_idx]
        held_out = test[0][grouping]
        fold, pred = evaluate_fold(geometry, mode, scope, held_out, train, test)
        folds.append(fold)
        predictions.extend(pred)
    return True


def summarize(predictions, folds):
    if not predictions:
        return {"n_folds": 0, "n_rows": 0}
    doc_rows = defaultdict(list)
    for r in predictions:
        doc_rows[r["document_id"]].append(r)
    documents = {
        doc: {
            "n_rows": len(rows),
            "n_formulations": len({r["formulation_group"] for r in rows}),
            **mean_errors(rows),
        }
        for doc, rows in sorted(doc_rows.items())
    }
    return {
        "n_folds": len(folds),
        "n_rows": len(predictions),
        "n_documents": len(documents),
        "pooled": mean_errors(predictions),
        "macro_over_folds": {key + "_mae": fmean(r[key + "_mae"] for r in folds) for key in MODELS},
        "macro_over_documents": {
            key + "_mae": fmean(r[key + "_mae"] for r in documents.values()) for key in MODELS
        },
        "folds_without_variable_training_inputs": sum(
            not r["n_variable_train_features"] for r in folds
        ),
        "folds_without_shared_recipe_feature": sum(
            not r["n_shared_recipe_features"] for r in folds
        ),
        "folds_forest_beats_median": sum(r["forest_mae"] < r["training_median_mae"] for r in folds),
        "folds_forest_beats_protocol": sum(r["forest_mae"] < r["protocol_only_mae"] for r in folds),
        "by_document": documents,
    }


def write_csv(path, rows, default_fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else default_fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(directory=DEFAULT_DIR, output=None):
    directory = Path(directory)
    output = Path(output) if output else directory
    predictions, folds = [], []
    report = {
        "metric": "Mean absolute error (N/mm)",
        "scikit_learn_version": sklearn.__version__,
        "forest_parameters": FOREST,
        "protocol_feature_prefixes": list(PROTOCOL_PREFIXES),
        "protocol_feature_names": sorted(PROTOCOL_NAMES),
        "protocol_includes": "Joint preparation, substrate treatments and test conditions.",
        "method": (
            "One forest per fold for all inputs and one for protocol only. "
            "Training-fold median is the baseline and the fallback for constant inputs."
        ),
        "macro_over_folds": "Equal weight per held-out study or formulation, according to mode.",
        "macro_over_documents": "Equal weight per document after averaging its absolute errors.",
        "targets": {},
    }
    for geometry in GEOMETRIES:
        rows = read_matrix(directory / (geometry + ".csv"))
        by_doc = defaultdict(list)
        for r in rows:
            by_doc[r["document_id"]].append(r)
        result = {}
        for mode in MODES:
            pred, group_errors, skipped = [], [], []
            if mode == "leave_study_out":
                if not evaluate_scope(
                    geometry, mode, "all", rows, "study_group", pred, group_errors
                ):
                    skipped = list(by_doc)
            else:
                for doc, doc_rows in sorted(by_doc.items()):
                    if not evaluate_scope(
                        geometry, mode, doc, doc_rows, "formulation_group", pred, group_errors
                    ):
                        skipped.append(doc)
            expected = {r["row_id"] for r in rows if r["document_id"] not in skipped}
            if expected != {r["row_id"] for r in pred} or len(pred) != len(expected):
                raise ValueError(
                    f"Incomplete or repeated out-of-fold predictions in {geometry} {mode}"
                )
            result[mode] = {
                **summarize(pred, group_errors),
                "skipped_documents_single_group": sorted(skipped),
            }
            predictions.extend(pred)
            folds.extend(group_errors)
        report["targets"][geometry] = result

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        write_csv(stage / "验证_逐行预测.csv", predictions, ["geometry", "mode", *IDENTIFIERS])
        write_csv(stage / "验证_逐组误差.csv", folds, ["geometry", "mode", "scope", "held_out"])
        (stage / "验证_汇总.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        for path in stage.iterdir():
            path.replace(output / path.name)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", "--input-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    report = evaluate(args.data_dir, args.output_dir)
    for geometry, modes in report["targets"].items():
        for mode, result in modes.items():
            print(geometry, mode, result["n_folds"], "folds", result.get("pooled", {}))
