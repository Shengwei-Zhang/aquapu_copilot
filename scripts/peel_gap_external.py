"""External PET/PE test on patent formulations from two previously unseen groups."""

import csv
import json
from collections import Counter
from pathlib import Path

from scripts.evaluate_peel_expansion import (
    FOREST,
    evaluate_fold,
    is_protocol,
    mean_errors,
    numeric,
    read_matrix,
    write_csv,
)

TARGET_DOCS = {"CN104087236B", "CN111748309B"}
AUX_DOC = "CN101456942A"


def feature_range(train, test):
    """Report measurement support for each test value, including unseen predictor columns."""
    rows = []
    train_values = {}
    for training_row in train:
        for name, value in training_row["x"].items():
            train_values.setdefault(name, set()).add(value)
    names = sorted(set(train_values) | {key for row in test for key in row["x"]})
    for row in test:
        for key in names:
            seen = sorted(train_values.get(key, ()))
            raw = row["x"].get(key)
            numbers = [numeric(v) for v in seen]
            quantitative = bool(seen) and None not in numbers
            support = sorted(set(numbers)) if quantitative else seen
            if raw is None:
                state = "missing_in_test"
            elif not seen:
                state = "absent_in_train"
            elif not quantitative:
                state = "seen_category" if raw in seen else "unseen_category"
            elif numeric(raw) is None:
                state = "type_mismatch"
            elif support[0] <= float(raw) <= support[-1]:
                state = "in_numeric_range"
            else:
                state = "outside_numeric_range"
            rows.append(
                {
                    "row_id": row["row_id"],
                    "document_id": row["document_id"],
                    "feature": key,
                    "feature_role": "protocol" if is_protocol(key) else "recipe",
                    "test_value": raw,
                    "train_min": support[0] if quantitative else None,
                    "train_max": support[-1] if quantitative else None,
                    "train_categories": json.dumps(seen, ensure_ascii=False)
                    if seen and not quantitative
                    else None,
                    "varies_in_train": len(support) > 1,
                    "status": state,
                }
            )
    return rows


def run_external(out: Path, previous_row_ids: set[str]):
    path = out / "T型剥离.csv"
    rows = read_matrix(path)
    roles = {}
    for row in rows:
        substrate = "".join(row["x"].get("substrate_pair", "").upper().split())
        key, doc = row["row_id"], row["document_id"]
        if key in previous_row_ids and substrate in {"PET/PE", "PET/PE40"}:
            roles[key] = "previous_train"
        elif key not in previous_row_ids and doc in TARGET_DOCS and substrate == "PET/PE":
            roles[key] = "external_test"
        elif key not in previous_row_ids and doc == AUX_DOC and substrate in {"BOPET/PE", "PET/PE"}:
            roles[key] = "auxiliary_bopet"
    train = [r for r in rows if roles.get(r["row_id"]) == "previous_train"]
    test = [r for r in rows if roles.get(r["row_id"]) == "external_test"]
    aux_count = sum(role == "auxiliary_bopet" for role in roles.values())
    if len(train) != 23 or Counter(r["document_id"] for r in test) != {k: 5 for k in TARGET_DOCS}:
        raise ValueError("External scope differs from the reviewed 23 training and 10 test records")
    if aux_count != 5:
        raise ValueError("Incomplete auxiliary BOPET/PE study")
    train_groups = {r["study_group"] for r in train}
    test_groups = {r["study_group"] for r in test}
    if len(test_groups) != 2 or train_groups & test_groups:
        raise ValueError("External test studies overlap each other or the PET/PE training set")

    with path.open(encoding="utf-8-sig", newline="") as stream:
        subset = [
            dict(external_role=roles[r["row_id"]], **r)
            for r in csv.DictReader(stream)
            if r["row_id"] in roles
        ]
    fold, predictions = evaluate_fold(
        "T型剥离", "external_pet_pe", "previous_pet_pe", "new_groups", train, test
    )
    details = feature_range(train, test)
    support_by_doc = {}
    for doc in sorted(TARGET_DOCS):
        selected = [r for r in test if r["document_id"] == doc]
        shared = sorted(
            {
                r["feature"]
                for r in details
                if r["document_id"] == doc
                and r["feature_role"] == "recipe"
                and r["varies_in_train"]
                and r["test_value"] is not None
            }
        )
        both_vary = [k for k in shared if len({r["x"][k] for r in selected if k in r["x"]}) > 1]
        support_by_doc[doc] = {
            "study_group": selected[0]["study_group"],
            "n": len(selected),
            "shared_variable_train_recipe_features": shared,
            "recipe_features_varying_in_train_and_heldout_document": both_vary,
            **mean_errors([r for r in predictions if r["document_id"] == doc]),
        }
    report = {
        "train_rows": len(train),
        "test_rows": len(test),
        "auxiliary_bopet_rows": aux_count,
        "train_study_groups": sorted(train_groups),
        "test_study_groups": sorted(test_groups),
        "train_documents": sorted({r["document_id"] for r in train}),
        "model": FOREST,
        "metric": "mean absolute error (N/mm)",
        "pooled": mean_errors(predictions),
        "by_document": support_by_doc,
        "shared_variable_train_recipe_features": sorted(
            {
                key
                for info in support_by_doc.values()
                for key in info["shared_variable_train_recipe_features"]
            }
        ),
        "fold": fold,
        "test_value_support_counts": dict(Counter(r["status"] for r in details)),
        "scope": "Only previously available PET/PE and PET/PE40 are used for fitting. "
        "BOPET/PE shares a training team and appears only as auxiliary data.",
    }
    write_csv(out / "PET_PE_外测子集.csv", subset, [])
    write_csv(out / "PET_PE_外测预测.csv", predictions, [])
    write_csv(out / "PET_PE_特征覆盖与范围.csv", details, [])
    (out / "PET_PE_外测报告.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
