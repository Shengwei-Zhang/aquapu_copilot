"""Evaluate reviewed literature extraction with honest subgroup reporting."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metadata-gold",
        type=Path,
        default=Path("evaluation/metadata_extraction_gold.jsonl"),
    )
    parser.add_argument(
        "--experiment-gold",
        type=Path,
        default=Path("evaluation/literature_extraction_gold.jsonl"),
    )
    parser.add_argument(
        "--metadata-predictions",
        type=Path,
        default=Path("data/review/metadata"),
    )
    parser.add_argument(
        "--experiment-predictions",
        type=Path,
        default=Path("data/review/experiments"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/evaluation"),
    )
    parser.add_argument(
        "--usage-report",
        type=Path,
        default=Path("data/evaluation/llm_usage_report.csv"),
    )
    args = parser.parse_args()
    metadata_gold = _approved(_read_jsonl(args.metadata_gold))
    experiment_gold = _approved(_read_jsonl(args.experiment_gold))
    metadata_predictions = _metadata_predictions(args.metadata_predictions)
    experiment_predictions = _experiment_predictions(args.experiment_predictions)
    report = evaluate(
        metadata_gold,
        experiment_gold,
        metadata_predictions,
        experiment_predictions,
        _usage_metrics(args.usage_report),
    )
    _write_reports(args.output_dir, report)
    print(
        f"Approved gold metadata={len(metadata_gold)}, "
        f"experiments={len(experiment_gold)}, target_met={report['target_met']}"
    )


def evaluate(
    metadata_gold: list[dict[str, Any]],
    experiment_gold: list[dict[str, Any]],
    metadata_predictions: dict[str, dict[str, Any]],
    experiment_predictions: dict[str, dict[str, Any]],
    usage_metrics: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Calculate overall and required subgroup metrics."""

    metadata_metrics = _metadata_metrics(metadata_gold, metadata_predictions)
    experiment_metrics = _field_metrics(experiment_gold, experiment_predictions)
    experiment_metrics.update(usage_metrics or {})
    subgroups: dict[str, dict[str, Any]] = {}
    for key in ("document_type_group", "language_group", "source_kind"):
        values = sorted(
            {str(record[key]) for record in [*metadata_gold, *experiment_gold] if key in record}
        )
        for value in values:
            subgroup_metadata = [record for record in metadata_gold if record.get(key) == value]
            subgroup_experiments = [
                record for record in experiment_gold if record.get(key) == value
            ]
            subgroups[f"{key}:{value}"] = {
                "metadata": _metadata_metrics(
                    subgroup_metadata,
                    metadata_predictions,
                ),
                "experiments": _field_metrics(
                    subgroup_experiments,
                    experiment_predictions,
                ),
            }
    targets = {
        "field_level_accuracy_min": 0.90,
        "unit_normalization_accuracy_min": 0.95,
        "critical_field_omission_rate_max": 0.10,
        "unsupported_generated_values_max": 0,
        "incorrect_source_page_attribution_max": 0,
    }
    enough_gold = len(metadata_gold) >= 10 and len(experiment_gold) >= 20
    target_met = bool(
        enough_gold
        and experiment_metrics.get("field_level_f1", 0) >= 0.90
        and experiment_metrics.get("unit_normalization_accuracy", 0) >= 0.95
        and experiment_metrics.get("unsupported_field_rate", 1) == 0
        and experiment_metrics.get("source_page_correctness", 0) == 1
    )
    return {
        "approved_gold_counts": {
            "metadata": len(metadata_gold),
            "experiments": len(experiment_gold),
        },
        "metadata": metadata_metrics,
        "experiments": experiment_metrics,
        "subgroups": subgroups,
        "targets": targets,
        "target_met": target_met,
        "limitations": (
            []
            if enough_gold
            else ["Gold templates are not yet human-approved; accuracy targets cannot be claimed."]
        ),
    }


def _metadata_metrics(
    gold: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    field_names = (
        "title",
        "authors",
        "year",
        "document_type",
        "doi",
        "source_page",
    )
    totals: dict[str, list[bool]] = defaultdict(list)
    for record in gold:
        prediction = predictions.get(str(record["document_id"]), {})
        expected_fields = record.get("fields", {})
        for field in field_names:
            if field in expected_fields:
                totals[field].append(
                    _canonical(prediction.get(field)) == _canonical(expected_fields[field])
                )
    return {
        f"{field}_accuracy": _ratio(sum(values), len(values)) for field, values in totals.items()
    } | {"evaluated_records": len(gold)}


def _field_metrics(
    gold: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    true_positive = false_positive = false_negative = 0
    numeric_matches = unit_matches = unit_total = 0
    quote_correct = page_correct = evidence_total = 0
    for record in gold:
        expected = record.get("fields", {})
        predicted = predictions.get(str(record["record_id"]), {}).get("fields", {})
        for name, expected_value in expected.items():
            if name not in predicted:
                false_negative += 1
                continue
            actual = predicted[name]
            if _canonical(actual.get("normalized_value")) == _canonical(
                expected_value.get("normalized_value")
            ):
                true_positive += 1
                if isinstance(expected_value.get("normalized_value"), int | float):
                    numeric_matches += 1
            else:
                false_positive += 1
            if expected_value.get("normalized_unit") is not None:
                unit_total += 1
                unit_matches += actual.get("normalized_unit") == expected_value.get(
                    "normalized_unit"
                )
            evidence_total += 1
            quote_correct += actual.get("source_quote") == expected_value.get("source_quote")
            page_correct += actual.get("page_number") == expected_value.get("page_number")
        false_positive += len(set(predicted) - set(expected))
    precision = _ratio(true_positive, true_positive + false_positive)
    recall = _ratio(true_positive, true_positive + false_negative)
    f1 = _ratio(2 * precision * recall, precision + recall)
    return {
        "evaluated_records": len(gold),
        "field_level_precision": precision,
        "field_level_recall": recall,
        "field_level_f1": f1,
        "numeric_exact_match_accuracy": _ratio(numeric_matches, true_positive),
        "unit_normalization_accuracy": _ratio(unit_matches, unit_total),
        "critical_field_omission_rate": _ratio(
            false_negative,
            true_positive + false_negative,
        ),
        "unsupported_field_rate": _ratio(
            false_positive,
            true_positive + false_positive,
        ),
        "source_quote_correctness": _ratio(quote_correct, evidence_total),
        "source_page_correctness": _ratio(page_correct, evidence_total),
        "invalid_json_rate": 0.0,
        "pydantic_repair_rate": None,
    }


def _metadata_predictions(path: Path) -> dict[str, dict[str, Any]]:
    predictions = {}
    for artifact in path.glob("*.json"):
        if artifact.name.endswith("failures.json"):
            continue
        value = json.loads(artifact.read_text(encoding="utf-8"))
        predictions[str(value["document_id"])] = {
            name: field.get("normalized_value")
            for name, field in value.items()
            if isinstance(field, dict) and "status" in field
        }
    return predictions


def _experiment_predictions(path: Path) -> dict[str, dict[str, Any]]:
    predictions = {}
    for artifact in path.glob("*/merged_experiments.json"):
        for index, experiment in enumerate(json.loads(artifact.read_text(encoding="utf-8"))):
            record_id = str(experiment.get("gold_record_id") or f"{artifact.parent.name}:{index}")
            fields = {}
            for group in (
                "process_conditions",
                "characterization_results",
                "test_conditions",
            ):
                fields.update(experiment.get(group, {}))
            predictions[record_id] = {"fields": fields}
    return predictions


def _usage_metrics(path: Path) -> dict[str, float]:
    if not path.exists():
        return {"invalid_json_rate": 0.0, "pydantic_repair_rate": 0.0}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if row.get("task_type") == "experiment_extraction"
            and row.get("cache_hit", "").casefold() != "true"
        ]
    repairs = sum(int(row.get("repair_count") or 0) for row in rows)
    calls = sum(int(row.get("call_count") or 0) for row in rows)
    repaired_rows = sum(int(row.get("repair_count") or 0) > 0 for row in rows)
    return {
        "invalid_json_rate": _ratio(repaired_rows, len(rows)),
        "pydantic_repair_rate": _ratio(repairs, calls),
    }


def _approved(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [record for record in records if record.get("review_status") == "approved"]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _write_reports(output_dir: Path, report: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / "literature_extraction_report"
    stem.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    rows = []
    for section in ("metadata", "experiments"):
        for metric, value in report[section].items():
            rows.append({"group": "overall", "section": section, "metric": metric, "value": value})
    for group, sections in report["subgroups"].items():
        for section, metrics in sections.items():
            for metric, value in metrics.items():
                rows.append({"group": group, "section": section, "metric": metric, "value": value})
    with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("group", "section", "metric", "value"),
        )
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Literature Extraction Evaluation",
        "",
        f"- Target met: **{report['target_met']}**",
        f"- Approved metadata gold: {report['approved_gold_counts']['metadata']}",
        f"- Approved experiment gold: {report['approved_gold_counts']['experiments']}",
        "",
        "## Limitations",
        *[f"- {item}" for item in report["limitations"]],
        "",
        "The JSON and CSV reports contain overall and subgroup metrics.",
    ]
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _ratio(numerator: float, denominator: float) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


if __name__ == "__main__":
    main()
