"""Run deterministic API-level RAG and recommendation evaluations."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _evaluate_rag(
    client: httpx.Client,
    cases: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    results = []
    failures = []
    for case in cases:
        response = client.post(
            "/api/v1/assistant/query",
            json={"question": case["question"]},
        )
        response.raise_for_status()
        answer = response.json()
        route_ok = answer["route"] == case["expected_route"]
        sources_ok = not case["requires_sources"] or bool(answer["sources"])
        passed = route_ok and sources_ok
        results.append(
            {
                "id": case["id"],
                "passed": passed,
                "route": answer["route"],
                "source_count": len(answer["sources"]),
            }
        )
        if not passed:
            failures.append(
                f"{case['id']}: expected route {case['expected_route']} and "
                f"sources={case['requires_sources']}; got route {answer['route']} "
                f"and {len(answer['sources'])} sources."
            )
    return results, failures


def _candidate_constraints_ok(
    candidate: dict[str, Any],
    case: dict[str, Any],
) -> bool:
    formulation = candidate["formulation_variables"]
    if formulation["polyol"] not in case["approved_polyols"]:
        return False
    if formulation["diisocyanate"] not in case["approved_diisocyanates"]:
        return False
    if not case["allow_crosslinker"] and formulation["crosslinker_wt_pct"] != 0:
        return False
    ranges = {item["feature"]: item for item in case.get("variable_ranges", [])}
    for feature, bounds in ranges.items():
        value = (
            formulation.get(feature)
            if feature in formulation
            else candidate["process_variables"].get(feature)
        )
        if value is None or not bounds["minimum"] <= value <= bounds["maximum"]:
            return False
    return (
        0 <= candidate["out_of_distribution_score"] <= 1
        and bool(candidate["nearest_historical_experiments"])
        and candidate["predicted_dry_peel"]["uncertainty"] >= 0
        and candidate["predicted_wet_peel"]["uncertainty"] >= 0
        and candidate["predicted_viscosity"]["uncertainty"] >= 0
    )


def _evaluate_recommendations(
    client: httpx.Client,
    cases: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    results = []
    failures = []
    for case in cases:
        payload = {key: value for key, value in case.items() if key != "id"}
        response = client.post(
            "/api/v1/recommendations/generate",
            json=payload,
        )
        response.raise_for_status()
        result = response.json()
        candidates = result["selected_candidates"]
        passed = len(candidates) == 3 and all(
            _candidate_constraints_ok(candidate, case) for candidate in candidates
        )
        results.append(
            {
                "id": case["id"],
                "passed": passed,
                "candidate_count": len(candidates),
            }
        )
        if not passed:
            failures.append(f"{case['id']}: candidate constraints or count failed.")
    return results, failures


def _evaluate_extraction(
    client: httpx.Client,
    cases: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    results = []
    failures = []
    for case in cases:
        response = client.post(
            "/api/v1/report-extraction/preview",
            files={"file": (f"{case['id']}.txt", case["text"].encode())},
        )
        response.raise_for_status()
        fields = {item["field"]: item for item in response.json()["fields"]}
        extracted = fields.get(case["field"])
        expected = case["value"]
        actual = extracted["value"] if extracted else None
        passed = extracted is not None and (
            (expected is None and extracted["status"] == "missing")
            or (
                isinstance(expected, int | float)
                and isinstance(actual, int | float)
                and abs(float(expected) - float(actual)) < 1e-6
            )
            or expected == actual
        )
        results.append({"id": case["id"], "passed": passed, "field": case["field"]})
        if not passed:
            failures.append(f"{case['id']}: expected {case['field']}={expected!r}; got {actual!r}.")
    return results, failures


def _render_report(
    rag_results: list[dict[str, Any]],
    recommendation_results: list[dict[str, Any]],
    extraction_results: list[dict[str, Any]],
    failures: list[str],
) -> str:
    rag_passed = sum(bool(item["passed"]) for item in rag_results)
    recommendation_passed = sum(bool(item["passed"]) for item in recommendation_results)
    extraction_passed = sum(bool(item["passed"]) for item in extraction_results)
    lines = [
        "# AquaPU Copilot Evaluation Report",
        "",
        f"Generated: {datetime.now(UTC).isoformat()}",
        "",
        "## Summary",
        "",
        f"- RAG/router cases: **{rag_passed}/{len(rag_results)} passed**",
        (
            "- Recommendation constraint cases: "
            f"**{recommendation_passed}/{len(recommendation_results)} passed**"
        ),
        f"- Report extraction cases: **{extraction_passed}/{len(extraction_results)} passed**",
        "",
        "## RAG and routing cases",
        "",
        "| Case | Passed | Route | Sources |",
        "|---|---|---|---:|",
        *[
            f"| {item['id']} | {item['passed']} | {item['route']} | {item['source_count']} |"
            for item in rag_results
        ],
        "",
        "## Recommendation cases",
        "",
        "| Case | Passed | Candidates |",
        "|---|---|---:|",
        *[
            f"| {item['id']} | {item['passed']} | {item['candidate_count']} |"
            for item in recommendation_results
        ],
        "",
        "## Report extraction cases",
        "",
        "| Case | Passed | Field |",
        "|---|---|---|",
        *[f"| {item['id']} | {item['passed']} | {item['field']} |" for item in extraction_results],
        "",
        "## Failures",
        "",
        *([f"- {failure}" for failure in failures] or ["- None"]),
        "",
        "## Interpretation",
        "",
        (
            "This evaluation checks deterministic routing, citation presence, output "
            "shape, approved-material constraints, uncertainty fields, OOD bounds, "
            "and historical-neighbor attachment. It does not establish scientific "
            "accuracy or industrial validity."
        ),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument(
        "--rag-cases",
        type=Path,
        default=Path("data/evaluation/rag_questions.jsonl"),
    )
    parser.add_argument(
        "--recommendation-cases",
        type=Path,
        default=Path("data/evaluation/recommendation_cases.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/evaluation_report.md"),
    )
    parser.add_argument(
        "--extraction-cases",
        type=Path,
        default=Path("data/evaluation/extraction_gold.jsonl"),
    )
    args = parser.parse_args()

    with httpx.Client(base_url=args.base_url, timeout=180.0) as client:
        rag_results, rag_failures = _evaluate_rag(
            client,
            _load_jsonl(args.rag_cases),
        )
        recommendation_cases = json.loads(args.recommendation_cases.read_text(encoding="utf-8"))
        recommendation_results, recommendation_failures = _evaluate_recommendations(
            client, recommendation_cases
        )
        extraction_results, extraction_failures = _evaluate_extraction(
            client,
            _load_jsonl(args.extraction_cases),
        )
    failures = [*rag_failures, *recommendation_failures, *extraction_failures]
    report = _render_report(
        rag_results,
        recommendation_results,
        extraction_results,
        failures,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
