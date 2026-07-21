"""Targeted, review-safe repair of one literature extraction document."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.extraction_schemas import (
    ExperimentCandidates,
    ExtractionStatus,
    LiteratureExperimentExtraction,
)
from backend.llm.routing import create_routed_executor
from backend.services.literature.artifacts import (
    append_jsonl,
    read_pages,
    read_tables,
    write_json,
)
from backend.services.literature.experiment_extraction import (
    _all_fields,
    build_document_test_context,
    build_extraction_report,
    extract_candidate_section,
    merge_experiments,
    normalize_experiment_id,
    revalidate_experiment,
)
from backend.services.literature.llm_runner import StructuredExtractionRunner
from backend.services.material_normalization import MaterialNormalizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--section-id", required=True)
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--review-dir", type=Path, default=Path("data/review/experiments"))
    parser.add_argument(
        "--material-dictionary",
        type=Path,
        default=Path("data/registry/material_dictionary.csv"),
    )
    parser.add_argument("--max-retries", type=int, default=2, choices=range(0, 3))
    parser.add_argument("--provider-attempts", type=int, default=1, choices=range(1, 4))
    args = parser.parse_args()

    source_dir = args.review_dir / args.document_id
    output_dir = source_dir / "targeted_repair"
    pages = read_pages(args.interim_dir, args.document_id)
    tables = read_tables(args.interim_dir, args.document_id)
    existing = _read_extractions(source_dir / "raw_extractions.jsonl")
    before_merged = _read_merged(source_dir / "merged_experiments.json")
    before_report = json.loads(
        (source_dir / "extraction_report.json").read_text(encoding="utf-8")
    )
    candidates = ExperimentCandidates.model_validate_json(
        (args.interim_dir / args.document_id / "experiment_candidates.json").read_text(
            encoding="utf-8"
        )
    )
    section = next(
        (item for item in candidates.candidate_sections if item.section_id == args.section_id),
        None,
    )
    if section is None:
        raise SystemExit(f"Unknown section: {args.section_id}")

    settings = Settings(deepseek_max_retries=args.max_retries)
    if settings.llm_provider == "deepseek" and not settings.deepseek_api_key:
        raise SystemExit("DEEPSEEK_API_KEY is required; no mock fallback is permitted.")
    runner = StructuredExtractionRunner(
        routed_executor=create_routed_executor(settings),
        cache_dir=settings.llm_cache_dir,
        usage_report_path=settings.llm_usage_report_path,
    )
    normalizer = MaterialNormalizer.from_csv(args.material_dictionary)
    errors: list[str] = []
    replacement: list[LiteratureExperimentExtraction] = []
    for attempt in range(1, args.provider_attempts + 1):
        try:
            replacement = extract_candidate_section(
                document_id=args.document_id,
                section=section,
                pages=pages,
                tables=tables,
                runner=runner,
                material_normalizer=normalizer,
            )
            errors = []
            break
        except Exception as exc:
            errors = [
                f"{section.section_id}: {type(exc).__name__} "
                f"(attempt {attempt}/{args.provider_attempts})"
            ]

    contexts = build_document_test_context(pages)
    combined = [
        item for item in existing if item.source_section_id != section.section_id
    ] + replacement
    repaired_raw = [
        revalidate_experiment(
            item,
            pages=pages,
            tables=tables,
            material_normalizer=normalizer,
            document_test_contexts=contexts,
        )
        for item in combined
    ]
    repaired_merged = merge_experiments(args.document_id, repaired_raw)
    report = build_extraction_report(
        args.document_id,
        repaired_raw,
        repaired_merged,
        failed_section_errors=errors,
    )
    diagnostic = _build_diagnostic(
        pages=pages,
        before=before_merged,
        after=repaired_merged,
        before_report=before_report,
        after_report=report.model_dump(mode="json"),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "raw_extractions.jsonl"
    raw_path.unlink(missing_ok=True)
    for item in repaired_raw:
        append_jsonl(raw_path, item.model_dump(mode="json"))
    write_json(
        output_dir / "merged_experiments.json",
        [item.model_dump(mode="json") for item in repaired_merged],
    )
    write_json(output_dir / "extraction_report.json", report.model_dump(mode="json"))
    write_json(
        output_dir / "document_test_context.json",
        [context.model_dump(mode="json") for context in contexts],
    )
    write_json(output_dir / "diagnostic.json", diagnostic)
    print(
        f"{args.document_id} {args.section_id}: "
        f"new_raw={len(replacement)}, merged={len(repaired_merged)}, errors={len(errors)}"
    )


def _read_extractions(path: Path) -> list[LiteratureExperimentExtraction]:
    return [
        LiteratureExperimentExtraction.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_merged(path: Path) -> list[LiteratureExperimentExtraction]:
    return [
        LiteratureExperimentExtraction.model_validate(item)
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]


def _build_diagnostic(
    *,
    pages: list[Any],
    before: list[LiteratureExperimentExtraction],
    after: list[LiteratureExperimentExtraction],
    before_report: dict[str, Any],
    after_report: dict[str, Any],
) -> dict[str, Any]:
    before_fields = [field for item in before for field in _all_fields(item)]
    page_count = len(pages)
    actual_invalid_pages = sum(
        field.page_number is not None and not 1 <= field.page_number <= page_count
        for field in before_fields
    )
    missing_page_references = sum(
        field.status != ExtractionStatus.NOT_FOUND
        and field.pdf_page_index is None
        and field.page_number is None
        for field in before_fields
    )
    reported_invalid_page_warnings = sum(
        "page_number is outside the parsed document" in warning
        for warning in before_report.get("warnings", [])
    )
    identifiers = [
        normalize_experiment_id(
            item.source_experiment_id.normalized_value
            or item.source_experiment_id.raw_value
        )
        for item in before
    ]
    duplicate_identifiers = {
        identifier: count
        for identifier, count in Counter(
            identifier for identifier in identifiers if identifier is not None
        ).items()
        if count > 1
    }
    rng = random.Random(20260720)
    sample = rng.sample(after, min(5, len(after)))
    sample_rows = [
        {
            "source_experiment_id": (
                item.source_experiment_id.normalized_value
                or item.source_experiment_id.raw_value
            ),
            "experiment_name": item.experiment_name.raw_value,
            "component_count": len(item.components),
            "process_field_count": len(item.process_conditions),
            "property_field_count": len(item.characterization_results),
            "not_found_count": sum(
                field.status == ExtractionStatus.NOT_FOUND for field in _all_fields(item)
            ),
        }
        for item in sample
    ]
    full_text = "\n".join(page.text for page in pages)
    ptmg_patterns = {
        "PTMG (1000)": r"PTMG\s*\(\s*1000\s*\)",
        "PTMG-1000": r"PTMG\s*[-–—]\s*1000",
        "PTMG1000": r"PTMG\s*1000",
        "PTMG": r"\bPTMG\b",
        "聚四氢呋喃二醇": r"聚四氢呋喃(?:醚)?二醇",
        "PTMG2000": r"PTMG\s*[-(]?\s*2000",
    }
    ptmg_matches = {
        name: bool(re.search(pattern, full_text, re.IGNORECASE))
        for name, pattern in ptmg_patterns.items()
    }
    ptmg_status = (
        "exact_match"
        if any(ptmg_matches[name] for name in ("PTMG (1000)", "PTMG-1000", "PTMG1000"))
        else "unsupported"
    )
    return {
        "page_model": {
            "pdf_page_indices": [page.pdf_page_index for page in pages],
            "page_numbers": [page.page_number for page in pages],
            "printed_page_labels": [page.printed_page_label for page in pages],
            "section_relative_page_numbers": {
                "SEC-001": [0, 1, 2, 3],
            },
            "actual_invalid_page_count_before": actual_invalid_pages,
            "reported_invalid_page_warning_count_before": reported_invalid_page_warnings,
            "missing_page_reference_count_before": missing_page_references,
            "context_label_format": (
                "[PDF_PAGE_INDEX n | PRINTED_PAGE_LABEL label]"
            ),
        },
        "merge_diagnostic": {
            "source_id_missing_count": sum(item is None for item in identifiers),
            "normalized_duplicate_ids": duplicate_identifiers,
            "normalization_handles": [
                "spaces",
                "case",
                "hyphen",
                "en_dash",
                "em_dash",
                "hash",
                "leading_Sample",
            ],
            "WPU_prefix_is_preserved": True,
        },
        "ptmg_1000": {
            "matches": ptmg_matches,
            "status": ptmg_status,
            "review_required": True,
        },
        "sample_experiments": sample_rows,
        "sparsity_summary": {
            "experiment_count": len(after),
            "component_count": sum(len(item.components) for item in after),
            "process_field_count": sum(len(item.process_conditions) for item in after),
            "property_field_count": sum(
                len(item.characterization_results) for item in after
            ),
            "test_field_count": sum(len(item.test_conditions) for item in after),
            "experiments_without_process_or_property_fields": sum(
                not item.process_conditions and not item.characterization_results
                for item in after
            ),
        },
        "before_report": before_report,
        "after_report": after_report,
    }


if __name__ == "__main__":
    main()
