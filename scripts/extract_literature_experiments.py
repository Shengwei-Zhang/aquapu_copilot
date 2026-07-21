"""Extract bounded pilot experiments into a human-review queue."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from backend.core.config import Settings
from backend.domain.extraction_schemas import ExperimentCandidates
from backend.llm.routing import create_routed_executor
from backend.services.literature.artifacts import (
    append_jsonl,
    read_manifest,
    read_pages,
    read_tables,
    write_json,
)
from backend.services.literature.experiment_extraction import (
    build_extraction_report,
    extract_candidate_section,
    merge_experiments,
)
from backend.services.literature.llm_runner import StructuredExtractionRunner
from backend.services.material_normalization import MaterialNormalizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--interim-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--material-dictionary", type=Path, default=Path("data/registry/material_dictionary.csv")
    )
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--all-documents", action="store_true")
    parser.add_argument("--all-sections", action="store_true")
    parser.add_argument("--document-id")
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--max-sections-per-document", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.all_documents and not 1 <= args.limit <= 10:
        raise SystemExit("--limit must be between 1 and 10")
    if not 1 <= args.max_concurrency <= 2:
        raise SystemExit("--max-concurrency must be between 1 and 2")
    candidate_dir = args.candidate_dir or args.interim_dir
    records = read_manifest(args.manifest)
    if args.document_id:
        records = [record for record in records if record.document_id == args.document_id]
    if not args.all_documents:
        records = records[: args.limit]
    if args.dry_run:
        for record in records:
            print(record.document_id)
        return

    settings = Settings()
    if settings.llm_provider == "deepseek" and not settings.deepseek_api_key:
        raise SystemExit("DEEPSEEK_API_KEY is required; extraction will not use mock fallback.")
    material_normalizer = MaterialNormalizer.from_csv(args.material_dictionary)

    def process(document_id: str) -> tuple[str, int, int]:
        document_output = args.output / document_id
        merged_path = document_output / "merged_experiments.json"
        if args.resume and merged_path.exists() and not args.force:
            existing = json.loads(merged_path.read_text(encoding="utf-8"))
            return document_id, len(existing), len(existing)
        pages = read_pages(args.interim_dir, document_id)
        tables = read_tables(args.interim_dir, document_id)
        candidate_path = candidate_dir / document_id / "experiment_candidates.json"
        candidates = ExperimentCandidates.model_validate_json(
            candidate_path.read_text(encoding="utf-8")
        )
        runner = StructuredExtractionRunner(
            routed_executor=create_routed_executor(settings),
            cache_dir=settings.llm_cache_dir,
            usage_report_path=settings.llm_usage_report_path,
        )
        raw = []
        errors: list[str] = []
        sections = (
            candidates.candidate_sections
            if args.all_sections
            else candidates.candidate_sections[: args.max_sections_per_document]
        )
        for section in sections:
            try:
                raw.extend(
                    extract_candidate_section(
                        document_id=document_id,
                        section=section,
                        pages=pages,
                        tables=tables,
                        runner=runner,
                        material_normalizer=material_normalizer,
                        force=args.force,
                    )
                )
            except Exception as exc:
                errors.append(f"{section.section_id}: {type(exc).__name__}")
        merged = merge_experiments(document_id, raw)
        report = build_extraction_report(
            document_id,
            raw,
            merged,
            failed_section_errors=errors,
        )
        document_output.mkdir(parents=True, exist_ok=True)
        raw_path = document_output / "raw_extractions.jsonl"
        raw_path.unlink(missing_ok=True)
        for extraction in raw:
            append_jsonl(raw_path, extraction.model_dump(mode="json"))
        write_json(merged_path, [item.model_dump(mode="json") for item in merged])
        write_json(
            document_output / "extraction_report.json",
            report.model_dump(mode="json"),
        )
        return document_id, len(raw), len(merged)

    with ThreadPoolExecutor(max_workers=args.max_concurrency) as executor:
        futures = {
            executor.submit(process, record.document_id): record.document_id for record in records
        }
        for future in as_completed(futures):
            document_id = futures[future]
            try:
                _, raw_count, merged_count = future.result()
                print(f"{document_id}: raw={raw_count}, merged={merged_count}")
            except Exception as exc:
                print(f"{document_id}: failed ({type(exc).__name__})")


if __name__ == "__main__":
    main()
