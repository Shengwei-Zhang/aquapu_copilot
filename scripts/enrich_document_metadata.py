"""Enrich pilot metadata into a review queue without changing the manifest."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from backend.core.config import Settings
from backend.domain.extraction_schemas import LiteratureMetadataExtraction
from backend.llm.routing import create_routed_executor
from backend.services.literature.artifacts import read_manifest, read_pages, write_json
from backend.services.literature.llm_runner import StructuredExtractionRunner
from backend.services.literature.metadata_enrichment import (
    enrich_metadata,
    load_pdf_metadata,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--interim-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--all-documents", action="store_true")
    parser.add_argument("--document-id")
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.all_documents and not 1 <= args.limit <= 10:
        raise SystemExit("--limit must be between 1 and 10")
    if not 1 <= args.max_concurrency <= 2:
        raise SystemExit("--max-concurrency must be between 1 and 2")

    records = read_manifest(args.manifest)
    if args.document_id:
        records = [record for record in records if record.document_id == args.document_id]
    if not args.all_documents:
        records = records[: args.limit]
    if args.dry_run:
        print("\n".join(record.document_id for record in records))
        return

    settings = Settings()
    if settings.llm_provider == "deepseek" and not settings.deepseek_api_key:
        raise SystemExit("DEEPSEEK_API_KEY is required; extraction will not use mock fallback.")
    args.output.mkdir(parents=True, exist_ok=True)
    results: list[LiteratureMetadataExtraction] = []
    failures: list[dict[str, str]] = []

    def process(record: object) -> LiteratureMetadataExtraction:
        from backend.services.literature.artifacts import CorpusManifestRecord

        typed_record = CorpusManifestRecord.model_validate(record)
        output_path = args.output / f"{typed_record.document_id}.json"
        if args.resume and output_path.exists() and not args.force:
            return LiteratureMetadataExtraction.model_validate_json(
                output_path.read_text(encoding="utf-8")
            )
        runner = StructuredExtractionRunner(
            routed_executor=create_routed_executor(settings),
            cache_dir=settings.llm_cache_dir,
            usage_report_path=settings.llm_usage_report_path,
        )
        result = enrich_metadata(
            record=typed_record,
            pages=read_pages(args.interim_dir, typed_record.document_id),
            pdf_metadata=load_pdf_metadata(args.interim_dir, typed_record.document_id),
            runner=runner,
            force=args.force,
        )
        write_json(output_path, result.model_dump(mode="json"))
        return result

    with ThreadPoolExecutor(max_workers=args.max_concurrency) as executor:
        futures = {executor.submit(process, record): record.document_id for record in records}
        for future in as_completed(futures):
            document_id = futures[future]
            try:
                results.append(future.result())
                print(f"{document_id}: metadata review artifact ready")
            except Exception as exc:
                failures.append(
                    {
                        "document_id": document_id,
                        "error_type": type(exc).__name__,
                        "message": str(exc)[:500],
                    }
                )
                print(f"{document_id}: failed ({type(exc).__name__})")
    _write_results(args.output, results, failures)


def _write_results(
    output: Path,
    results: list[LiteratureMetadataExtraction],
    failures: list[dict[str, str]],
) -> None:
    path = output / "metadata_enrichment_results.csv"
    fieldnames = (
        "document_id",
        "extracted",
        "not_found",
        "ambiguous",
        "validation_error",
        "review_status",
        "error_type",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            statuses = [
                value.status.value
                for name, value in result
                if name
                in {
                    "title",
                    "authors",
                    "year",
                    "language",
                    "document_type",
                    "journal_or_university",
                    "doi",
                    "abstract",
                    "keywords",
                    "research_topic",
                    "polymer_system",
                    "substrate_types",
                    "target_properties",
                }
            ]
            writer.writerow(
                {
                    "document_id": result.document_id,
                    "extracted": statuses.count("extracted"),
                    "not_found": statuses.count("not_found"),
                    "ambiguous": statuses.count("ambiguous"),
                    "validation_error": statuses.count("validation_error"),
                    "review_status": result.review_status.value,
                    "error_type": "",
                }
            )
        for failure in failures:
            writer.writerow(
                {
                    "document_id": failure["document_id"],
                    "error_type": failure["error_type"],
                }
            )
    (output / "metadata_enrichment_failures.json").write_text(
        json.dumps(failures, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
