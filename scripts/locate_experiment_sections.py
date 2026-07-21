"""Locate experiment-like sections in a small parsed pilot corpus."""

import argparse
from pathlib import Path

from backend.services.literature.artifacts import (
    read_manifest,
    read_pages,
    read_tables,
    write_json,
)
from backend.services.literature.experiment_section_locator import (
    locate_experiment_sections,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--interim-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--all-documents", action="store_true")
    parser.add_argument("--document-id")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not args.all_documents and not 1 <= args.limit <= 10:
        raise SystemExit("--limit must be between 1 and 10")

    records = read_manifest(args.manifest)
    if args.document_id:
        records = [record for record in records if record.document_id == args.document_id]
    selected_records = records if args.all_documents else records[: args.limit]
    for record in selected_records:
        output = args.interim_dir / record.document_id / "experiment_candidates.json"
        if output.exists() and not args.force:
            print(f"{record.document_id}: existing candidates retained")
            continue
        result = locate_experiment_sections(
            record.document_id,
            read_pages(args.interim_dir, record.document_id),
            read_tables(args.interim_dir, record.document_id),
        )
        write_json(output, result.model_dump(mode="json"))
        print(f"{record.document_id}: {len(result.candidate_sections)} candidate sections")


if __name__ == "__main__":
    main()
