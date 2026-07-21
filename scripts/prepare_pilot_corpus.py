"""Prepare deterministic Phase 1 artifacts for a small pilot corpus."""

import argparse
from pathlib import Path

from backend.services.literature.corpus_prepare import prepare_pilot_corpus


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=Path("data/real_data/literature_manifest.json"),
    )
    parser.add_argument(
        "--literature-dir",
        type=Path,
        default=Path("data/real_data/literature"),
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=Path("data/registry/pilot_manifest.csv"),
    )
    parser.add_argument(
        "--interim-dir",
        type=Path,
        default=Path("data/interim"),
    )
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--all-documents", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    records = prepare_pilot_corpus(
        source_manifest=args.source_manifest,
        literature_dir=args.literature_dir,
        output_manifest=args.output_manifest,
        interim_dir=args.interim_dir,
        limit=args.limit,
        all_documents=args.all_documents,
        force=args.force,
    )
    print(f"Prepared {len(records)} pilot documents in {args.interim_dir}.")


if __name__ == "__main__":
    main()
