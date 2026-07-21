"""Validate source licensing, paths, and checksums without ingesting data."""

import argparse
from pathlib import Path

from backend.services.data_manifest import load_manifest, require_redistributable


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/source_manifest.json"),
    )
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()
    manifest = load_manifest(args.manifest.resolve())
    if args.public:
        for source in manifest.sources:
            require_redistributable(source)
    print(f"Validated {len(manifest.sources)} source manifest entries.")


if __name__ == "__main__":
    main()
