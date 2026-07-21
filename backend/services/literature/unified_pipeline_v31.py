"""Apply v3.1 semantic hardening to existing v3 pilot packages."""

import json
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.services.literature.unified_hardening_v31 import (
    harden_semantics_v31,
)
from backend.services.literature.unified_pipeline_v3 import run_pilot_semantic_v3
from backend.services.literature.unified_preprocessing import PILOT_DOCUMENTS


def run_pilot_hardening_v31(
    *,
    literature_dir: Path,
    settings: Settings,
) -> tuple[list[DocumentPackage], dict[str, list[dict[str, Any]]]]:
    """Harden exactly the pilot allow-list, reusing v3 numeric extraction."""

    package_paths = {
        document_id: (settings.unified_interim_dir / document_id / "final_package_v3.json")
        for document_id in PILOT_DOCUMENTS
    }
    if not all(path.exists() for path in package_paths.values()):
        run_pilot_semantic_v3(
            literature_dir=literature_dir,
            settings=settings,
        )
    packages: list[DocumentPackage] = []
    validations: dict[str, list[dict[str, Any]]] = {
        "material_links": [],
        "figure_classification": [],
        "observation_quality": [],
    }
    for document_id in PILOT_DOCUMENTS:
        output_dir = settings.unified_interim_dir / document_id
        package = DocumentPackage.model_validate_json(
            (output_dir / "final_package_v3.json").read_text(encoding="utf-8")
        )
        pages = _read_jsonl(output_dir / "pages.jsonl")
        result = harden_semantics_v31(package, pages)
        for key, rows in result.items():
            validations[key].extend(rows)
        (output_dir / "final_package_v31.json").write_text(
            package.model_dump_json(indent=2),
            encoding="utf-8",
        )
        packages.append(package)
    return packages, validations


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
