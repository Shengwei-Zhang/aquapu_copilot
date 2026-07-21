"""Run semantic correction v3 for exactly the two approved pilot documents."""

import json
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.unified_extraction_schemas import (
    DocumentPackage,
    ExtractionTaskRecord,
)
from backend.services.literature.unified_correction_v2 import build_corrected_v2
from backend.services.literature.unified_preprocessing import (
    PILOT_DOCUMENTS,
    LocalVisionProvider,
    NativeTextTableProvider,
    PyMuPDFDocumentParser,
)
from backend.services.literature.unified_router import classify_sections
from backend.services.literature.unified_semantic_v3 import build_semantic_v3
from backend.services.literature.unified_validation_v3 import (
    evaluate_gold,
    validate_table_cells,
    validate_table_completeness,
)


def run_pilot_semantic_v3(
    *,
    literature_dir: Path,
    settings: Settings,
    gold_dir: Path = Path("evaluation/gold"),
) -> tuple[
    list[DocumentPackage],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Process the fixed pilot allow-list without making model calls."""

    parser = PyMuPDFDocumentParser(
        table_provider=NativeTextTableProvider(),
        vision_provider=LocalVisionProvider(settings.local_ocr_command),
    )
    packages: list[DocumentPackage] = []
    for document_id, config in PILOT_DOCUMENTS.items():
        output_dir = settings.unified_interim_dir / document_id
        cached_tasks = _read_existing_valid_tasks(output_dir / "final_package.json")
        package = parser.parse(
            document_id=document_id,
            pdf_path=literature_dir / str(config["filename"]),
            output_dir=output_dir,
        )
        pages = _read_jsonl(output_dir / "pages.jsonl")
        package.sections = classify_sections(package.document, pages)
        package.extraction_tasks = cached_tasks
        package = build_corrected_v2(package, pages)
        package = build_semantic_v3(package, pages)
        packages.append(package)
    completeness = validate_table_completeness(packages)
    cells = validate_table_cells(packages)
    evaluate_gold(packages, gold_dir)
    for package in packages:
        output_dir = settings.unified_interim_dir / package.document.document_id
        (output_dir / "final_package_v3.json").write_text(
            package.model_dump_json(indent=2),
            encoding="utf-8",
        )
    return packages, cells, completeness


def _read_existing_valid_tasks(path: Path) -> list[ExtractionTaskRecord]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        ExtractionTaskRecord.model_validate(record)
        for record in data.get("extraction_tasks", [])
        if record.get("success") is True
    ]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
