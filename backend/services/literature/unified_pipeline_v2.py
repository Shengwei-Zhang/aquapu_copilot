"""Orchestrate the deterministic two-document pilot correction v2."""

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


def run_pilot_correction_v2(
    *,
    literature_dir: Path,
    settings: Settings,
) -> list[DocumentPackage]:
    """Process exactly the two approved PDFs without new model calls."""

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
        package.tables = [
            table
            for table in package.tables
            if table.table_number not in {"3.11", "4.3", "5.5", "6.3"}
        ]
        pages = _read_jsonl(output_dir / "pages.jsonl")
        package.sections = classify_sections(package.document, pages)
        package.extraction_tasks = cached_tasks
        package = build_corrected_v2(package, pages)
        (output_dir / "final_package_v2.json").write_text(
            package.model_dump_json(indent=2),
            encoding="utf-8",
        )
        packages.append(package)
    return packages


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
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
