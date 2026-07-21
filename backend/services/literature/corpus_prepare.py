"""Compatibility builder for the missing deterministic Phase 1 pilot artifacts."""

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import pymupdf

from backend.services.literature.artifacts import append_jsonl, write_json

MANIFEST_FIELDS = (
    "document_id",
    "sha256",
    "filename",
    "relative_path",
    "file_size",
    "page_count",
    "text_native",
    "needs_ocr",
    "duplicate_of",
    "parse_status",
    "parser_used",
    "parse_quality_score",
    "title",
    "authors",
    "year",
    "document_type",
    "journal_or_university",
    "doi",
    "relevance_status",
)


def prepare_pilot_corpus(
    *,
    source_manifest: Path,
    literature_dir: Path,
    output_manifest: Path,
    interim_dir: Path,
    limit: int,
    all_documents: bool = False,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Generate deterministic artifacts for a small relevant pilot only."""

    if limit < 1 or (limit > 10 and not all_documents):
        raise ValueError("Pilot limit must be between 1 and 10.")
    payload = json.loads(source_manifest.read_text(encoding="utf-8"))
    source_records = payload.get("sources", [])
    selected = (
        [source for source in source_records if not source.get("duplicate_of")]
        if all_documents
        else _select_pilot(source_records, limit)
    )
    records: list[dict[str, Any]] = []
    for source in selected:
        path = literature_dir / str(source["filename"])
        document_id = str(source["source_id"])
        output_dir = interim_dir / document_id
        document_path = output_dir / "document.json"
        if document_path.exists() and not force:
            existing = json.loads(document_path.read_text(encoding="utf-8"))
            records.append(existing["manifest_record"])
            continue
        records.append(
            prepare_corpus_document(
                path=path,
                document_id=document_id,
                literature_dir=literature_dir,
                output_dir=output_dir,
                source_title=str(source.get("title") or ""),
            )
        )
    _write_manifest(output_manifest, records)
    return records


def prepare_corpus_document(
    *,
    path: Path,
    document_id: str,
    literature_dir: Path,
    output_dir: Path,
    source_title: str = "",
) -> dict[str, Any]:
    """Parse one explicitly selected corpus PDF into Phase 1 artifacts."""

    content = path.read_bytes()
    document = pymupdf.open(path)  # type: ignore[no-untyped-call]
    page_records: list[dict[str, Any]] = []
    table_records: list[dict[str, Any]] = []
    warnings: list[str] = []
    total_characters = 0

    for page_index in range(document.page_count):
        page = document.load_page(page_index)  # type: ignore[no-untyped-call]
        text = page.get_text("text")
        page_number = page_index + 1
        total_characters += len(text)
        page_records.append(
            {
                "document_id": document_id,
                "page_number": page_number,
                "text": text,
                "character_count": len(text),
            }
        )
        try:
            finder = page.find_tables()
            for table_index, table in enumerate(finder.tables, start=1):
                rows = [
                    [None if cell is None else str(cell) for cell in row] for row in table.extract()
                ]
                table_records.append(
                    {
                        "document_id": document_id,
                        "table_id": f"{document_id}-P{page_number:04d}-T{table_index:02d}",
                        "page_number": page_number,
                        "title": None,
                        "rows": rows,
                        "source_text": text[:4000],
                    }
                )
        except (AttributeError, RuntimeError, ValueError) as exc:
            warnings.append(f"Page {page_number} table parsing failed: {type(exc).__name__}")

    page_count = document.page_count
    pdf_metadata = dict(document.metadata or {})
    document.close()  # type: ignore[no-untyped-call]
    average_characters = total_characters / max(page_count, 1)
    text_native = average_characters >= 30
    needs_ocr = not text_native
    parse_quality_score = min(1.0, average_characters / 1500)
    manifest_record = {
        "document_id": document_id,
        "sha256": hashlib.sha256(content).hexdigest(),
        "filename": path.name,
        "relative_path": str(path.relative_to(literature_dir.parent)),
        "file_size": path.stat().st_size,
        "page_count": page_count,
        "text_native": text_native,
        "needs_ocr": needs_ocr,
        "duplicate_of": None,
        "parse_status": "needs_ocr" if needs_ocr else "parsed",
        "parser_used": f"PyMuPDF {pymupdf.VersionBind}",
        "parse_quality_score": round(parse_quality_score, 4),
        "title": None,
        "authors": None,
        "year": None,
        "document_type": None,
        "journal_or_university": None,
        "doi": None,
        "relevance_status": _relevance_status(source_title, path.name),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    pages_path = output_dir / "pages.jsonl"
    tables_path = output_dir / "tables.jsonl"
    pages_path.unlink(missing_ok=True)
    tables_path.unlink(missing_ok=True)
    pages_path.touch()
    tables_path.touch()
    for record in page_records:
        append_jsonl(pages_path, record)
    for record in table_records:
        append_jsonl(tables_path, record)
    write_json(
        output_dir / "document.json",
        {
            "manifest_record": manifest_record,
            "pdf_metadata": pdf_metadata,
        },
    )
    write_json(
        output_dir / "parse_report.json",
        {
            "document_id": document_id,
            "page_count": page_count,
            "table_count": len(table_records),
            "total_characters": total_characters,
            "parse_quality_score": round(parse_quality_score, 4),
            "warnings": warnings,
        },
    )
    return manifest_record


def _select_pilot(sources: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    relevant = [
        source
        for source in sources
        if _relevance_score(source) > 0 and not source.get("duplicate_of")
    ]
    chinese = [
        source for source in relevant if any(ord(character) > 127 for character in str(source))
    ]
    english = [source for source in relevant if source not in chinese]
    chinese.sort(key=_relevance_score, reverse=True)
    english.sort(key=_relevance_score, reverse=True)
    selected: list[dict[str, Any]] = []
    pools = [chinese, english]
    while len(selected) < limit and any(pools):
        for pool in pools:
            if pool and len(selected) < limit:
                selected.append(pool.pop(0))
    return selected


def _relevance_score(source: dict[str, Any]) -> int:
    text = f"{source.get('title', '')} {source.get('filename', '')}".casefold()
    score = 0
    for keyword in ("waterborne polyurethane", "水性聚氨酯"):
        score += 10 if keyword in text else 0
    for keyword in ("adhesive", "胶黏", "胶粘"):
        score += 8 if keyword in text else 0
    for keyword in ("preparation", "synthesis", "制备", "合成", "配方"):
        score += 4 if keyword in text else 0
    return score


def _relevance_status(title: str, filename: str) -> str:
    score = _relevance_score({"title": title, "filename": filename})
    if score >= 10:
        return "high"
    if score > 0:
        return "medium"
    return "low"


def _write_manifest(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(records)
