"""Build a review-first Excel dataset from a directory of PDF literature."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pymupdf
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

DOI_PATTERN = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", re.IGNORECASE)
YEAR_PATTERN = re.compile(r"\b(19[89]\d|20[0-2]\d)\b")
WHITESPACE_PATTERN = re.compile(r"\s+")
ILLEGAL_EXCEL_CHARACTER_PATTERN = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")

MEASUREMENT_PATTERNS: tuple[tuple[str, str, str, float], ...] = (
    (
        "nco_oh_ratio",
        r"\bNCO\s*/\s*OH(?:\s+(?:molar\s+)?ratio)?\s*(?:was|of|=|:)?\s*(\d+(?:\.\d+)?)",
        "",
        1.0,
    ),
    (
        "solid_content_pct",
        r"\b(?:solid|solids)\s+content\s*(?:was|of|=|:)?\s*(\d+(?:\.\d+)?)\s*%",
        "%",
        1.0,
    ),
    (
        "viscosity_mpas",
        r"\bviscosity\s*(?:was|of|=|:)?\s*(\d+(?:\.\d+)?)\s*(mPa[·.\s]?s|cP|Pa[·.\s]?s)",
        "mPa·s",
        1.0,
    ),
    (
        "dry_peel_n_15mm",
        r"\bdry\s+peel(?:\s+strength)?\s*(?:was|of|=|:)?\s*(\d+(?:\.\d+)?)\s*N\s*/\s*15\s*mm",
        "N/15mm",
        1.0,
    ),
    (
        "wet_peel_n_15mm",
        r"\bwet\s+peel(?:\s+strength)?\s*(?:was|of|=|:)?\s*(\d+(?:\.\d+)?)\s*N\s*/\s*15\s*mm",
        "N/15mm",
        1.0,
    ),
    (
        "peel_strength_n_mm",
        r"\bpeel(?:ing)?\s+strength\s*(?:was|of|=|:)?\s*(\d+(?:\.\d+)?)\s*N\s*/\s*mm",
        "N/mm",
        1.0,
    ),
    (
        "lap_shear_mpa",
        r"\b(?:lap\s+)?shear\s+strength\s*(?:was|of|=|:)?\s*(\d+(?:\.\d+)?)\s*MPa",
        "MPa",
        1.0,
    ),
    (
        "tensile_strength_mpa",
        r"\btensile\s+strength\s*(?:was|of|=|:)?\s*(\d+(?:\.\d+)?)\s*MPa",
        "MPa",
        1.0,
    ),
    (
        "elongation_pct",
        r"\belongation(?:\s+at\s+break)?\s*(?:was|of|=|:)?\s*(\d+(?:\.\d+)?)\s*%",
        "%",
        1.0,
    ),
    (
        "water_absorption_pct",
        r"\bwater\s+absorption\s*(?:was|of|=|:)?\s*(\d+(?:\.\d+)?)\s*%",
        "%",
        1.0,
    ),
    (
        "particle_size_nm",
        r"\b(?:average\s+)?particle\s+size\s*(?:was|of|=|:)?\s*(\d+(?:\.\d+)?)\s*nm",
        "nm",
        1.0,
    ),
    (
        "tg_c",
        r"\bTg\s*(?:was|of|=|:)?\s*(-?\d+(?:\.\d+)?)\s*°?\s*C",
        "°C",
        1.0,
    ),
    (
        "contact_angle_deg",
        r"\bcontact\s+angle\s*(?:was|of|=|:)?\s*(\d+(?:\.\d+)?)\s*°",
        "degree",
        1.0,
    ),
)

PROCESS_PATTERNS: tuple[tuple[str, str, str], ...] = (
    (
        "reaction_temperature_c",
        r"\b(?:reaction|prepolymerization|polymerization)\s+(?:temperature\s+)?"
        r"(?:was|at|of|=|:)?\s*(\d+(?:\.\d+)?)\s*°?\s*C",
        "°C",
    ),
    (
        "drying_temperature_c",
        r"\b(?:dried|drying)\s+(?:temperature\s+)?(?:at|was|of|=|:)?\s*"
        r"(\d+(?:\.\d+)?)\s*°?\s*C",
        "°C",
    ),
    (
        "curing_temperature_c",
        r"\b(?:cured|curing)\s+(?:temperature\s+)?(?:at|was|of|=|:)?\s*"
        r"(\d+(?:\.\d+)?)\s*°?\s*C",
        "°C",
    ),
    (
        "reaction_time_h",
        r"\b(?:reacted|reaction|prepolymerization|polymerization).*?\bfor\s+"
        r"(\d+(?:\.\d+)?)\s*h",
        "h",
    ),
    (
        "drying_time_h",
        r"\b(?:dried|drying).*?\bfor\s+(\d+(?:\.\d+)?)\s*h",
        "h",
    ),
    (
        "curing_time_h",
        r"\b(?:cured|curing).*?\bfor\s+(\d+(?:\.\d+)?)\s*h",
        "h",
    ),
)

COMPONENT_ALIASES: dict[str, tuple[str, ...]] = {
    "PCL": ("polycaprolactone diol", "PCL"),
    "PTMG": ("polytetramethylene ether glycol", "PTMEG", "PTMG"),
    "PPG": ("polypropylene glycol", "PPG"),
    "PEG": ("polyethylene glycol", "PEG"),
    "IPDI": ("isophorone diisocyanate", "IPDI"),
    "HDI": ("hexamethylene diisocyanate", "HDI"),
    "MDI": ("diphenylmethane diisocyanate", "MDI"),
    "H12MDI": ("dicyclohexylmethane diisocyanate", "H12MDI"),
    "DMPA": ("dimethylol propionic acid", "DMPA"),
    "DMBA": ("dimethylol butanoic acid", "DMBA"),
    "BDO": ("1,4-butanediol", "BDO"),
    "EDA": ("ethylenediamine", "EDA"),
    "TEA": ("triethylamine", "TEA"),
    "DBTDL": ("dibutyltin dilaurate", "DBTDL"),
}

TABLE_HEADER_ALIASES: dict[str, tuple[str, ...]] = {
    "solid_content_pct": ("solid content", "solids content", "固含量", "固体含量"),
    "viscosity_mpas": ("viscosity", "黏度", "粘度"),
    "dry_peel_n_15mm": ("dry peel", "干剥离"),
    "wet_peel_n_15mm": ("wet peel", "湿剥离"),
    "peel_strength": ("peel strength", "剥离强度", "剥离力"),
    "lap_shear_mpa": ("lap shear", "shear strength", "剪切强度", "剪切力"),
    "tensile_strength_mpa": ("tensile strength", "拉伸强度"),
    "elongation_pct": ("elongation", "断裂伸长率", "伸长率"),
    "water_absorption_pct": ("water absorption", "吸水率"),
    "particle_size_nm": ("particle size", "粒径"),
    "nco_oh_ratio": ("nco/oh", "nco∶oh", "nco:oh"),
}


@dataclass(frozen=True)
class SourceDocument:
    source_id: str
    filename: str
    sha256: str
    title: str
    doi: str | None
    publication_year: int | None
    page_count: int
    text_page_count: int
    relevance_score: int
    relevance_status: str
    duplicate_of: str | None
    extraction_status: str


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/real_data/literature"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/real_data/literature_extraction_review.xlsx"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/real_data/literature_manifest.json"),
    )
    args = parser.parse_args()
    build_dataset(args.input_dir.resolve(), args.output.resolve(), args.manifest.resolve())


def build_dataset(input_dir: Path, output: Path, manifest_path: Path) -> None:
    pdfs = sorted(input_dir.glob("*.pdf"), key=lambda path: path.name.casefold())
    if not pdfs:
        raise SystemExit(f"No PDF files found under {input_dir}.")

    sources: list[SourceDocument] = []
    measurements: list[dict[str, Any]] = []
    process_conditions: list[dict[str, Any]] = []
    components: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []
    mapped_table_values: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}

    for path in pdfs:
        digest = _sha256(path)
        source_id = f"LIT-{digest[:12].upper()}"
        duplicate_of = seen_hashes.get(digest)
        if duplicate_of:
            sources.append(
                SourceDocument(
                    source_id=source_id,
                    filename=path.name,
                    sha256=digest,
                    title=path.stem,
                    doi=None,
                    publication_year=None,
                    page_count=0,
                    text_page_count=0,
                    relevance_score=0,
                    relevance_status="duplicate",
                    duplicate_of=duplicate_of,
                    extraction_status="duplicate",
                )
            )
            issues.append(_issue(source_id, path.name, None, "duplicate_file", duplicate_of))
            continue
        seen_hashes[digest] = source_id
        try:
            document = pymupdf.open(path)  # type: ignore[no-untyped-call]
        except Exception as exc:
            issues.append(_issue(source_id, path.name, None, "unreadable_pdf", str(exc)))
            continue

        metadata = document.metadata or {}
        page_texts: list[tuple[int, str]] = []
        for page_index in range(document.page_count):
            text = (
                document.load_page(  # type: ignore[no-untyped-call]
                    page_index
                )
                .get_text("text")
                .strip()
            )
            if text:
                page_texts.append((page_index + 1, text))
        joined_text = "\n".join(text for _, text in page_texts)
        title = _document_title(metadata.get("title"), joined_text, path.stem)
        doi_match = DOI_PATTERN.search(joined_text)
        year_match = YEAR_PATTERN.search(
            " ".join(
                [
                    str(metadata.get("creationDate") or ""),
                    title,
                    joined_text[:5000],
                ]
            )
        )
        relevance_score, relevance_status = _relevance(joined_text, title)
        sources.append(
            SourceDocument(
                source_id=source_id,
                filename=path.name,
                sha256=digest,
                title=title,
                doi=_clean_doi(doi_match.group(0)) if doi_match else None,
                publication_year=int(year_match.group(1)) if year_match else None,
                page_count=document.page_count,
                text_page_count=len(page_texts),
                relevance_score=relevance_score,
                relevance_status=relevance_status,
                duplicate_of=None,
                extraction_status="parsed" if page_texts else "no_machine_readable_text",
            )
        )
        if not page_texts:
            issues.append(
                _issue(
                    source_id,
                    path.name,
                    None,
                    "no_machine_readable_text",
                    "OCR is required.",
                )
            )
        if relevance_status == "low":
            issues.append(
                _issue(
                    source_id,
                    path.name,
                    None,
                    "low_scope_relevance",
                    "Few waterborne-polyurethane or adhesive terms were detected.",
                )
            )
        for page_number, text in page_texts:
            measurements.extend(
                _extract_pattern_rows(
                    source_id,
                    path.name,
                    page_number,
                    text,
                    MEASUREMENT_PATTERNS,
                    "measurement",
                )
            )
            process_conditions.extend(
                _extract_pattern_rows(
                    source_id,
                    path.name,
                    page_number,
                    text,
                    PROCESS_PATTERNS,
                    "process",
                )
            )
            components.extend(_extract_component_rows(source_id, path.name, page_number, text))
            page = document.load_page(  # type: ignore[no-untyped-call]
                page_number - 1
            )
            raw_rows, mapped_values = _extract_tables(
                source_id,
                path.name,
                page_number,
                page,
            )
            table_rows.extend(raw_rows)
            mapped_table_values.extend(mapped_values)
        document.close()  # type: ignore[no-untyped-call]

    candidate_experiments = _candidate_experiments(measurements, process_conditions)
    _write_workbook(
        output,
        sources,
        candidate_experiments,
        measurements,
        process_conditions,
        components,
        table_rows,
        mapped_table_values,
        issues,
    )
    _write_manifest(manifest_path, input_dir, sources)
    unique_count = sum(source.duplicate_of is None for source in sources)
    print(
        f"Built {output} from {unique_count} unique PDFs: "
        f"measurements={len(measurements)}, process={len(process_conditions)}, "
        f"components={len(components)}, table_rows={len(table_rows)}, "
        f"mapped_table_values={len(mapped_table_values)}, issues={len(issues)}."
    )


def _extract_pattern_rows(
    source_id: str,
    filename: str,
    page_number: int,
    text: str,
    patterns: tuple[tuple[str, str, str, Any], ...] | tuple[tuple[str, str, str], ...],
    evidence_type: str,
) -> list[dict[str, Any]]:
    normalized_text = WHITESPACE_PATTERN.sub(" ", text)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for item in patterns:
        field, pattern, canonical_unit = item[:3]
        for match in re.finditer(pattern, normalized_text, flags=re.IGNORECASE):
            value = float(match.group(1))
            source_unit = (
                match.group(2) if match.lastindex and match.lastindex >= 2 else canonical_unit
            )
            normalized_value, normalized_unit, conversion_note = _normalize_value(
                field,
                value,
                source_unit,
                canonical_unit,
            )
            context = _context(normalized_text, match.start(), match.end())
            key = (field, str(normalized_value), context)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "evidence_id": (
                        f"{source_id}-P{page_number}-{evidence_type[:1].upper()}-{len(rows) + 1}"
                    ),
                    "source_id": source_id,
                    "filename": filename,
                    "page_number": page_number,
                    "field": field,
                    "source_value": value,
                    "source_unit": source_unit,
                    "normalized_value": normalized_value,
                    "normalized_unit": normalized_unit,
                    "conversion_note": conversion_note,
                    "source_text": context,
                    "review_status": "needs_review",
                    "comparable": False,
                }
            )
    return rows


def _extract_component_rows(
    source_id: str,
    filename: str,
    page_number: int,
    text: str,
) -> list[dict[str, Any]]:
    normalized_text = WHITESPACE_PATTERN.sub(" ", text)
    rows = []
    for canonical_name, aliases in COMPONENT_ALIASES.items():
        match = None
        for alias in aliases:
            match = re.search(rf"\b{re.escape(alias)}\b", normalized_text, flags=re.IGNORECASE)
            if match:
                break
        if match:
            rows.append(
                {
                    "source_id": source_id,
                    "filename": filename,
                    "page_number": page_number,
                    "component_name": canonical_name,
                    "matched_alias": match.group(0),
                    "role": _component_role(canonical_name),
                    "source_text": _context(normalized_text, match.start(), match.end()),
                    "review_status": "needs_review",
                }
            )
    return rows


def _extract_tables(
    source_id: str,
    filename: str,
    page_number: int,
    page: pymupdf.Page,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw_rows: list[dict[str, Any]] = []
    mapped_values: list[dict[str, Any]] = []
    try:
        tables = page.find_tables().tables  # type: ignore[no-untyped-call]
    except Exception:
        return raw_rows, mapped_values
    for table_index, table in enumerate(tables, start=1):
        extracted = table.extract()
        if not extracted:
            continue
        headers = [_clean_table_cell(value) for value in extracted[0]]
        field_mapping = {
            column_index: field
            for column_index, header in enumerate(headers)
            if (field := _canonical_table_header(header)) is not None
        }
        for row_index, row in enumerate(extracted[1:], start=2):
            cleaned_row = [_clean_table_cell(value) for value in row]
            raw_rows.append(
                {
                    "source_id": source_id,
                    "filename": filename,
                    "page_number": page_number,
                    "table_index": table_index,
                    "row_index": row_index,
                    "headers_json": json.dumps(headers, ensure_ascii=False),
                    "row_json": json.dumps(cleaned_row, ensure_ascii=False),
                    "review_status": "needs_review",
                }
            )
            for column_index, field in field_mapping.items():
                if column_index >= len(cleaned_row):
                    continue
                raw_value = cleaned_row[column_index]
                numeric = _first_number(raw_value)
                if numeric is None:
                    continue
                mapped_values.append(
                    {
                        "source_id": source_id,
                        "filename": filename,
                        "page_number": page_number,
                        "table_index": table_index,
                        "row_index": row_index,
                        "field": field,
                        "source_header": headers[column_index],
                        "source_value": raw_value,
                        "numeric_value": numeric,
                        "row_context_json": json.dumps(cleaned_row, ensure_ascii=False),
                        "review_status": "needs_unit_and_experiment_review",
                        "importable": False,
                    }
                )
    return raw_rows, mapped_values


def _candidate_experiments(
    measurements: list[dict[str, Any]],
    process_conditions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], dict[str, Any]] = defaultdict(dict)
    for row in [*measurements, *process_conditions]:
        key = (str(row["source_id"]), int(row["page_number"]))
        grouped[key][str(row["field"])] = row["normalized_value"]
        grouped[key]["filename"] = row["filename"]
    rows = []
    for index, ((source_id, page_number), values) in enumerate(sorted(grouped.items()), start=1):
        rows.append(
            {
                "candidate_id": f"CAND-{index:04d}",
                "source_id": source_id,
                "filename": values.pop("filename"),
                "page_number": page_number,
                "extracted_field_count": len(values),
                "candidate_values_json": json.dumps(values, ensure_ascii=False, sort_keys=True),
                "review_status": "needs_manual_experiment_boundary_review",
                "importable": False,
                "reason": (
                    "Values grouped by source page are evidence candidates, not confirmed "
                    "single experiments."
                ),
            }
        )
    return rows


def _write_workbook(
    output: Path,
    sources: list[SourceDocument],
    candidates: list[dict[str, Any]],
    measurements: list[dict[str, Any]],
    process_conditions: list[dict[str, Any]],
    components: list[dict[str, Any]],
    table_rows: list[dict[str, Any]],
    mapped_table_values: list[dict[str, Any]],
    issues: list[dict[str, Any]],
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    active_sheet = workbook.active
    if active_sheet is not None:
        workbook.remove(active_sheet)
    _add_sheet(
        workbook,
        "README",
        [
            {
                "item": "Purpose",
                "value": (
                    "Review-first extraction from literature; not validated experimental data."
                ),
            },
            {
                "item": "Critical rule",
                "value": (
                    "Do not train models from Candidate_Experiments until a reviewer confirms "
                    "experiment boundaries, test methods, units, and comparable conditions."
                ),
            },
            {
                "item": "License",
                "value": (
                    "All PDFs are marked needs_license_review and non-redistributable by default."
                ),
            },
            {
                "item": "Generated",
                "value": datetime.now(UTC).isoformat(),
            },
        ],
    )
    _add_sheet(workbook, "Sources", [source.__dict__ for source in sources])
    _add_sheet(workbook, "Candidate_Experiments", candidates)
    _add_sheet(workbook, "Measurements", measurements)
    _add_sheet(workbook, "Process_Conditions", process_conditions)
    _add_sheet(workbook, "Components", components)
    _add_sheet(workbook, "Raw_Table_Rows", table_rows)
    _add_sheet(workbook, "Mapped_Table_Values", mapped_table_values)
    _add_sheet(workbook, "Validation_Issues", issues)
    workbook.save(output)


def _add_sheet(
    workbook: Workbook,
    title: str,
    records: list[dict[str, Any]],
) -> None:
    sheet = workbook.create_sheet(title)
    if not records:
        sheet.append(["status"])
        sheet.append(["No records extracted"])
        return
    headers = list(records[0])
    sheet.append(headers)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    for cell in sheet[1]:
        cell.font = Font(color="FFFFFF", bold=True)
        cell.fill = header_fill
        cell.alignment = Alignment(wrap_text=True)
    for record in records:
        sheet.append([_excel_value(record.get(header)) for header in headers])
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for index, header in enumerate(headers, start=1):
        width = 18
        if header in {"filename", "title", "source_text", "reason", "value"}:
            width = 55
        sheet.column_dimensions[get_column_letter(index)].width = width
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)


def _write_manifest(
    output: Path,
    input_dir: Path,
    sources: list[SourceDocument],
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "manifest_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "license_review_required": True,
        "sources": [
            {
                "source_id": source.source_id,
                "kind": "literature",
                "title": source.title,
                "doi": source.doi,
                "license_name": "Needs review",
                "redistributable": False,
                "sha256": source.sha256,
                "local_path": str((input_dir / source.filename).relative_to(output.parent)),
                "filename": source.filename,
                "publication_year": source.publication_year,
                "duplicate_of": source.duplicate_of,
            }
            for source in sources
        ],
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _normalize_value(
    field: str,
    value: float,
    source_unit: str,
    canonical_unit: str,
) -> tuple[float, str, str]:
    compact_unit = source_unit.lower().replace(" ", "").replace(".", "·")
    if field == "viscosity_mpas" and compact_unit in {"pa·s", "pas"}:
        return value * 1000, "mPa·s", "Pa·s converted to mPa·s"
    return value, canonical_unit or source_unit, "No conversion"


def _relevance(text: str, title: str) -> tuple[int, str]:
    normalized = f"{title}\n{text}".lower()
    weighted_terms = {
        "waterborne polyurethane": 3,
        "water-based polyurethane": 3,
        "polyurethane adhesive": 2,
        "waterborne adhesive": 2,
        "水性聚氨酯": 3,
        "聚氨酯胶黏剂": 2,
        "聚氨酯胶粘剂": 2,
        "胶黏剂": 1,
        "胶粘剂": 1,
    }
    score = sum(min(normalized.count(term), 5) * weight for term, weight in weighted_terms.items())
    if score >= 10:
        return score, "high"
    if score >= 3:
        return score, "medium"
    return score, "low"


def _canonical_table_header(header: str) -> str | None:
    normalized = WHITESPACE_PATTERN.sub(" ", header).strip().lower()
    if not normalized:
        return None
    for field, aliases in TABLE_HEADER_ALIASES.items():
        if any(alias.lower() in normalized for alias in aliases):
            return field
    return None


def _clean_table_cell(value: object) -> str:
    if value is None:
        return ""
    return WHITESPACE_PATTERN.sub(" ", str(value)).strip()


def _first_number(value: str) -> float | None:
    match = re.search(r"[-+]?\d+(?:\.\d+)?", value)
    return float(match.group(0)) if match else None


def _context(text: str, start: int, end: int, radius: int = 180) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    return text[left:right].strip()[:1000]


def _document_title(metadata_title: str | None, text: str, fallback: str) -> str:
    if metadata_title and len(metadata_title.strip()) > 8:
        return WHITESPACE_PATTERN.sub(" ", metadata_title).strip()[:500]
    lines = [WHITESPACE_PATTERN.sub(" ", line).strip() for line in text.splitlines()]
    candidates = [line for line in lines[:30] if 20 <= len(line) <= 300]
    return (candidates[0] if candidates else fallback)[:500]


def _clean_doi(value: str) -> str:
    return value.rstrip(".,;)]}")


def _component_role(name: str) -> str:
    if name in {"PCL", "PTMG", "PPG", "PEG"}:
        return "polyol"
    if name in {"IPDI", "HDI", "MDI", "H12MDI"}:
        return "diisocyanate"
    if name in {"DMPA", "DMBA"}:
        return "internal_emulsifier"
    if name in {"BDO", "EDA"}:
        return "chain_extender"
    if name == "TEA":
        return "neutralizer"
    if name == "DBTDL":
        return "catalyst"
    return "unknown"


def _issue(
    source_id: str,
    filename: str,
    page_number: int | None,
    code: str,
    message: str,
) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "filename": filename,
        "page_number": page_number,
        "severity": "warning",
        "code": code,
        "message": message,
        "review_status": "open",
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _excel_value(value: Any) -> Any:
    if isinstance(value, str):
        return ILLEGAL_EXCEL_CHARACTER_PATTERN.sub("", value)
    return value


if __name__ == "__main__":
    main()
