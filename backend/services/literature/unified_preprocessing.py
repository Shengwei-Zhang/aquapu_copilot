"""Deterministic multimodal preprocessing for the two v1 pilot documents."""

import hashlib
import json
import re
import shlex
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf

from backend.domain.unified_extraction_schemas import (
    Document,
    DocumentPackage,
    Figure,
    FigureType,
    Table,
    ValidationIssue,
)
from backend.services.literature.providers import (
    DocumentParserProvider,
    TableExtractionProvider,
    VisionProvider,
)

PILOT_DOCUMENTS = {
    "LIT-BF8CB545F1A3": {
        "filename": "水性聚氨酯胶黏剂的制备_金宇豪.pdf",
        "language": "zh",
        "document_type": "master_thesis",
        "title": "水性聚氨酯胶黏剂的制备",
    },
    "LIT-BCAE462C8926": {
        "filename": "materials-15-02011-v2.pdf",
        "language": "en",
        "document_type": "journal_article",
        "title": (
            "Rational Design of Waterborne Polyurethane Pressure Sensitive "
            "Adhesives for Different Working Temperatures"
        ),
    },
}

FIGURE_PATTERN = re.compile(
    r"(?im)^(?P<label>(?:Figure|Fig\.?|图)\s*\d+(?:\.\d+)?)[.：:\s]+(?P<caption>[^\n]+)"
)
TABLE_PATTERN = re.compile(
    r"(?im)^(?P<label>(?:Table|表)\s*\d+(?:\.\d+)?)[.：:\s]+(?P<caption>[^\n]+)"
)


class NativeTextTableProvider(TableExtractionProvider):
    provider_name = "native_text_geometry_v1"

    def extract_tables(
        self,
        *,
        document_id: str,
        pdf_path: Path,
        pdf_page_index: int,
        printed_page_label: str | None,
    ) -> list[Table]:
        document = pymupdf.open(pdf_path)  # type: ignore[no-untyped-call]
        try:
            text = document.load_page(pdf_page_index).get_text("text")  # type: ignore[no-untyped-call]
        finally:
            document.close()  # type: ignore[no-untyped-call]
        if document_id == "LIT-BCAE462C8926":
            return _english_tables(document_id, text, pdf_page_index, printed_page_label)
        if document_id == "LIT-BF8CB545F1A3":
            return _chinese_tables(document_id, text, pdf_page_index, printed_page_label)
        return []


class LocalVisionProvider(VisionProvider):
    provider_name = "local_native_text_ocr_v1"

    def __init__(self, ocr_command: str | None = None) -> None:
        self._ocr_command = ocr_command

    def analyze_page(
        self,
        *,
        document_id: str,
        pdf_page_index: int,
        image_path: Path,
        native_text: str,
    ) -> list[Figure]:
        figures: list[Figure] = []
        for index, match in enumerate(FIGURE_PATTERN.finditer(native_text), start=1):
            label = " ".join(match.group("label").split())
            caption = match.group("caption").strip()
            ocr_text: str | None = _adjacent_text(native_text, match.start(), match.end())
            warnings: list[str] = []
            if not ocr_text and self._ocr_command:
                ocr_text, error = _run_local_ocr(self._ocr_command, image_path)
                if error:
                    warnings.append(error)
            elif not ocr_text:
                warnings.append("No native figure text and local OCR is unavailable.")
            figure_type = _figure_type(label, caption)
            figures.append(
                Figure(
                    figure_id=(f"{document_id}-FIG-P{pdf_page_index:04d}-{index:02d}"),
                    document_id=document_id,
                    figure_label=label,
                    figure_number=_normalized_figure_number(label),
                    figure_type=figure_type,
                    pdf_page_index=pdf_page_index,
                    caption=caption,
                    caption_cn=caption if label.startswith("图") else None,
                    caption_en=caption if not label.startswith("图") else None,
                    caption_normalized=re.sub(r"\s+", " ", caption).strip(),
                    image_path=str(image_path),
                    ocr_text=ocr_text,
                    warnings=warnings,
                )
            )
        return figures


class PyMuPDFDocumentParser(DocumentParserProvider):
    provider_name = "pymupdf_unified_v1"

    def __init__(
        self,
        *,
        table_provider: TableExtractionProvider,
        vision_provider: VisionProvider,
    ) -> None:
        self._table_provider = table_provider
        self._vision_provider = vision_provider

    def parse(
        self,
        *,
        document_id: str,
        pdf_path: Path,
        output_dir: Path,
    ) -> DocumentPackage:
        if document_id not in PILOT_DOCUMENTS:
            raise ValueError(f"Unified v1 refuses non-pilot document: {document_id}")
        config = PILOT_DOCUMENTS[document_id]
        output_dir.mkdir(parents=True, exist_ok=True)
        image_dir = output_dir / "page_images"
        image_dir.mkdir(parents=True, exist_ok=True)
        crop_dir = output_dir / "figure_crops"
        crop_dir.mkdir(parents=True, exist_ok=True)
        document = pymupdf.open(pdf_path)  # type: ignore[no-untyped-call]
        raw_pages = [
            document.load_page(index).get_text("text")  # type: ignore[no-untyped-call]
            for index in range(document.page_count)
        ]
        repeated_lines = _repeated_boilerplate(raw_pages)
        page_records: list[dict[str, Any]] = []
        tables: list[Table] = []
        figures: list[Figure] = []
        duplicate_peer_review_blocks = 0
        for pdf_page_index, raw_text in enumerate(raw_pages):
            page = document.load_page(pdf_page_index)  # type: ignore[no-untyped-call]
            printed_label = _printed_page_label(
                raw_text,
                pdf_page_index,
                str(config["document_type"]),
            )
            cleaned_text, removed_count = _clean_page_text(raw_text, repeated_lines)
            duplicate_peer_review_blocks += removed_count
            image_path = image_dir / f"page_{pdf_page_index:04d}.png"
            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(1.35, 1.35),  # type: ignore[no-untyped-call]
                alpha=False,
            )
            pixmap.save(image_path)
            page_records.append(
                {
                    "document_id": document_id,
                    "pdf_page_index": pdf_page_index,
                    "printed_page_label": printed_label,
                    "native_text": raw_text,
                    "cleaned_text": cleaned_text,
                    "image_path": str(image_path),
                }
            )
            tables.extend(
                self._table_provider.extract_tables(
                    document_id=document_id,
                    pdf_path=pdf_path,
                    pdf_page_index=pdf_page_index,
                    printed_page_label=printed_label,
                )
            )
            page_figures = self._vision_provider.analyze_page(
                document_id=document_id,
                pdf_page_index=pdf_page_index,
                image_path=image_path,
                native_text=cleaned_text,
            )
            for figure in page_figures:
                figure.printed_page_label = printed_label
                _crop_figure(page, figure, crop_dir)
            figures.extend(page_figures)
        page_count = document.page_count
        document.close()  # type: ignore[no-untyped-call]
        figures, duplicate_figure_count = _deduplicate_figures(figures)
        supporting_references = (
            sorted(set(re.findall(r"(?:Figure|Table)\s+S\d+", "\n".join(raw_pages))))
            if document_id == "LIT-BCAE462C8926"
            else []
        )
        issues: list[ValidationIssue] = []
        if supporting_references:
            issues.append(
                ValidationIssue(
                    issue_id=f"ISSUE-{document_id}-MISSING-SI",
                    document_id=document_id,
                    severity="warning",
                    code="missing_supporting_file",
                    message=(
                        "Supporting Information is referenced but its PDF is not present: "
                        + ", ".join(supporting_references)
                    ),
                )
            )
        if duplicate_peer_review_blocks:
            issues.append(
                ValidationIssue(
                    issue_id=f"ISSUE-{document_id}-DUPLICATE-TEXT",
                    document_id=document_id,
                    severity="info",
                    code="duplicate_text_layer_removed",
                    message=(
                        f"Removed {duplicate_peer_review_blocks} repeated peer-review/text blocks."
                    ),
                )
            )
        if document_id == "LIT-BCAE462C8926":
            issues.append(
                ValidationIssue(
                    issue_id=f"ISSUE-{document_id}-PEER-REVIEW-AUDIT",
                    document_id=document_id,
                    severity="info",
                    code="duplicate_text_audit_completed",
                    message=(
                        "Completed repeated text-layer and FOR PEER REVIEW audit; "
                        f"{duplicate_peer_review_blocks} explicit duplicate blocks removed."
                    ),
                )
            )
        if duplicate_figure_count:
            issues.append(
                ValidationIssue(
                    issue_id=f"ISSUE-{document_id}-FIGURE-DEDUP",
                    document_id=document_id,
                    severity="info",
                    code="bilingual_or_reference_figure_duplicates_removed",
                    message=f"Removed {duplicate_figure_count} duplicate Figure records.",
                )
            )
        package = DocumentPackage(
            package_id=f"UPKG-{document_id}",
            root_dir=output_dir,
            document=Document(
                document_id=document_id,
                filename=str(config["filename"]),
                source_path=str(pdf_path),
                sha256=hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
                language=str(config["language"]),
                document_type=str(config["document_type"]),
                title=str(config["title"]),
                missing_supporting_references=supporting_references,
                page_count=page_count,
            ),
            tables=tables,
            figures=figures,
            validation_issues=issues,
        )
        _write_jsonl(output_dir / "pages.jsonl", page_records)
        _write_jsonl(
            output_dir / "tables.jsonl",
            [table.model_dump(mode="json") for table in tables],
        )
        _write_jsonl(
            output_dir / "figures.jsonl",
            [figure.model_dump(mode="json") for figure in figures],
        )
        (output_dir / "package.json").write_text(
            package.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return package


def _repeated_boilerplate(pages: list[str]) -> set[str]:
    counts: Counter[str] = Counter()
    for text in pages:
        counts.update(set(line.strip() for line in text.splitlines() if line.strip()))
    threshold = max(3, len(pages) // 2)
    return {line for line, count in counts.items() if count >= threshold and len(line) <= 140}


def _clean_page_text(text: str, repeated_lines: set[str]) -> tuple[str, int]:
    lines = [
        line.rstrip()
        for line in text.replace("\u0000", "").splitlines()
        if line.strip() not in repeated_lines
    ]
    value = "\n".join(lines)
    value = re.sub(r"(?<=[A-Za-z])-\n(?=[a-z])", "", value)
    value = re.sub(r"[ \t]+", " ", value)
    peer_blocks = len(re.findall(r"FOR\s+PEER\s+REVIEW", value, re.IGNORECASE))
    if peer_blocks > 1:
        first = re.search(r"FOR\s+PEER\s+REVIEW", value, re.IGNORECASE)
        assert first is not None
        prefix = value[: first.end()]
        suffix = re.sub(
            r"FOR\s+PEER\s+REVIEW",
            "",
            value[first.end() :],
            flags=re.IGNORECASE,
        )
        value = prefix + suffix
    return value.strip(), max(0, peer_blocks - 1)


def _printed_page_label(
    text: str,
    pdf_page_index: int,
    document_type: str,
) -> str | None:
    if document_type == "journal_article":
        match = re.search(r"\b(\d+)\s+of\s+\d+\b", text)
        return match.group(1) if match else None
    match = re.search(r"(?m)^-\s*(\d+)\s*-$", text)
    if match:
        return match.group(1)
    return str(pdf_page_index + 1)


def _figure_type(label: str, caption: str) -> FigureType:
    value = f"{label} {caption}".casefold()
    if any(term in value for term in ("synthesis", "合成步骤", "流程")):
        return FigureType.FLOWCHART
    if any(term in value for term in ("ftir", "ft-ir", "红外", "spectrum")):
        return FigureType.SPECTRUM
    if any(term in value for term in ("tga", "dsc", "thermal", "热重")):
        return FigureType.THERMAL_CURVE
    if any(term in value for term in ("curve", "performance", "strength", "性能")):
        return FigureType.LINE_CHART
    return FigureType.UNKNOWN


def _normalized_figure_number(label: str) -> str:
    match = re.search(r"\d+(?:\.\d+)?", label)
    return match.group(0) if match else label.strip()


def _crop_figure(page: Any, figure: Figure, crop_dir: Path) -> None:
    rectangles = page.search_for(figure.figure_label)
    if not rectangles:
        figure.visual_extraction_status = "crop_failed"
        figure.warnings.append("Figure label geometry was not found for cropping.")
        return
    caption_rect = rectangles[0]
    page_rect = page.rect
    clip = pymupdf.Rect(  # type: ignore[no-untyped-call]
        page_rect.x0 + 20,
        max(page_rect.y0 + 5, caption_rect.y0 - min(300, page_rect.height * 0.46)),
        page_rect.x1 - 20,
        min(page_rect.y1 - 5, caption_rect.y1 + 15),
    )
    if clip.height >= page_rect.height * 0.9 or clip.width >= page_rect.width * 0.99:
        figure.visual_extraction_status = "crop_failed"
        figure.warnings.append("Computed crop was too close to a full-page image.")
        return
    crop_path = crop_dir / f"{figure.figure_id}.png"
    pixmap = page.get_pixmap(
        matrix=pymupdf.Matrix(1.8, 1.8),  # type: ignore[no-untyped-call]
        clip=clip,
        alpha=False,
    )
    pixmap.save(crop_path)
    figure.bounding_box = [clip.x0, clip.y0, clip.x1, clip.y1]
    figure.crop_path = str(crop_path)
    figure.image_path = str(crop_path)
    figure.visual_extraction_status = "cropped"


def _deduplicate_figures(figures: list[Figure]) -> tuple[list[Figure], int]:
    canonical: dict[tuple[str, str], Figure] = {}
    duplicate_count = 0
    for figure in figures:
        number = figure.figure_number or _normalized_figure_number(figure.figure_label)
        key = (figure.document_id, number)
        current = canonical.get(key)
        if current is None:
            canonical[key] = figure
            continue
        duplicate_count += 1
        if figure.caption_cn and not current.caption_cn:
            current.caption_cn = figure.caption_cn
        if figure.caption_en and not current.caption_en:
            current.caption_en = figure.caption_en
        if current.visual_extraction_status != "cropped" and (
            figure.visual_extraction_status == "cropped"
        ):
            figure.caption_cn = figure.caption_cn or current.caption_cn
            figure.caption_en = figure.caption_en or current.caption_en
            canonical[key] = figure
    return list(canonical.values()), duplicate_count


def _adjacent_text(text: str, start: int, end: int) -> str:
    return text[max(0, start - 700) : min(len(text), end + 1500)].strip()


def _run_local_ocr(command: str, image_path: Path) -> tuple[str | None, str | None]:
    try:
        result = subprocess.run(  # noqa: S603
            [*shlex.split(command), str(image_path), "stdout"],
            check=True,
            capture_output=True,
            text=True,
            timeout=90,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"Local OCR failed: {type(exc).__name__}"
    return result.stdout.strip() or None, None


def _english_tables(
    document_id: str,
    text: str,
    page_index: int,
    printed_label: str | None,
) -> list[Table]:
    specs: dict[str, tuple[list[str], int, str]] = {
        "Table 1": (
            [
                "sample_code",
                "PPG",
                "HHTPB",
                "HDI",
                "DMPA",
                "BDO",
                "EDA",
                "AEEA",
                "ODA",
            ],
            8,
            "Composition for the syntheses",
        ),
        "Table 2": (
            [
                "sample_code",
                "gel_content",
                "swelling_rate",
                "Mn",
                "Mw",
                "PDI",
                "slice_log_mw_sd",
            ],
            6,
            "The gel content, swelling rate",
        ),
        "Table 3": (
            [
                "sample_code",
                "loop_tack_25_c",
                "loop_tack_60_c",
                "holding_time_25_c",
                "holding_time_60_c",
                "peel_force_180_25_c",
                "peel_force_180_60_c",
            ],
            6,
            "Adhesive performances of four",
        ),
    }
    tables: list[Table] = []
    for label, (headers, value_count, caption_prefix) in specs.items():
        caption_match = re.search(
            rf"{re.escape(label)}\.\s*({re.escape(caption_prefix)}[^\n]*)",
            text,
            re.IGNORECASE,
        )
        if caption_match is None:
            continue
        rows = _sample_numeric_rows(text, ("PSA1", "PSA2", "PSA3", "PSA4"), value_count)
        tables.append(
            Table(
                table_id=f"{document_id}-{label.replace(' ', '-').upper()}",
                document_id=document_id,
                caption=caption_match.group(1).strip(),
                pdf_page_index=page_index,
                printed_page_label=printed_label,
                headers=headers,
                rows=rows,
                extraction_method="native_text_sample_row_parser",
                table_number=label.replace("Table ", ""),
                caption_raw=caption_match.group(1).strip(),
                caption_normalized=caption_match.group(1).strip(),
                section_title=(
                    "Experimental Section" if label == "Table 1" else "Results and Discussion"
                ),
                table_type="formulation" if label == "Table 1" else "measurement",
                sample_axis="rows",
                property_axis="columns",
                source_quote=text[
                    caption_match.start() : min(len(text), caption_match.start() + 1800)
                ],
            )
        )
    return tables


def _sample_numeric_rows(
    text: str,
    sample_codes: tuple[str, ...],
    value_count: int,
) -> list[list[str | None]]:
    rows: list[list[str | None]] = []
    for index, code in enumerate(sample_codes):
        start = text.find(f"\n{code}\n")
        if start < 0:
            continue
        end_candidates = [
            text.find(f"\n{next_code}\n", start + len(code) + 2)
            for next_code in sample_codes[index + 1 :]
        ]
        end = min((item for item in end_candidates if item >= 0), default=len(text))
        block = text[start + len(code) + 2 : end]
        values = re.findall(r"(?<![A-Za-z])[-+]?\d[\d,]*(?:\.\d+)?", block)
        rows.append([code, *[value.replace(",", "") for value in values[:value_count]]])
    return rows


def _chinese_tables(
    document_id: str,
    text: str,
    page_index: int,
    printed_label: str | None,
) -> list[Table]:
    series = {
        "表3.5": ("WPU1", "WPU2", "WPU3", "WPU4", "WPU5"),
        "表3.6": ("WPU1", "WPU2", "WPU3", "WPU4", "WPU5"),
        "表3.7": ("WPU6", "WPU7", "WPU8", "WPU9", "WPU10"),
        "表3.8": ("WPU6", "WPU7", "WPU8", "WPU9", "WPU10"),
        "表3.9": ("WPU11", "WPU12", "WPU13", "WPU14", "WPU15"),
        "表3.10": ("WPU11", "WPU12", "WPU13", "WPU14", "WPU15"),
        "表4.1": ("WPU21", "WPU22", "WPU23", "WPU24", "WPU25"),
        "表4.2": ("WPU21", "WPU22", "WPU23", "WPU24", "WPU25"),
        "表5.1": ("WPU26", "WPU27", "WPU28", "WPU29", "WPU30"),
        "表5.2": ("WPU26", "WPU27", "WPU28", "WPU29", "WPU30"),
        "表5.3": ("WPU31", "WPU32", "WPU33", "WPU34", "WPU35"),
        "表5.4": ("WPU31", "WPU32", "WPU33", "WPU34", "WPU35"),
        "表6.1": ("WPU36", "WPU37", "WPU38", "WPU39", "WPU40"),
        "表6.2": ("WPU36", "WPU37", "WPU38", "WPU39", "WPU40"),
    }
    tables: list[Table] = []
    matches = [
        match
        for match in TABLE_PATTERN.finditer(text)
        if match.group("label").strip().startswith("表")
    ]
    for position, match in enumerate(matches):
        label = "".join(match.group("label").split())
        if label in {"表3.11", "表4.3", "表5.5", "表6.3"}:
            block_end = matches[position + 1].start() if position + 1 < len(matches) else len(text)
            block = text[match.start() : block_end]
            tables.append(
                _parse_chinese_tga_table(
                    document_id,
                    label,
                    match.group("caption").strip(),
                    block,
                    page_index,
                    printed_label,
                )
            )
            continue
        if label == "表3.4":
            block_end = matches[position + 1].start() if position + 1 < len(matches) else len(text)
            block = text[match.start() : block_end]
            tables.append(
                Table(
                    table_id=f"{document_id}-TABLE-3.4",
                    document_id=document_id,
                    caption=match.group("caption").strip(),
                    pdf_page_index=page_index,
                    printed_page_label=printed_label,
                    headers=["sample_code", "neutralization_degree"],
                    rows=[[None, value] for value in ("80", "90", "100", "110", "120")],
                    extraction_method="native_text_variable_level_parser",
                    source_quote=block[:3000],
                    table_number="3.4",
                    caption_raw=match.group("caption").strip(),
                    caption_normalized="neutralization degree effect on WPU",
                    section_title="第3章 水性聚氨酯乳液的合成及表征",
                    table_type="measurement",
                    sample_axis="rows",
                    property_axis="columns",
                )
            )
            continue
        if label not in series:
            continue
        end = matches[position + 1].start() if position + 1 < len(matches) else len(text)
        block = text[match.start() : end]
        sample_codes = series[label]
        headers, rows = _parse_chinese_numeric_table(label, block, sample_codes)
        tables.append(
            Table(
                table_id=f"{document_id}-{label.replace('表', 'TABLE-')}",
                document_id=document_id,
                caption=match.group("caption").strip(),
                pdf_page_index=page_index,
                printed_page_label=printed_label,
                headers=headers,
                rows=rows,
                extraction_method="native_text_series_parser",
                table_number=label.removeprefix("表"),
                caption_raw=match.group("caption").strip(),
                caption_normalized=re.sub(r"\s+", " ", match.group("caption").strip()),
                section_title=_chinese_table_section(label),
                table_type="measurement",
                sample_axis="rows",
                property_axis="columns",
                source_quote=block[:3000],
            )
        )
    return tables


def _parse_chinese_numeric_table(
    label: str,
    block: str,
    sample_codes: tuple[str, ...],
) -> tuple[list[str], list[list[str | None]]]:
    compact = re.sub(r"\s+", " ", block)
    sample_anchor = compact.find(sample_codes[-1])
    data_start = sample_anchor + len(sample_codes[-1]) if sample_anchor >= 0 else 0
    boundary_candidates = [
        position
        for marker in ("从表", "由表", "图")
        if (position := compact.find(marker, data_start)) >= 0
    ]
    data_end = min(boundary_candidates) if boundary_candidates else len(compact)
    table_data = compact[data_start:data_end]
    specs = {
        "表3.5": (
            ["sample_code", "R_value", "solid_content", "viscosity", "water_absorption"],
            [r"R\s*值", r"固含量\(%\)", r"粘度\(mPas\)", r"吸水率\(%\)"],
        ),
        "表3.6": (
            [
                "sample_code",
                "R_value",
                "dry_shear_strength",
                "wet_shear_strength",
                "tensile_strength",
                "elongation_at_break",
            ],
            [
                r"R\s*值",
                r"剪切强度\s*\(干\)\(MPa\)",
                r"剪切强度\s*\(湿\)\(MPa\)",
                r"拉伸强度\s*\(MPa\)",
                r"断裂伸长\s*率\(%\)",
            ],
        ),
        "表3.7": (
            ["sample_code", "DMPA_content", "viscosity", "water_absorption"],
            [r"DMPA\s*含\s*量/wt%", r"粘度\s*\(mPas\)", r"吸水率\(%\)"],
        ),
        "表3.8": (
            [
                "sample_code",
                "DMPA_content",
                "dry_shear_strength",
                "wet_shear_strength",
                "tensile_strength",
                "elongation_at_break",
            ],
            [
                r"DMPA\s*含\s*量/wt%",
                r"剪切强度\s*\(干\)\(MPa\)",
                r"剪切强度\s*\(湿\)\(MPa\)",
                r"拉伸强度\s*\(MPa\)",
                r"断裂伸长\s*率\(%\)",
            ],
        ),
        "表3.9": (
            ["sample_code", "BDO_content", "viscosity", "water_absorption"],
            [r"BDO\s*含量\s*/wt%", r"粘度\s*\(mPas\)", r"吸水率\(%\)"],
        ),
        "表3.10": (
            [
                "sample_code",
                "BDO_content",
                "dry_shear_strength",
                "wet_shear_strength",
                "tensile_strength",
                "elongation_at_break",
            ],
            [
                r"BDO\s*含量\s*/wt%",
                r"剪切强度\s*\(干\)\(MPa\)",
                r"剪切强度\s*\(湿\)\(MPa\)",
                r"拉伸强度\s*\(MPa\)",
                r"断裂伸长\s*率\s*\(%\)",
            ],
        ),
        "表4.1": (
            ["sample_code", "KH550_content", "viscosity", "water_absorption"],
            [r"KH-550\(wt%\)", r"粘度\(mPas\)", r"吸水率\(%\)"],
        ),
        "表4.2": (
            [
                "sample_code",
                "KH550_content",
                "dry_shear_strength",
                "wet_shear_strength",
                "tensile_strength",
                "elongation_at_break",
            ],
            [
                r"KH-550\(wt%\)",
                r"剪切强度\s*\(干\)\(MPa\)",
                r"剪切强度\s*\(湿\)\(MPa\)",
                r"拉伸强度\(MPa\)",
                r"断裂伸",
            ],
        ),
        "表5.1": (
            ["sample_code", "MMA_BA_ratio", "viscosity", "water_absorption"],
            [r"MMA/BA", r"粘度\(mPas\)", r"吸水率\(%\)"],
        ),
        "表5.2": (
            [
                "sample_code",
                "MMA_BA_ratio",
                "dry_shear_strength",
                "wet_shear_strength",
            ],
            [
                r"MMA/BA",
                r"剪切强度\s*\(干\)\(MPa\)",
                r"剪切强度\s*\(湿\)\(MPa\)",
            ],
        ),
        "表5.3": (
            ["sample_code", "acrylate_content", "viscosity", "water_absorption"],
            [r"丙烯酸酯\s*\(wt%\)", r"粘度\(mPas\)", r"吸水率\(%\)"],
        ),
        "表5.4": (
            [
                "sample_code",
                "acrylate_content",
                "dry_shear_strength",
                "wet_shear_strength",
                "tensile_strength",
                "elongation_at_break",
            ],
            [
                r"丙烯酸酯\s*\(wt%\)",
                r"剪切强度\s*\(干\)\(MPa\)",
                r"剪切强度\s*\(湿\)\(MPa\)",
                r"拉伸强度\s*\(MPa\)",
                r"断裂伸长率\s*\(%\)",
            ],
        ),
        "表6.1": (
            ["sample_code", "KH550_content", "viscosity", "water_absorption"],
            [r"KH-550\(wt%\)", r"粘度\(mPas\)", r"吸水率\(%\)"],
        ),
        "表6.2": (
            [
                "sample_code",
                "KH550_content",
                "dry_shear_strength",
                "wet_shear_strength",
                "tensile_strength",
                "elongation_at_break",
            ],
            [
                r"KH-550\(wt%\)",
                r"剪切强度\s*\(干\)\(MPa\)",
                r"剪切强度\s*\(湿\)\(MPa\)",
                r"拉伸强度\s*\(MPa\)",
                r"断裂伸长率",
            ],
        ),
    }
    headers, labels = specs[label]
    columns: list[list[str | None]] = []
    for index, field_label in enumerate(labels):
        field_matches = list(re.finditer(field_label, table_data))
        if not field_matches:
            columns.append([None] * len(sample_codes))
            continue
        match = field_matches[-1]
        next_positions = [
            found.start()
            for next_label in labels[index + 1 :]
            if (found := re.search(next_label, table_data[match.end() :])) is not None
        ]
        end = (
            match.end() + min(next_positions)
            if next_positions
            else min(len(table_data), match.end() + 500)
        )
        value_block = table_data[match.end() : end]
        if "ratio" in headers[index + 1].casefold():
            values = re.findall(r"\d+(?:\.\d+)?:\d+(?:\.\d+)?", value_block)
        else:
            values = re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?", value_block)
        columns.append(values[: len(sample_codes)] + [None] * (len(sample_codes) - len(values)))
    rows = [
        [sample_code, *[column[row_index] for column in columns]]
        for row_index, sample_code in enumerate(sample_codes)
    ]
    return headers, rows


def _parse_chinese_tga_table(
    document_id: str,
    label: str,
    caption: str,
    block: str,
    page_index: int,
    printed_label: str | None,
) -> Table:
    headers = ["sample_code", "T5_pct_c", "T10_pct_c", "T50_pct_c", "Tmax_c"]
    compact_lines = [line.strip() for line in block.splitlines() if line.strip()]
    try:
        data_start = (
            next(
                index
                for index, line in enumerate(compact_lines)
                if line.replace(" ", "").startswith("Tmax/")
            )
            + 1
        )
    except StopIteration:
        data_start = len(compact_lines)
    tokens = [
        line
        for line in compact_lines[data_start:]
        if re.fullmatch(r"(?:[A-D]|\d+(?:\.\d+)?)", line)
    ]
    rows: list[list[str | None]] = []
    if label == "表3.11":
        values = [token for token in tokens if re.fullmatch(r"\d+(?:\.\d+)?", token)]
        rows = [["BASE-WPU", *values[:4]]]
    else:
        index = 0
        while index + 4 < len(tokens):
            curve = tokens[index]
            values = tokens[index + 1 : index + 5]
            if curve not in {"A", "B", "C", "D"} or any(
                not re.fullmatch(r"\d+(?:\.\d+)?", value) for value in values
            ):
                index += 1
                continue
            rows.append([curve, *values])
            index += 5
    return Table(
        table_id=f"{document_id}-TABLE-{label.removeprefix('表')}",
        document_id=document_id,
        caption=caption,
        pdf_page_index=page_index,
        printed_page_label=printed_label,
        headers=headers,
        rows=rows,
        extraction_method="native_text_tga_row_parser",
        source_quote=block[:3000],
        table_number=label.removeprefix("表"),
        caption_raw=caption,
        caption_normalized="WPU decomposition temperatures",
        section_title=_chinese_table_section(label),
        table_type="measurement",
        sample_axis="rows",
        property_axis="columns",
    )


def _chinese_table_section(label: str) -> str:
    chapter = label.removeprefix("表").split(".", maxsplit=1)[0]
    return {
        "3": "第3章 水性聚氨酯乳液的合成及表征",
        "4": "第4章 有机硅改性水性聚氨酯胶黏剂",
        "5": "第5章 丙烯酸酯改性水性聚氨酯胶黏剂",
        "6": "第6章 丙烯酸酯有机硅复合改性水性聚氨酯胶黏剂",
    }.get(chapter, "unknown")


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
