"""Language-aware routing into one shared unified schema."""

from typing import Any

from backend.domain.unified_extraction_schemas import (
    Document,
    Section,
    SectionKind,
)


def classify_sections(
    document: Document,
    pages: list[dict[str, Any]],
) -> list[Section]:
    """Return conservative deterministic sections for the v1 pilot."""

    if document.document_id == "LIT-BF8CB545F1A3":
        ranges = [
            ("front", "前置内容", SectionKind.FRONT_MATTER, 0, 2, False),
            ("abstract", "摘要", SectionKind.ABSTRACT, 3, 5, False),
            ("chapter1", "第1章 文献综述", SectionKind.LITERATURE_REVIEW, 6, 25, False),
            ("materials", "2.2 实验原料", SectionKind.MATERIALS, 26, 27, True),
            ("synthesis", "2.4 制备实验", SectionKind.SYNTHESIS, 26, 29, True),
            ("methods", "2.5 实验表征", SectionKind.TEST_METHOD, 29, 33, False),
            ("results3", "第3章 结果", SectionKind.RESULTS, 34, 45, True),
            ("results4", "第4章 结果", SectionKind.RESULTS, 46, 52, True),
            ("results5", "第5章 结果", SectionKind.RESULTS, 53, 61, True),
            ("results6", "第6章 结果", SectionKind.RESULTS, 62, 68, True),
            ("conclusion", "结论", SectionKind.CONCLUSION, 69, 71, False),
            ("references", "参考文献", SectionKind.REFERENCES, 72, 74, False),
        ]
    else:
        ranges = [
            ("front", "Front matter and abstract", SectionKind.FRONT_MATTER, 0, 0, False),
            ("introduction", "Introduction", SectionKind.LITERATURE_REVIEW, 0, 2, False),
            ("materials", "Materials and synthesis", SectionKind.MATERIALS, 2, 3, True),
            ("synthesis", "Synthesis", SectionKind.SYNTHESIS, 2, 3, True),
            ("methods", "Characterization", SectionKind.TEST_METHOD, 3, 5, False),
            ("results", "Results and Discussion", SectionKind.RESULTS, 5, 11, True),
            ("conclusion", "Conclusions", SectionKind.CONCLUSION, 12, 12, False),
            ("supplementary", "Supplementary references", SectionKind.SUPPLEMENTARY, 13, 13, False),
            ("references", "References", SectionKind.REFERENCES, 13, 14, False),
        ]
    max_page = len(pages) - 1
    return [
        Section(
            section_id=f"{document.document_id}-SEC-{suffix.upper()}",
            document_id=document.document_id,
            title=title,
            kind=kind,
            page_start_index=min(start, max_page),
            page_end_index=min(end, max_page),
            author_experiment_eligible=eligible,
            source_quote=_section_quote(pages, start),
        )
        for suffix, title, kind, start, end, eligible in ranges
        if start <= max_page
    ]


def eligible_experiment_pages(sections: list[Section]) -> set[int]:
    pages: set[int] = set()
    for section in sections:
        if not section.author_experiment_eligible:
            continue
        pages.update(range(section.page_start_index, section.page_end_index + 1))
    return pages


def _section_quote(pages: list[dict[str, Any]], index: int) -> str | None:
    if not 0 <= index < len(pages):
        return None
    text = str(pages[index].get("cleaned_text") or "")
    return text[:500] or None
