"""Locate bounded experiment contexts using deterministic local rules."""

from collections import defaultdict

from backend.domain.extraction_schemas import CandidateSection, ExperimentCandidates
from backend.services.literature.artifacts import PageArtifact, TableArtifact

CHINESE_KEYWORDS = (
    "实验部分",
    "实验原料",
    "原料与试剂",
    "实验方法",
    "水性聚氨酯制备",
    "聚氨酯合成",
    "预聚体制备",
    "乳化",
    "分散",
    "扩链",
    "中和",
    "配方",
    "性能测试",
    "表征",
    "结果与讨论",
    "剥离强度",
    "黏度",
    "粘度",
    "固含量",
    "粒径",
    "吸水率",
    "耐水性",
    "拉伸强度",
    "断裂伸长率",
)
ENGLISH_KEYWORDS = (
    "experimental",
    "materials",
    "methods",
    "preparation",
    "synthesis",
    "formulation",
    "prepolymer",
    "neutralization",
    "dispersion",
    "chain extension",
    "characterization",
    "results and discussion",
    "peel strength",
    "viscosity",
    "solid content",
    "particle size",
    "water absorption",
    "tensile strength",
    "elongation",
)
KEYWORDS = (*CHINESE_KEYWORDS, *ENGLISH_KEYWORDS)


def locate_experiment_sections(
    document_id: str,
    pages: list[PageArtifact],
    tables: list[TableArtifact],
    *,
    max_sections: int = 12,
    context_radius: int = 1,
    max_pages_per_section: int = 4,
) -> ExperimentCandidates:
    """Rank relevant pages and combine adjacent bounded ranges."""

    table_ids_by_page: dict[int, list[str]] = defaultdict(list)
    for table in tables:
        table_ids_by_page[table.page_number].append(table.table_id)

    matched: dict[int, list[str]] = {}
    for page in pages:
        folded = page.text.casefold()
        keywords = [keyword for keyword in KEYWORDS if keyword.casefold() in folded]
        if keywords or table_ids_by_page.get(page.page_number):
            matched[page.page_number] = keywords

    expanded_pages: set[int] = set()
    page_numbers = {page.page_number for page in pages}
    for page_number in matched:
        for candidate in range(
            page_number - context_radius,
            page_number + context_radius + 1,
        ):
            if candidate in page_numbers:
                expanded_pages.add(candidate)

    ranges = [
        chunk
        for page_range in _contiguous_ranges(sorted(expanded_pages))
        for chunk in _chunk_range(page_range, max_pages_per_section)
    ]
    sections: list[CandidateSection] = []
    for index, (start, end) in enumerate(ranges, start=1):
        keywords = sorted(
            {
                keyword
                for page_number in range(start, end + 1)
                for keyword in matched.get(page_number, [])
            }
        )
        table_ids = [
            table_id
            for page_number in range(start, end + 1)
            for table_id in table_ids_by_page.get(page_number, [])
        ]
        score = len(keywords) * 2.0 + len(table_ids) * 3.0
        if any(keyword in keywords for keyword in ("实验部分", "experimental", "配方")):
            score += 5.0
        sections.append(
            CandidateSection(
                section_id=f"{document_id}-SEC-{index:03d}",
                page_start=start,
                page_end=end,
                matched_keywords=keywords,
                related_table_ids=table_ids,
                relevance_score=score,
                warnings=[] if keywords else ["Selected because a parser table was present."],
            )
        )

    sections = sorted(
        sections,
        key=lambda section: (
            -section.relevance_score,
            section.page_start,
        ),
    )[:max_sections]
    return ExperimentCandidates(
        document_id=document_id,
        candidate_sections=sections,
        warnings=[] if sections else ["No experiment-like section was located."],
    )


def _contiguous_ranges(values: list[int]) -> list[tuple[int, int]]:
    if not values:
        return []
    ranges: list[tuple[int, int]] = []
    start = previous = values[0]
    for value in values[1:]:
        if value > previous + 1:
            ranges.append((start, previous))
            start = value
        previous = value
    ranges.append((start, previous))
    return ranges


def _chunk_range(
    page_range: tuple[int, int],
    max_pages: int,
) -> list[tuple[int, int]]:
    start, end = page_range
    return [
        (chunk_start, min(end, chunk_start + max_pages - 1))
        for chunk_start in range(start, end + 1, max_pages)
    ]
