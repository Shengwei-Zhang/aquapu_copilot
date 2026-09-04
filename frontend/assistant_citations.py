"""Safe, deterministic citation rendering for the R&D Assistant."""

from __future__ import annotations

import html
import re
from collections import defaultdict
from typing import Any

_CITATION_PATTERN = re.compile(r"\[([A-Za-z0-9_.:/-]+(?:#[A-Za-z0-9_.:/-]+)?)\]")
_SECTION_PATTERN = re.compile(
    r"(?:^|(?<=[.\n]))\s*(?:#{1,6}\s*)?"
    r"(Sample identity|Formulation|Ordered procedure|Test methods|"
    r"Performance results|Missing or unresolved information)\s*(?::|\n+)",
    flags=re.IGNORECASE,
)
_SECTION_TITLES = {
    "sample identity": "Sample identity",
    "formulation": "Formulation",
    "ordered procedure": "Ordered procedure",
    "test methods": "Test methods",
    "performance results": "Performance results",
    "missing or unresolved information": "Missing or unresolved information",
}


class _CitationRenderer:
    """Render citations once while grouping records backed by one source passage."""

    def __init__(self, sources: list[dict[str, Any]]) -> None:
        self.exact_sources: dict[str, dict[str, Any]] = {}
        self.document_sources: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for source in sources:
            source_id = str(source.get("source_id") or "").strip()
            if not source_id:
                continue
            self.document_sources[source_id].append(source)
            chunk_id = str(source.get("chunk_id") or "").strip()
            if chunk_id:
                self.exact_sources[f"{source_id}#{chunk_id}"] = source
                self.exact_sources.setdefault(f"{source_id}#{chunk_id.rsplit(':', 1)[-1]}", source)

        self.document_cursor: dict[str, int] = defaultdict(int)
        self.reference_number_by_key: dict[tuple[str, ...], int] = {}
        self.references: list[dict[str, Any]] = []

    def render(self, text: str) -> str:
        rendered: list[str] = []
        previous_end = 0

        for match in _CITATION_PATTERN.finditer(text):
            rendered.append(html.escape(text[previous_end : match.start()]))
            selected_source = self._select_source(match.group(1))
            if selected_source is None:
                rendered.append(html.escape(match.group(0)))
            else:
                number = self._reference_number(selected_source)
                title = str(
                    selected_source.get("title") or selected_source.get("source_id") or "Evidence"
                )
                rendered.append(
                    '<sup class="assistant-citation">'
                    f'<a href="#assistant-evidence-{number}" '
                    f'title="{html.escape(title, quote=True)}">{number}</a>'
                    "</sup>"
                )
            previous_end = match.end()

        rendered.append(html.escape(text[previous_end:]))
        return "".join(rendered)

    def _select_source(self, marker: str) -> dict[str, Any] | None:
        selected_source = self.exact_sources.get(marker)
        if selected_source is None and "#" not in marker:
            candidates = self.document_sources.get(marker, [])
            if candidates:
                cursor = self.document_cursor[marker]
                selected_source = candidates[min(cursor, len(candidates) - 1)]
                self.document_cursor[marker] = cursor + 1
        return selected_source

    def _reference_number(self, source: dict[str, Any]) -> int:
        reference_key = _evidence_group_key(source)
        number = self.reference_number_by_key.get(reference_key)
        linked_record = {
            "chunk_id": str(source.get("chunk_id") or ""),
            "title": str(source.get("title") or ""),
            "source_type": str(source.get("source_type") or ""),
        }
        if number is None:
            number = len(self.references) + 1
            self.reference_number_by_key[reference_key] = number
            self.references.append(
                {
                    **source,
                    "number": number,
                    "linked_records": [linked_record],
                }
            )
        else:
            records = self.references[number - 1]["linked_records"]
            if linked_record not in records:
                records.append(linked_record)
        return number


def build_citation_view(
    conclusion: str,
    sources: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Render trusted citation links while escaping all model-authored HTML.

    New answers use ``DOCUMENT#ENTITY`` labels.  Older document-only labels are
    mapped to matching sources in stable response order so persisted answers remain
    readable without mutating their stored content.
    """

    renderer = _CitationRenderer(sources)
    conclusion_html = renderer.render(conclusion).replace("\n", "<br>")
    return conclusion_html, renderer.references


def build_readable_answer_view(
    conclusion: str,
    missing: str,
    sources: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], str, list[dict[str, Any]]]:
    """Build a compact reading view and one de-duplicated reference list.

    Model text is always escaped before controlled headings, lists, and citation
    links are added. Older paragraph-style answers are split on their known dossier
    labels, while newer newline/bullet answers retain their intended structure.
    """

    renderer = _CitationRenderer(sources)
    raw_sections = _split_answer_sections(conclusion)
    rendered_sections: list[dict[str, str]] = []
    embedded_missing = ""
    for title, body in raw_sections:
        if title == "Missing or unresolved information":
            embedded_missing = body
            continue
        rendered_sections.append(
            {
                "title": title,
                "html": _readable_body_html(title, body, renderer),
            }
        )

    effective_missing = missing.strip() or embedded_missing.strip()
    missing_html = (
        _readable_body_html(
            "Missing or unresolved information",
            effective_missing,
            renderer,
            prefer_list=True,
        )
        if effective_missing
        else ""
    )
    return rendered_sections, missing_html, renderer.references


def reference_html(reference: dict[str, Any]) -> str:
    """Return one compact, escaped, linkable evidence-passage card."""

    number = int(reference["number"])
    source_id = html.escape(str(reference.get("source_id") or "Unknown source"))
    title = html.escape(str(reference.get("title") or source_id))
    chunk_id = html.escape(str(reference.get("chunk_id") or ""))
    quote = " ".join(str(reference.get("quote") or "No quote available.").split())
    quote_preview = quote if len(quote) <= 280 else f"{quote[:279]}…"
    quote_html = html.escape(quote_preview)
    page = reference.get("page_number")
    linked_records = reference.get("linked_records")
    record_count = len(linked_records) if isinstance(linked_records, list) else 1
    locator_parts = [source_id]
    if page is not None:
        locator_parts.append(f"page {html.escape(str(page))}")
    if record_count > 1:
        locator_parts.append(f"supports {record_count} linked records")
        title = f"{title} · {record_count} linked records"
    elif chunk_id:
        locator_parts.append(chunk_id)
    locator = " · ".join(locator_parts)
    return (
        f'<div id="assistant-evidence-{number}" class="assistant-reference" '
        'style="scroll-margin-top: 1rem; margin: 0.8rem 0;">'
        f"<strong>{number}. {title}</strong><br>"
        f"<small>{locator}</small><br>"
        f"<span>{quote_html}</span> "
        '<a href="#assistant-answer">↩</a>'
        "</div>"
    )


def _evidence_group_key(source: dict[str, Any]) -> tuple[str, ...]:
    """Return a stable identity for one human-readable source passage."""

    source_id = str(source.get("source_id") or "").strip()
    page = str(source.get("page_number") or "")
    quote = " ".join(str(source.get("quote") or "").split()).casefold()
    if quote:
        return ("passage", source_id, page, quote)
    return ("record", source_id, str(source.get("chunk_id") or "").strip())


def _split_answer_sections(conclusion: str) -> list[tuple[str, str]]:
    text = conclusion.strip()
    matches = list(_SECTION_PATTERN.finditer(text))
    if not matches:
        return [("Answer", text)]

    sections: list[tuple[str, str]] = []
    preamble = text[: matches[0].start()].strip()
    if preamble and not preamble.casefold().startswith("complete dossier"):
        sections.append(("Summary", preamble))
    for index, match in enumerate(matches):
        title = _SECTION_TITLES[match.group(1).casefold()]
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end() : end].strip()
        if body:
            sections.append((title, body))
    return sections or [("Answer", text)]


def _readable_body_html(
    title: str,
    body: str,
    renderer: _CitationRenderer,
    *,
    prefer_list: bool = False,
) -> str:
    text = body.strip()
    if not text:
        return ""

    if title == "Ordered procedure":
        steps = _explicit_ordered_items(text) or _numbered_procedure_items(text)
        if len(steps) > 1:
            return "<ol>" + "".join(f"<li>{renderer.render(item)}</li>" for item in steps) + "</ol>"

    list_items = _explicit_list_items(text)
    if not list_items and prefer_list:
        prefix = re.compile(
            r"^(?:No contradictions are apparent among the supplied evidence\.\s*)?"
            r"(?:Missing or unresolved information:\s*)?",
            flags=re.IGNORECASE,
        )
        normalized = prefix.sub("", text).strip()
        list_items = [item.strip() for item in re.split(r";\s+", normalized) if item.strip()]
    if list_items:
        return (
            "<ul>" + "".join(f"<li>{renderer.render(item)}</li>" for item in list_items) + "</ul>"
        )
    return f"<p>{renderer.render(text).replace(chr(10), '<br>')}</p>"


def _explicit_list_items(text: str) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return []
    items = [re.sub(r"^(?:[-*]|\d+[.)])\s+", "", line) for line in lines]
    return items if all(item != line for item, line in zip(items, lines, strict=True)) else []


def _explicit_ordered_items(text: str) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 2 or not all(re.match(r"^\d+[.)]\s+", line) for line in lines):
        return []
    return [re.sub(r"^\d+[.)]\s+", "", line) for line in lines]


def _numbered_procedure_items(text: str) -> list[str]:
    matches = list(re.finditer(r"\bProcedure step\s+\d+\s*:\s*", text, re.IGNORECASE))
    if len(matches) < 2:
        return []
    return [
        text[match.end() : matches[index + 1].start() if index + 1 < len(matches) else len(text)]
        .strip()
        .rstrip(".")
        for index, match in enumerate(matches)
    ]
