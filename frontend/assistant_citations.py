"""Safe, deterministic citation rendering for the R&D Assistant."""

from __future__ import annotations

import html
import re
from collections import defaultdict
from typing import Any

_CITATION_PATTERN = re.compile(r"\[([A-Za-z0-9_.:/-]+(?:#[A-Za-z0-9_.:/-]+)?)\]")


def build_citation_view(
    conclusion: str,
    sources: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Render trusted citation links while escaping all model-authored HTML.

    New answers use ``DOCUMENT#ENTITY`` labels.  Older document-only labels are
    mapped to matching sources in stable response order so persisted answers remain
    readable without mutating their stored content.
    """

    exact_sources: dict[str, dict[str, Any]] = {}
    document_sources: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for source in sources:
        source_id = str(source.get("source_id") or "").strip()
        if not source_id:
            continue
        document_sources[source_id].append(source)
        chunk_id = str(source.get("chunk_id") or "").strip()
        if chunk_id:
            exact_sources[f"{source_id}#{chunk_id}"] = source
            exact_sources.setdefault(f"{source_id}#{chunk_id.rsplit(':', 1)[-1]}", source)

    document_cursor: dict[str, int] = defaultdict(int)
    reference_number_by_key: dict[tuple[str, str], int] = {}
    references: list[dict[str, Any]] = []
    rendered: list[str] = []
    previous_end = 0

    for match in _CITATION_PATTERN.finditer(conclusion):
        rendered.append(html.escape(conclusion[previous_end : match.start()]))
        marker = match.group(1)
        selected_source: dict[str, Any] | None = exact_sources.get(marker)
        if selected_source is None and "#" not in marker:
            candidates = document_sources.get(marker, [])
            if candidates:
                cursor = document_cursor[marker]
                selected_source = candidates[min(cursor, len(candidates) - 1)]
                document_cursor[marker] = cursor + 1

        if selected_source is None:
            rendered.append(html.escape(match.group(0)))
        else:
            source_id = str(selected_source.get("source_id") or "")
            chunk_id = str(selected_source.get("chunk_id") or "")
            reference_key = (source_id, chunk_id)
            number = reference_number_by_key.get(reference_key)
            if number is None:
                number = len(references) + 1
                reference_number_by_key[reference_key] = number
                references.append({"number": number, **selected_source})
            title = str(selected_source.get("title") or source_id)
            rendered.append(
                '<sup class="assistant-citation">'
                f'<a href="#assistant-evidence-{number}" '
                f'title="{html.escape(title, quote=True)}">{number}</a>'
                "</sup>"
            )
        previous_end = match.end()

    rendered.append(html.escape(conclusion[previous_end:]))
    conclusion_html = "".join(rendered).replace("\n", "<br>")
    return conclusion_html, references


def reference_html(reference: dict[str, Any]) -> str:
    """Return one escaped, linkable reference card."""

    number = int(reference["number"])
    source_id = html.escape(str(reference.get("source_id") or "Unknown source"))
    title = html.escape(str(reference.get("title") or source_id))
    chunk_id = html.escape(str(reference.get("chunk_id") or ""))
    quote = html.escape(str(reference.get("quote") or "No quote available."))
    page = reference.get("page_number")
    locator_parts = [source_id]
    if page is not None:
        locator_parts.append(f"page {html.escape(str(page))}")
    if chunk_id:
        locator_parts.append(chunk_id)
    locator = " · ".join(locator_parts)
    return (
        f'<div id="assistant-evidence-{number}" class="assistant-reference" '
        'style="scroll-margin-top: 1rem; margin: 0.8rem 0;">'
        f'<strong>{number}. {title}</strong><br>'
        f'<small>{locator}</small><br>'
        f'<span>{quote}</span> '
        '<a href="#assistant-answer">↩</a>'
        "</div>"
    )
