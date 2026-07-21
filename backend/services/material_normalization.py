"""Conservative material-name normalization backed by a reviewed registry."""

import csv
import re
from pathlib import Path

from pydantic import BaseModel

from backend.domain.enums import ComponentRole

NON_ALPHANUMERIC = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")


class MaterialEntry(BaseModel):
    canonical_name: str
    display_name_cn: str | None = None
    display_name_en: str | None = None
    abbreviation: str | None = None
    synonyms: list[str]
    role: ComponentRole
    cas_number: str | None = None
    smiles: str | None = None
    molecular_weight: float | None = None
    equivalent_weight: float | None = None
    functional_group: str | None = None
    review_status: str
    notes: str | None = None


class MaterialNormalizationResult(BaseModel):
    raw_name: str
    canonical_name: str | None
    match_method: str
    confidence: float
    needs_review: bool
    warnings: list[str] = []


class MaterialNormalizer:
    """Resolve only registry-backed names; unknown materials remain unknown."""

    def __init__(self, entries: list[MaterialEntry]) -> None:
        self._entries = entries

    @classmethod
    def from_csv(cls, path: Path) -> "MaterialNormalizer":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            entries = []
            for row in csv.DictReader(stream):
                row["synonyms"] = [
                    value.strip() for value in row.get("synonyms", "").split("|") if value.strip()
                ]
                for field in ("molecular_weight", "equivalent_weight"):
                    row[field] = float(row[field]) if row.get(field) else None
                for field in (
                    "display_name_cn",
                    "display_name_en",
                    "abbreviation",
                    "cas_number",
                    "smiles",
                    "functional_group",
                    "notes",
                ):
                    row[field] = row.get(field) or None
                entries.append(MaterialEntry.model_validate(row))
        return cls(entries)

    def normalize(self, raw_name: str) -> MaterialNormalizationResult:
        stripped = raw_name.strip()
        for entry in self._entries:
            if stripped.casefold() == entry.canonical_name.casefold():
                return _matched(raw_name, entry, "canonical_name", 1.0)
        for entry in self._entries:
            if entry.abbreviation and stripped.casefold() == entry.abbreviation.casefold():
                return _matched(raw_name, entry, "abbreviation", 0.99)
        for entry in self._entries:
            if any(stripped.casefold() == item.casefold() for item in entry.synonyms):
                return _matched(raw_name, entry, "synonym", 0.98)
        normalized = _normalized_key(stripped)
        for entry in self._entries:
            candidates = [
                entry.canonical_name,
                entry.abbreviation or "",
                *entry.synonyms,
            ]
            if normalized and normalized in {_normalized_key(item) for item in candidates}:
                return _matched(raw_name, entry, "normalized_text", 0.95)
        return MaterialNormalizationResult(
            raw_name=raw_name,
            canonical_name=None,
            match_method="unmatched",
            confidence=0.0,
            needs_review=True,
            warnings=["Unknown material was not forced into an existing registry entry."],
        )


def _matched(
    raw_name: str,
    entry: MaterialEntry,
    method: str,
    confidence: float,
) -> MaterialNormalizationResult:
    return MaterialNormalizationResult(
        raw_name=raw_name,
        canonical_name=entry.canonical_name,
        match_method=method,
        confidence=confidence,
        needs_review=entry.review_status != "approved",
    )


def _normalized_key(value: str) -> str:
    return NON_ALPHANUMERIC.sub("", value.casefold())
