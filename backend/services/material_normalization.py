"""Conservative material-name normalization backed by a reviewed registry."""

import csv
import json
import re
import unicodedata
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from backend.domain.enums import ComponentRole

NON_ALPHANUMERIC = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")
CHEMICAL_IDENTITY_VERSION = "material-identities-v1"


class MaterialIdentityRecord(BaseModel):
    """Reference connectivity and polymer/industrial identity, at the supported resolution."""

    model_config = ConfigDict(frozen=True)
    raw_name: str
    canonical_name: str | None = None
    identity_kind: Literal["small_molecule", "polymer", "industrial_material", "unresolved"] = (
        "unresolved"
    )
    role: ComponentRole | None = None
    smiles: str | None = None
    pubchem_cid: int | None = None
    inchikey: str | None = None
    verification_source: str | None = None
    repeat_unit_smiles: str | None = None
    end_groups: str | None = None
    needs_review: bool = True


def _identity_key(name: str) -> str:
    # Retain punctuation that distinguishes locants, grades, and mixtures.
    name = unicodedata.normalize("NFKC", name).replace("′", "'").replace("’", "'")
    return re.sub(r"\s*([(),-])\s*", r"\1", " ".join(name.casefold().split()))


@cache
def _identity_aliases() -> dict[str, tuple[MaterialIdentityRecord, bool]]:
    registry = files("backend").joinpath("registry", "material_identities.json")
    aliases: dict[str, tuple[MaterialIdentityRecord, bool]] = {}
    for row in json.loads(registry.read_text(encoding="utf-8")):
        names = [row["canonical_name"], *row.pop("aliases")]
        ambiguous = row.pop("requires_expansion")
        identity = MaterialIdentityRecord(raw_name=row["canonical_name"], **row)
        for name in [*names, *ambiguous]:
            key = _identity_key(name)
            if key in aliases:
                raise ValueError(f"Duplicate registry alias: {name}")
            aliases[key] = identity, name in ambiguous
    return aliases


def resolve_material_identity(
    raw_name: str, *, expanded_name: str | None = None
) -> MaterialIdentityRecord:
    """Resolve exact names using the offline reference registry and a paper-local expansion."""

    unresolved = MaterialIdentityRecord(raw_name=raw_name)
    aliases = _identity_aliases()
    match = aliases.get(_identity_key(raw_name))
    if match is None:
        return unresolved
    identity, requires_expansion = match
    if expanded_name is not None:
        expanded = aliases.get(_identity_key(expanded_name))
        if expanded is None or expanded[0] != identity or expanded[1]:
            return unresolved
    elif requires_expansion:
        return unresolved
    return identity.model_copy(update={"raw_name": raw_name})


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
