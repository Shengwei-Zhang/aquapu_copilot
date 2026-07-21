"""Registry-only material normalization."""

from pathlib import Path

from backend.services.material_normalization import MaterialNormalizer


def test_material_name_normalization_matches_abbreviation_and_rejects_unknown() -> None:
    normalizer = MaterialNormalizer.from_csv(Path("data/registry/material_dictionary.csv"))
    assert normalizer.normalize("IPDI").canonical_name == "isophorone diisocyanate"
    unknown = normalizer.normalize("Imaginary Polyol X-999")
    assert unknown.canonical_name is None
    assert unknown.needs_review
