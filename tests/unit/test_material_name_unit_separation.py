import re

from backend.domain.unified_extraction_schemas import DocumentPackage


def test_material_names_do_not_contain_unit_suffixes(
    v2_packages: dict[str, DocumentPackage],
) -> None:
    package = v2_packages["LIT-BCAE462C8926"]
    names = {material.canonical_name for material in package.materials}
    assert {"PPG", "HHTPB", "HDI", "DMPA", "BDO", "EDA", "AEEA", "ODA"} == names
    assert all(re.search(r"_(?:mol|g|wt|wt_pct)$", name or "") is None for name in names)
