from backend.domain.unified_extraction_schemas import DocumentPackage


def test_material_scope(v3_packages: dict[str, DocumentPackage]) -> None:
    package = v3_packages["LIT-BF8CB545F1A3"]
    scopes = {material.canonical_name: material.material_scope for material in package.materials}
    assert scopes["DBTDL"] == "catalyst"
    assert scopes["TEA"] == "neutralizer"
    assert scopes["HCl"] == "test_reagent"
    assert scopes["bromophenol blue"] == "test_reagent"
    assert scopes["NMP"] == "process_solvent"
