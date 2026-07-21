from backend.domain.unified_extraction_schemas import DocumentPackage


def test_material_discovery_from_procedure(
    v31_packages: dict[str, DocumentPackage],
) -> None:
    package = v31_packages["LIT-BCAE462C8926"]
    scopes = {
        material.canonical_name: material.material_scope
        for material in package.materials
    }
    assert {"DBTDL", "MEK", "TEA", "water"} <= scopes.keys()
    assert scopes["DBTDL"] == "catalyst"
    assert scopes["MEK"] == "process_solvent"
    assert scopes["TEA"] == "neutralizer"
    assert scopes["water"] == "dispersion_medium"
    assert scopes["THF"] == "test_solvent"
    assert scopes["PET"] == "backing"
