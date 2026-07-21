from backend.domain.unified_extraction_schemas import DocumentPackage


def test_chinese_modification_procedures_have_specific_steps(
    v2_packages: dict[str, DocumentPackage],
) -> None:
    procedures = {
        procedure.name: {step.stage for step in procedure.steps}
        for procedure in v2_packages["LIT-BF8CB545F1A3"].procedures
    }
    assert "silane_modification" in procedures["kh550 modified"]
    assert {"end_capping", "acrylate_polymerization", "initiation"}.issubset(
        procedures["acrylate modified"]
    )
    assert {"silane_modification", "end_capping", "initiation"}.issubset(
        procedures["dual modified"]
    )
