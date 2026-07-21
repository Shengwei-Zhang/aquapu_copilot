from backend.domain.unified_extraction_schemas import DocumentPackage


def test_psa1_is_not_assigned_to_amine_dispersion_branch(
    v2_packages: dict[str, DocumentPackage],
) -> None:
    package = v2_packages["LIT-BCAE462C8926"]
    psa1 = "LIT-BCAE462C8926-PSA1"
    steps = [step for procedure in package.procedures for step in procedure.steps]
    assert all(psa1 not in step.applies_to_sample_ids for step in steps if step.temperature_c == 55)
    assert any(psa1 in step.applies_to_sample_ids and step.temperature_c == 20 for step in steps)
