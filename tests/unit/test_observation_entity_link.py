from backend.domain.unified_extraction_schemas import DocumentPackage


def test_observation_entity_link(
    v31_packages: dict[str, DocumentPackage],
) -> None:
    observations = [
        item
        for package in v31_packages.values()
        for item in package.characterization_observations
    ]
    assert all(
        item.sample_id or item.sample_group_id or item.figure_id
        for item in observations
    )
