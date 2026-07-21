from backend.domain.unified_extraction_schemas import DocumentPackage


def test_characterization_observation(
    v3_packages: dict[str, DocumentPackage],
) -> None:
    package = v3_packages["LIT-BF8CB545F1A3"]
    observations = package.characterization_observations
    assert any(item.observation_type == "ftir_peak_assignment" for item in observations)
    assert any("tga_interpretation" in item.observation_type for item in observations)
    assert all(item.source_quote and item.extraction_method for item in observations)
