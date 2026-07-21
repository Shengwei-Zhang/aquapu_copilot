def test_ftir_observation_not_linked_to_tga_series(
    v311_packages: dict,
) -> None:
    package = v311_packages["LIT-BF8CB545F1A3"]
    observations = [
        item
        for item in package.characterization_observations
        if item.peak_position in {1240, 840, 1130, 1184, 1090}
    ]
    assert {
        item.sample_group_id for item in observations
    } == {"SERIES-LIT-BF8CB545F1A3-DUAL"}
