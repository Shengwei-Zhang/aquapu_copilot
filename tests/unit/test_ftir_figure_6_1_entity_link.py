def test_ftir_figure_6_1_entity_link(v311_packages: dict) -> None:
    package = v311_packages["LIT-BF8CB545F1A3"]
    observations = [
        item
        for item in package.characterization_observations
        if item.peak_position in {1240, 840, 1130, 1184, 1090}
    ]
    assert len(observations) == 5
    assert {
        item.figure_id for item in observations
    } == {"LIT-BF8CB545F1A3-FIG-P0061-01"}
    assert all(
        item.sample_or_curve_label
        == "curve d / composite-modified WPU"
        for item in observations
    )
