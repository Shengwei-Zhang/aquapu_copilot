def test_figure_5_does_not_duplicate_peel_measurements(
    v311_packages: dict,
) -> None:
    package = v311_packages["LIT-BCAE462C8926"]
    figure = next(item for item in package.figures if item.figure_number == "5")
    assert figure.data_points == []
    peel = [
        item
        for item in package.measurements
        if item.property_name.startswith("peel_force")
    ]
    assert peel
    assert all(item.evidence.figure_id != figure.figure_id for item in peel)
