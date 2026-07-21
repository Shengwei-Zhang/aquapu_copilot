def test_figure_5_links_table_3(v311_packages: dict) -> None:
    package = v311_packages["LIT-BCAE462C8926"]
    figure = next(item for item in package.figures if item.figure_number == "5")
    assert "LIT-BCAE462C8926-TABLE-3" in figure.related_table_ids
    assert figure.validation_only
    assert not figure.contains_unique_information
