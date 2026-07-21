from backend.domain.unified_extraction_schemas import DocumentPackage, FigureType


def test_figure_caption_classification(
    v31_packages: dict[str, DocumentPackage],
) -> None:
    figures = [
        figure for package in v31_packages.values() for figure in package.figures
    ]
    captioned = [figure for figure in figures if figure.caption]
    assert all(figure.figure_type != FigureType.UNKNOWN for figure in captioned)
    assert sum(figure.figure_type == FigureType.UNKNOWN for figure in figures) / len(figures) < 0.1
    assert all(
        figure.figure_classification_status == "deterministic"
        for figure in captioned
    )
