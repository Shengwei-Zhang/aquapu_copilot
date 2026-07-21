from pathlib import Path

from backend.domain.unified_extraction_schemas import DocumentPackage


def test_figure_crops_are_real_and_not_page_images(
    v2_packages: dict[str, DocumentPackage],
) -> None:
    for package in v2_packages.values():
        for figure in package.figures:
            assert figure.visual_extraction_status == "cropped"
            assert figure.bounding_box is not None
            assert figure.crop_path
            assert "figure_crops" in figure.crop_path
            assert Path(figure.crop_path).exists()
            assert "page_images" not in figure.image_path
