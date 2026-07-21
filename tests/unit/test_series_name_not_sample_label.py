import re

from backend.domain.unified_extraction_schemas import DocumentPackage


def test_series_name_is_not_last_sample_label(
    v2_packages: dict[str, DocumentPackage],
) -> None:
    names = [
        series.series_name or ""
        for package in v2_packages.values()
        for series in package.experiment_series
    ]
    assert all(re.fullmatch(r"(?:WPU|PSA)\d+", name) is None for name in names)
