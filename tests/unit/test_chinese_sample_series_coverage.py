from backend.domain.unified_extraction_schemas import DocumentPackage


def test_chinese_sample_series_coverage(
    v2_packages: dict[str, DocumentPackage],
) -> None:
    package = v2_packages["LIT-BF8CB545F1A3"]
    labels = {sample.source_sample_label for sample in package.samples}
    expected = {
        *(f"WPU{index}" for index in range(1, 16)),
        *(f"WPU{index}" for index in range(21, 41)),
    }
    assert expected.issubset(labels)
    assert not {f"WPU{index}" for index in range(16, 21)} & labels
    assert len(package.experiment_series) == 8
