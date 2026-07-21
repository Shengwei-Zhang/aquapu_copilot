from backend.domain.unified_extraction_schemas import DocumentPackage


def test_figure_numbers_are_unique_after_bilingual_deduplication(
    v2_packages: dict[str, DocumentPackage],
) -> None:
    for package in v2_packages.values():
        keys = [(figure.document_id, figure.figure_number) for figure in package.figures]
        assert len(keys) == len(set(keys))
