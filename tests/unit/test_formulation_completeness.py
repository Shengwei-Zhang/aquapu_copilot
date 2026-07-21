from backend.domain.unified_extraction_schemas import DocumentPackage


def test_formulation_completeness(
    v3_packages: dict[str, DocumentPackage],
) -> None:
    chinese = v3_packages["LIT-BF8CB545F1A3"]
    english = v3_packages["LIT-BCAE462C8926"]
    assert {item.formulation_completeness for item in chinese.formulation_components} == {
        "variable_only"
    }
    assert {item.formulation_completeness for item in english.formulation_components} == {"full"}
