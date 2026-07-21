from backend.domain.unified_extraction_schemas import DocumentPackage


def test_all_table_foreign_keys_exist_in_registry(
    v2_packages: dict[str, DocumentPackage],
) -> None:
    for package in v2_packages.values():
        table_ids = {table.table_id for table in package.tables}
        referenced = {
            *(item.source_table_id for item in package.formulation_components),
            *(item.evidence.table_id for item in package.measurements),
            *(table_id for item in package.samples for table_id in item.source_table_ids),
            *(item.evidence.table_id for item in package.provenance),
        }
        assert {value for value in referenced if value} <= table_ids
