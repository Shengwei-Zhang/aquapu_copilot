from backend.domain.unified_extraction_schemas import DocumentPackage


def test_every_pilot_measurement_has_valid_test_method(
    v2_packages: dict[str, DocumentPackage],
) -> None:
    for package in v2_packages.values():
        method_ids = {method.test_method_id for method in package.test_methods}
        assert package.measurements
        assert all(measurement.test_method_id in method_ids for measurement in package.measurements)
