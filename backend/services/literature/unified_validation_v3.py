"""Table completeness, cell alignment, and gold assertion evaluation."""

import json
import math
import re
from pathlib import Path
from typing import Any

from backend.domain.unified_extraction_schemas import (
    DocumentPackage,
    GoldValidation,
    MachineValidationState,
    ValidationIssue,
)


def validate_table_completeness(
    packages: list[DocumentPackage],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for package in packages:
        for table in package.tables:
            if table.table_type not in {"measurement", "formulation"}:
                continue
            expected = len(table.rows)
            for property_index, property_name in enumerate(table.headers[1:], start=1):
                present = [
                    index
                    for index, row in enumerate(table.rows)
                    if property_index < len(row) and row[property_index] not in {None, ""}
                ]
                missing = [index for index in range(expected) if index not in present]
                extras = [
                    index for index, row in enumerate(table.rows) if len(row) > len(table.headers)
                ]
                passed = len(present) == expected and not extras
                results.append(
                    {
                        "document_id": package.document.document_id,
                        "table_id": table.table_id,
                        "table_number": table.table_number,
                        "property_name": property_name,
                        "expected_value_count": expected,
                        "extracted_value_count": len(present),
                        "missing_positions": missing,
                        "extra_positions": extras,
                        "row_status": "passed" if passed else "failed",
                    }
                )
                if not passed:
                    table.machine_validation_status = MachineValidationState.FAILED
                    package.validation_issues.append(
                        ValidationIssue(
                            issue_id=(f"V3-{table.table_id}-{property_name}-incomplete"),
                            document_id=package.document.document_id,
                            severity="error",
                            code="table_row_incomplete",
                            message=(
                                f"{table.table_number} {property_name}: "
                                f"expected {expected}, extracted {len(present)}"
                            ),
                            entity_type="table",
                            entity_id=table.table_id,
                        )
                    )
    return results


def validate_table_cells(
    packages: list[DocumentPackage],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for package in packages:
        samples = {sample.sample_id: sample for sample in package.samples}
        for cell in package.table_cells:
            failures: list[str] = []
            sample = samples.get(cell.sample_id or "")
            if cell.sample_id and sample is None:
                failures.append("orphan_sample")
            if sample and cell.column_label_normalized != sample.sample_id:
                failures.append("column_sample_mismatch")
            if cell.row_label_normalized != cell.property_name:
                failures.append("row_property_mismatch")
            if _looks_like_caption_number(cell):
                failures.append("caption_number_as_data")
            cell.validation_status = "failed" if failures else "passed"
            results.append(
                {
                    "cell_id": cell.cell_id,
                    "document_id": cell.document_id,
                    "table_id": cell.table_id,
                    "sample_id": cell.sample_id,
                    "property_name": cell.property_name,
                    "raw_value": cell.cell_value_raw,
                    "validation_status": cell.validation_status,
                    "errors": failures,
                }
            )
            for failure in failures:
                package.validation_issues.append(
                    ValidationIssue(
                        issue_id=f"V3-{cell.cell_id}-{failure}",
                        document_id=package.document.document_id,
                        severity="error",
                        code=failure,
                        message=f"{failure}: {cell.cell_id}",
                        entity_type="table_cell",
                        entity_id=cell.cell_id,
                    )
                )
    return results


def evaluate_gold(
    packages: list[DocumentPackage],
    gold_dir: Path,
) -> list[GoldValidation]:
    package_by_id = {package.document.document_id: package for package in packages}
    validations: list[GoldValidation] = []
    for path in sorted(gold_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        package = package_by_id.get(str(data["document_id"]))
        if package is None:
            continue
        validations.extend(_evaluate_gold_document(package, data, path.name))
    by_document: dict[str, list[GoldValidation]] = {}
    for validation in validations:
        by_document.setdefault(validation.document_id, []).append(validation)
    for package in packages:
        v31_validations = [
            item
            for item in package.gold_validation
            if item.assertion_id.startswith("GOLD31-")
        ]
        package.gold_validation = [
            *by_document.get(package.document.document_id, []),
            *v31_validations,
        ]
        validations.extend(v31_validations)
    return validations


def _evaluate_gold_document(
    package: DocumentPackage,
    gold: dict[str, Any],
    source: str,
) -> list[GoldValidation]:
    results: list[GoldValidation] = []
    sample_by_label = {
        sample.source_sample_label or sample.sample_code: sample for sample in package.samples
    }
    sample_by_id = {sample.sample_id: sample for sample in package.samples}
    for sample_label, fields in gold.get("sample_variables", {}).items():
        sample = sample_by_label.get(sample_label)
        for field_name, expected in fields.items():
            actual = (
                sample.normalized_variable_value
                if sample and sample.variable_name == field_name
                else None
            )
            results.append(
                _gold_result(
                    package,
                    source,
                    f"sample-variable:{sample_label}:{field_name}",
                    "sample_variable",
                    sample.sample_id if sample else None,
                    field_name,
                    expected,
                    actual,
                )
            )
    for sample_label, fields in gold.get("measurements", {}).items():
        sample = sample_by_label.get(sample_label)
        for property_name, expected in fields.items():
            actual = _measurement_value(package, sample, property_name)
            results.append(
                _gold_result(
                    package,
                    source,
                    f"measurement:{sample_label}:{property_name}",
                    "measurement",
                    sample.sample_id if sample else None,
                    property_name,
                    expected,
                    actual,
                )
            )
    for sample_label, table_numbers in gold.get("cross_table_links", {}).items():
        sample = sample_by_label.get(sample_label)
        actual_tables = (
            sorted(_table_number(table_id) for table_id in sample.source_table_ids)
            if sample
            else []
        )
        results.append(
            _gold_result(
                package,
                source,
                f"cross-table:{sample_label}",
                "cross_table_link",
                sample.sample_id if sample else None,
                "source_table_numbers",
                sorted(table_numbers),
                actual_tables,
            )
        )
    for sample_key, fields in gold.get("categorical", {}).items():
        sample = sample_by_label.get(sample_key) or sample_by_id.get(sample_key)
        for property_name, expected in fields.items():
            record = next(
                (
                    item
                    for item in package.categorical_measurements
                    if sample
                    and item.sample_id == sample.sample_id
                    and item.property_name == property_name
                ),
                None,
            )
            results.append(
                _gold_result(
                    package,
                    source,
                    f"categorical:{sample_key}:{property_name}",
                    "categorical_measurement",
                    sample.sample_id if sample else None,
                    property_name,
                    expected,
                    record.normalized_category if record else None,
                )
            )
    if "sample_codes" in gold:
        expected_codes = sorted(gold["sample_codes"])
        actual_codes = sorted(
            sample.source_sample_label for sample in package.samples if sample.source_sample_label
        )
        results.append(
            _gold_result(
                package,
                source,
                "sample-codes",
                "sample_set",
                None,
                "sample_codes",
                expected_codes,
                actual_codes,
            )
        )
    material_by_id = {material.material_id: material for material in package.materials}
    for sample_label, expected_components in gold.get("formulations", {}).items():
        sample = sample_by_label.get(sample_label)
        for material_name, expected in expected_components.items():
            matches = [
                component
                for component in package.formulation_components
                if sample
                and component.sample_id == sample.sample_id
                and material_by_id[component.material_id].canonical_name == material_name
            ]
            actual = matches[0].raw_value if matches else None
            results.append(
                _gold_result(
                    package,
                    source,
                    f"formulation:{sample_label}:{material_name}",
                    "formulation_component",
                    sample.sample_id if sample else None,
                    material_name,
                    expected,
                    actual,
                )
            )
    for assertion in gold.get("temperature_measurements", []):
        sample = sample_by_label.get(assertion["sample"])
        matching = [
            measurement
            for measurement in package.measurements
            if sample
            and measurement.sample_id == sample.sample_id
            and measurement.property_name == assertion["property"]
            and measurement.test_temperature_c == float(assertion["temperature_c"])
        ]
        actual = matching[0].raw_value if matching else None
        results.append(
            _gold_result(
                package,
                source,
                (
                    f"temperature:{assertion['sample']}:"
                    f"{assertion['property']}:{assertion['temperature_c']}"
                ),
                "temperature_measurement",
                sample.sample_id if sample else None,
                assertion["property"],
                assertion["value"],
                actual,
            )
        )
    for sample_label, expected_materials in gold.get("procedure_materials", {}).items():
        sample = sample_by_label.get(sample_label)
        actual_text = str(sample.normalized_variable_value) if sample else ""
        for material_name in expected_materials:
            results.append(
                _gold_result(
                    package,
                    source,
                    f"procedure:{sample_label}:{material_name}",
                    "procedure_branch_material",
                    sample.sample_id if sample else None,
                    "chain_extender",
                    True,
                    material_name in actual_text,
                )
            )
    if "table3_measurement_count" in gold:
        actual_count = sum(
            bool(
                measurement.evidence.table_id
                and measurement.evidence.table_id.endswith("TABLE-3")
            )
            for measurement in package.measurements
        )
        results.append(
            _gold_result(
                package,
                source,
                "table3-measurement-count",
                "measurement_count",
                None,
                "table3_measurement_count",
                gold["table3_measurement_count"],
                actual_count,
            )
        )
    if "figure4_duplicate_measurement_count" in gold:
        actual_count = sum(
            measurement.source_priority == "figure"
            and measurement.property_name in {"loop_tack", "holding_time", "peel_force_180"}
            for measurement in package.measurements
        )
        results.append(
            _gold_result(
                package,
                source,
                "figure4-duplicate-count",
                "duplicate_measurement_count",
                None,
                "figure4_duplicate_measurement_count",
                gold["figure4_duplicate_measurement_count"],
                actual_count,
            )
        )
    return results


def _measurement_value(
    package: DocumentPackage,
    sample: Any,
    property_name: str,
) -> Any:
    if sample is None:
        return None
    match = next(
        (
            measurement
            for measurement in package.measurements
            if measurement.sample_id == sample.sample_id
            and measurement.property_name == property_name
        ),
        None,
    )
    return match.raw_value if match else None


def _gold_result(
    package: DocumentPackage,
    source: str,
    assertion_id: str,
    assertion_type: str,
    entity_id: str | None,
    field_name: str,
    expected: Any,
    actual: Any,
) -> GoldValidation:
    passed = _values_equal(expected, actual)
    return GoldValidation(
        assertion_id=f"GOLD-{package.document.document_id}-{assertion_id}",
        document_id=package.document.document_id,
        assertion_type=assertion_type,
        entity_id=entity_id,
        field_name=field_name,
        expected_value=expected,
        actual_value=actual,
        passed=passed,
        source=source,
        message=None if passed else f"expected {expected!r}, got {actual!r}",
    )


def _values_equal(expected: Any, actual: Any) -> bool:
    categorical_aliases = {
        ("slight_gel", "slight"),
        ("slight", "slight_gel"),
    }
    if (
        isinstance(expected, str)
        and isinstance(actual, str)
        and (expected, actual) in categorical_aliases
    ):
        return True
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float, str)):
        try:
            return math.isclose(float(expected), float(actual), abs_tol=1e-9)
        except ValueError:
            return False
    return bool(expected == actual)


def _table_number(table_id: str) -> str:
    return table_id.rsplit("TABLE-", maxsplit=1)[-1]


def _looks_like_caption_number(cell: Any) -> bool:
    if cell.property_name in {
        "R_value",
        "DMPA_content",
        "BDO_content",
        "neutralization_degree",
        "KH550_content",
        "MMA_BA_ratio",
        "acrylate_content",
    }:
        return False
    raw = str(cell.cell_value_raw)
    return bool(
        re.fullmatch(r"(?:table|表)?\s*\d+\.\d+", raw, flags=re.IGNORECASE)
        and cell.sample_id is None
    )
