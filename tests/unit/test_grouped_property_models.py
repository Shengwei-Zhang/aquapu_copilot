"""Regression tests for evaluating a property model on unseen formulations."""

from typing import Any

import pytest

from backend.domain.modeling import TrainModelRequest
from backend.services.modeling_service import _evaluation_split, _validate_imported_cohort
from backend.services.property_features import data_version


def test_validation_folds_and_holdout_isolate_repeated_formulations() -> None:
    request = TrainModelRequest(target="dry_peel_n_15mm", data_source="file_import")
    records: list[dict[str, Any]] = [{"formulation_family": f"g{index % 7}"} for index in range(34)]
    train, test, folds = _evaluation_split(records, request)
    groups = [record["formulation_family"] for record in records]
    assert {groups[i] for i in train}.isdisjoint(groups[i] for i in test)
    assert sorted([*train, *test]) == list(range(len(records)))
    seen: list[int] = []
    for fit, validation in folds:
        fit_groups = {groups[train[i]] for i in fit}
        assert fit_groups.isdisjoint(groups[train[i]] for i in validation)
        seen.extend(validation)
    assert sorted(seen) == list(range(len(train)))


@pytest.mark.parametrize(
    ("column", "value"), [("test_standard", ""), ("substrate_pair", "PVC / PVC")]
)
def test_peel_cohort_has_known_comparable_test_conditions(column: str, value: str) -> None:
    record = {
        "experiment_id": "A",
        "formulation_family": "G1",
        "substrate_pair": "PET / PET",
        "test_standard": "internal method",
    }
    request = TrainModelRequest(target="dry_peel_n_15mm", data_source="file_import")
    with pytest.raises(ValueError, match=column):
        _validate_imported_cohort(
            [record, {**record, "experiment_id": "B", column: value}], request
        )


def test_imported_data_version_tracks_inputs_at_constant_target() -> None:
    record = {
        "experiment_id": "A",
        "formulation_family": "G",
        "test_standard": "internal method",
        "nco_oh_ratio": 1.2,
        "dry_peel_n_15mm": 10,
    }
    version = data_version([record], "dry_peel_n_15mm", imported_features=["nco_oh_ratio"])
    for correction in (
        {"formulation_family": "G2"},
        {"nco_oh_ratio": 1.4},
        {"test_standard": "revised"},
    ):
        corrected = [{**record, **correction}]
        assert (
            data_version(corrected, "dry_peel_n_15mm", imported_features=["nco_oh_ratio"])
            != version
        )
