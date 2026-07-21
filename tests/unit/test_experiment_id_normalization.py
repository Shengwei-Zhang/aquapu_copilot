"""Conservative source experiment identifier normalization."""

from backend.services.literature.experiment_extraction import normalize_experiment_id


def test_experiment_id_normalization_removes_presentation_variants() -> None:
    assert normalize_experiment_id(" WPU - 01 ") == "wpu01"
    assert normalize_experiment_id("Sample #WPU–01") == "wpu01"
    assert normalize_experiment_id("sample WPU—01") == "wpu01"
    assert normalize_experiment_id(None) is None
