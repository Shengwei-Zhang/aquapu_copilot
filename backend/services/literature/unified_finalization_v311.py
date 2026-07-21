"""Small deterministic corrections that finalize the two v3.1 pilots."""

from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.services.literature.unified_semantic_v3 import (
    CHINESE_ID,
    ENGLISH_ID,
)

V311_SCHEMA_VERSION = "unified-literature-pilot-finalization-v3.1.1"
DUAL_SERIES_ID = f"SERIES-{CHINESE_ID}-DUAL"
FTIR_61_PEAKS = {1240.0, 840.0, 1130.0, 1184.0, 1090.0}


def finalize_package_v311(package: DocumentPackage) -> DocumentPackage:
    package.schema_version = V311_SCHEMA_VERSION
    if package.document.document_id == CHINESE_ID:
        _fix_ftir_figure_61(package)
        _normalize_standard_spacing(package)
    elif package.document.document_id == ENGLISH_ID:
        _fix_english_figure_5(package)
    return package


def _fix_ftir_figure_61(package: DocumentPackage) -> None:
    figure = next(
        item for item in package.figures if item.figure_number == "6.1"
    )
    for observation in package.characterization_observations:
        if observation.peak_position not in FTIR_61_PEAKS:
            continue
        observation.figure_id = figure.figure_id
        observation.evidence.figure_id = figure.figure_id
        observation.sample_group_id = DUAL_SERIES_ID
        observation.sample_or_curve_label = "curve d / composite-modified WPU"


def _fix_english_figure_5(package: DocumentPackage) -> None:
    figure = next(item for item in package.figures if item.figure_number == "5")
    table = next(item for item in package.tables if item.table_number == "3")
    figure.related_table_ids = list(
        dict.fromkeys([*figure.related_table_ids, table.table_id])
    )
    figure.validation_only = True
    figure.contains_unique_information = False
    figure.data_points = []


def _normalize_standard_spacing(package: DocumentPackage) -> None:
    safe = {
        "GB-T 2793-1995": "GB/T 2793-1995",
        "HG /T 2727-2010": "HG/T 2727-2010",
    }
    for method in package.test_methods:
        if method.standard_raw in safe:
            normalized = safe[str(method.standard_raw)]
            method.standard_normalized = normalized
            method.standard_canonical = normalized
            method.canonicalization_status = "formatting_normalized"
            method.canonicalization_notes = (
                "Separator and canonical spacing normalized only."
            )
        elif method.standard_raw == "GB/T 1049.3-2006":
            method.standard_normalized = "GB/T 1049.3-2006"
            method.standard_canonical = None
            method.canonicalization_status = "suspected_source_typo"
            method.human_review_required = True
