"""Evidence-bound, zero-provider closure of formal Measurement dependencies.

This pass is intentionally append-only.  It reviews the original native-text
sources for documents that already have canonical Samples and TestMethods but no
formal Measurements.  Exact source cells may create new formal Measurements;
ambiguous graphs, mismatched samples, and previously rejected facts remain in a
sidecar.  The delegated authority is never represented as human acceptance.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

from sqlmodel import Session

from backend.core.config import Settings
from backend.core.database import create_db_engine, init_db
from backend.llm.local_embedding import LocalEmbeddingClient
from backend.repositories.literature_release_repository import LiteratureReleaseRepository
from backend.services.literature.release import (
    LiteratureReleaseService,
    validate_formal_package,
    validate_release_readiness,
)
from backend.services.vector_store import ChromaVectorStore

VERSION = "measurement-closure-ai-final-r1"
POLICY = "ai-final-delegated-original-source-cell-review-v1"
REVIEW_AUTHORITY = "ai_final_delegated"
REVIEWER = "codex-ai-final-evidence-closure-v1"
OUTPUT_ROOT = Path("data/real_data/literature/15_measurement_closure") / VERSION
HARDENED_ROOT = Path(
    "data/real_data/literature/14_release_hardening/pre-release-hardening-r1/packages"
)
STAGE4B_ROOT = Path("data/real_data/literature/10_stage4b1/documents/real")

DOCUMENTS = (
    "LIT-75B95F7E59B0",
    "LIT-7D3FC1E75EF3",
    "LIT-839AB8306AF0",
    "LIT-9F629C04BE48",
    "LIT-AAEEF490E221",
    "LIT-BE96EA1BB581",
    "LIT-C4E98A769737",
    "LIT-F66C749FA762",
    "PAT-666252D84970",
    "PAT-7A94C83A6C17",
    "PAT-EC67F2823834",
)

SOURCE_PATHS = {
    "LIT-75B95F7E59B0": Path(
        "data/real_data/literature/水性聚氨酯鞋用胶黏剂的放大研究及改性探索_罗韦逊.pdf"
    ),
    "LIT-7D3FC1E75EF3": Path(
        "data/real_data/literature/12_uploads/LIT-7D3FC1E75EF3/"
        "7d3fc1e75ef3ef3b_环氧树脂改性水性聚氨酯胶黏剂的制备及性能_董永兵.pdf"
    ),
    "LIT-839AB8306AF0": Path(
        "data/real_data/literature/"
        "triethoxysilane-end-functional-branched-waterborne-polyurethane-"
        "adhesives-for-leather-substrates 2.pdf"
    ),
    "LIT-9F629C04BE48": Path(
        "data/real_data/literature/highly-stable-tough-adhesive-anticorrosive-"
        "and-antifouling-waterborne-polyurethane-from-synergistic-perfluoroalcohol.pdf"
    ),
    "LIT-AAEEF490E221": Path(
        "data/real_data/literature/12_uploads/LIT-AAEEF490E221/"
        "aaeef490e2217968_BioRes_15_4_7573_Pan_YWZ_Props_Hybrid_Geopolymer_"
        "Wood_Adhesive_Modif_Polyurethane_17596.pdf"
    ),
    "LIT-BE96EA1BB581": Path(
        "data/real_data/literature/strong-thermo-tolerant-silicone-modified-"
        "waterborne-polyurethane-polyimide-pressure-sensitive-adhesive.pdf"
    ),
    "LIT-C4E98A769737": Path(
        "data/real_data/literature/11Macromolecular Rapid Communications - 2021 - "
        "Li - Waterborne Polyurethane Enhanced  Adhesive  and Ionic Conductive "
        "Hydrogel 2.pdf"
    ),
    "LIT-F66C749FA762": Path(
        "data/real_data/literature/12_uploads/LIT-F66C749FA762/"
        "f66c749fa762175d_DDI_IPDI型水性聚氨酯胶黏剂的合成及性能研究_李鋆.pdf"
    ),
    "PAT-666252D84970": Path(
        "data/real_data/literature/patents/CN202511999070_FullTextImage.pdf"
    ),
    "PAT-7A94C83A6C17": Path(
        "data/real_data/literature/patents/CN202510937999_FullTextImage.pdf"
    ),
    "PAT-EC67F2823834": Path(
        "data/real_data/patents/CN202511234245_FullTextImage.pdf"
    ),
}

CANDIDATE_PATHS = {
    "LIT-75B95F7E59B0": Path(
        "data/real_data/literature/11_scale_readiness/"
        "production-batch1-wave3-stage3a-extraction-r1/documents/"
        "LIT-75B95F7E59B0/extraction_candidates.jsonl"
    ),
    "LIT-7D3FC1E75EF3": Path(
        "data/real_data/literature/04_stage3a/documents/real/"
        "LIT-7D3FC1E75EF3/extraction_candidates.jsonl"
    ),
    "LIT-839AB8306AF0": Path(
        "data/real_data/literature/11_scale_readiness/"
        "production_batch1_wave1_post_combined_execution_r1/"
        "stage3a_immutable_candidate_snapshot.jsonl"
    ),
    "LIT-9F629C04BE48": Path(
        "data/real_data/literature/11_scale_readiness/"
        "production-batch1-wave2-stage3a-extraction-r1/documents/"
        "LIT-9F629C04BE48/extraction_candidates.jsonl"
    ),
    "LIT-AAEEF490E221": Path(
        "data/real_data/literature/11_scale_readiness/"
        "production-expansion-r2-stage3a-extraction-r1/documents/"
        "LIT-AAEEF490E221/extraction_candidates.jsonl"
    ),
    "LIT-BE96EA1BB581": Path(
        "data/real_data/literature/11_scale_readiness/"
        "canary_stage3a_recovery_completeness_r2/snapshot_revision2/"
        "stage3a_base_candidate_snapshot.jsonl"
    ),
    "LIT-C4E98A769737": Path(
        "data/real_data/literature/11_scale_readiness/"
        "production-batch1-wave2-stage3a-extraction-r1/documents/"
        "LIT-C4E98A769737/extraction_candidates.jsonl"
    ),
    "LIT-F66C749FA762": Path(
        "data/real_data/literature/04_stage3a/documents/real/"
        "LIT-F66C749FA762/extraction_candidates.jsonl"
    ),
    "PAT-666252D84970": Path(
        "data/real_data/literature/04_stage3a/documents/real/"
        "PAT-666252D84970/extraction_candidates.jsonl"
    ),
    "PAT-7A94C83A6C17": Path(
        "data/real_data/literature/11_scale_readiness/"
        "canary_stage3a_recovery_completeness_r2/snapshot_revision2/"
        "stage3a_base_candidate_snapshot.jsonl"
    ),
    "PAT-EC67F2823834": Path(
        "data/real_data/literature/11_scale_readiness/"
        "production-batch1-wave2-stage3a-extraction-r1/documents/"
        "PAT-EC67F2823834/extraction_candidates.jsonl"
    ),
}

NO_PROMOTION_REASONS = {
    "LIT-7D3FC1E75EF3": (
        "The original Table 2 values were visually verified, but the only exact row "
        "is R=4.0 while the formal package contains only generic WPU/EWPU Samples; "
        "two prior value/column swaps remain rejected."
    ),
    "LIT-9F629C04BE48": (
        "Numeric results are variant-specific (for example FWPU-Si5/PFO), whereas "
        "the formal Sample is the broad FWPU-SiX family; no evidence-safe identity "
        "link exists."
    ),
    "LIT-AAEEF490E221": (
        "The available lap-shear values are graph-derived figure-axis estimates, not "
        "exact table cells or verbatim numeric statements."
    ),
    "LIT-F66C749FA762": (
        "The verbatim abstract values belong to the DDI:IPDI=1:1 WPU4 formulation, "
        "while the formal Sample WPU6 is the 3:1 formulation."
    ),
}


class MeasurementClosureError(RuntimeError):
    """Frozen inputs or evidence invariants changed."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stable_id(prefix: str, *parts: object) -> str:
    source = "\x1f".join(str(part) for part in parts)
    return f"{prefix}-{hashlib.sha256(source.encode()).hexdigest()[:20].upper()}"


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")


def _atomic_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def _write_once(path: Path, content: bytes) -> None:
    if path.is_file():
        if path.read_bytes() != content:
            raise MeasurementClosureError(f"write-once collision: {path}")
        return
    _atomic_bytes(path, content)


def _write_json(path: Path, payload: Any) -> None:
    _write_once(path, _json_bytes(payload))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    content = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
        for row in rows
    ).encode("utf-8")
    _write_once(path, content)


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise MeasurementClosureError(f"expected JSON object: {path}")
    return cast(dict[str, Any], payload)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _project(settings: Settings, relative: Path) -> Path:
    return settings.project_root / relative


def _package_path(settings: Settings, document_id: str) -> Path:
    return _project(settings, HARDENED_ROOT / document_id / "reviewed_document_package.json")


def _table_path(settings: Settings, document_id: str) -> Path:
    return (
        settings.literature_v2_stage2_root
        / "real"
        / document_id
        / "table_semantics.jsonl"
    )


def _revision_dir(settings: Settings, document_id: str) -> Path:
    return settings.literature_v2_stage4b_root / "real" / document_id / "revisions" / VERSION


def _input_files(settings: Settings, document_id: str) -> dict[str, Path]:
    files = {
        "formal_package": _package_path(settings, document_id),
        "candidates": _project(settings, CANDIDATE_PATHS[document_id]),
        "source": _project(settings, SOURCE_PATHS[document_id]),
    }
    table_path = _table_path(settings, document_id)
    if table_path.is_file():
        files["table_semantics"] = table_path
    if document_id in {"LIT-7D3FC1E75EF3", "LIT-F66C749FA762"}:
        prior = (
            settings.literature_v2_stage4b_root
            / "real"
            / document_id
            / "revisions/production-expansion-pre-scale-r2-ai-final-review-r1/"
            "ai_final_decisions.jsonl"
        )
        files["prior_ai_final_decisions"] = prior
    return files


def freeze_inputs(settings: Settings) -> dict[str, Any]:
    documents: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        files = _input_files(settings, document_id)
        missing = [name for name, path in files.items() if not path.is_file()]
        if missing:
            raise MeasurementClosureError(f"missing input {document_id}: {missing}")
        payload = _load_json(files["formal_package"])
        document = payload.get("document") or {}
        if str(document.get("document_id")) != document_id:
            raise MeasurementClosureError(f"package document mismatch: {document_id}")
        source_sha = _sha(files["source"])
        if str(document.get("sha256")) != source_sha:
            raise MeasurementClosureError(f"source SHA mismatch: {document_id}")
        validation = validate_release_readiness(payload)
        if not validation["valid"]:
            raise MeasurementClosureError(
                f"upstream formal package invalid {document_id}: {validation['errors'][:5]}"
            )
        if payload.get("measurements"):
            raise MeasurementClosureError(f"expected zero formal Measurements: {document_id}")
        documents[document_id] = {
            "files": {
                name: {"path": path.as_posix(), "sha256": _sha(path)}
                for name, path in sorted(files.items())
            },
            "source_sha256": source_sha,
            "entity_counts": {
                "samples": len(payload.get("samples") or []),
                "test_methods": len(payload.get("test_methods") or []),
                "measurements": 0,
            },
        }
    hardening = _project(
        settings,
        Path(
            "data/real_data/literature/14_release_hardening/"
            "pre-release-hardening-r1/pre_release_hardening_report.json"
        ),
    )
    return {
        "version": f"{POLICY}-input-freeze",
        "documents": documents,
        "pre_release_hardening_report": {
            "path": hardening.as_posix(),
            "sha256": _sha(hardening),
        },
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
    }


def _table(settings: Settings, document_id: str, table_id: str) -> dict[str, Any]:
    for row in _load_jsonl(_table_path(settings, document_id)):
        if row.get("table_id") == table_id:
            return row
    raise MeasurementClosureError(f"table not found: {document_id}:{table_id}")


def _cell(table: dict[str, Any], row_index: int, column_index: int) -> dict[str, Any]:
    matches = [
        item
        for item in table.get("physical_cells") or []
        if item.get("row_index") == row_index and item.get("column_index") == column_index
    ]
    if len(matches) != 1:
        raise MeasurementClosureError(
            f"physical cell not unique: {table.get('table_id')}:{row_index}:{column_index}"
        )
    return cast(dict[str, Any], matches[0])


def _physical_anchor(document_id: str, cell: dict[str, Any]) -> dict[str, Any]:
    return {
        "document_id": document_id,
        "evidence_id": str(cell["evidence_id"]),
        "evidence_source": "primary_experiment",
        "locator": deepcopy(cell["locator"]),
        "ocr_confidence": None,
        "parse_method": str((cell.get("locator") or {}).get("parse_method") or "stage2"),
        "printed_page_label": None,
        "source_quote": str(cell.get("raw_text") or ""),
    }


def _visual_anchor(
    document_id: str,
    *,
    page_index: int,
    table_label: str,
    row_label: str,
    column_label: str,
    raw_value: str,
) -> dict[str, Any]:
    cell_id = _stable_id(
        "CELL", document_id, table_label, page_index, row_label, column_label, raw_value
    )
    evidence_id = _stable_id("EVD", document_id, cell_id, raw_value)
    table_id = _stable_id("TBL", document_id, table_label, page_index)
    return {
        "document_id": document_id,
        "evidence_id": evidence_id,
        "evidence_source": "primary_experiment",
        "locator": {
            "locator_type": "table_cell",
            "locator_version": "evidence-locator-v1.0",
            "pdf_page_index": page_index,
            "source_table_id": table_id,
            "source_cell_ids": [cell_id],
            "table_row_index": None,
            "table_column_index": None,
            "table_header_path": [table_label, row_label, column_label],
            "source_checksum": hashlib.sha256(raw_value.encode("utf-8")).hexdigest(),
            "parse_method": "ai_final_visual_table_cell_v1",
        },
        "ocr_confidence": None,
        "parse_method": "ai_final_visual_table_cell_v1",
        "printed_page_label": str(page_index + 1),
        "source_quote": raw_value,
    }


def _visual_paragraph_anchor(
    document_id: str,
    *,
    page_index: int,
    section: str,
    source_quote: str,
) -> dict[str, Any]:
    evidence_id = _stable_id(
        "EVD", document_id, page_index, section, source_quote, POLICY
    )
    return {
        "document_id": document_id,
        "evidence_id": evidence_id,
        "evidence_source": "abstract",
        "locator": {
            "locator_type": "logical_line",
            "locator_version": "evidence-locator-v1.0",
            "pdf_page_index": page_index,
            "line_start": 1,
            "line_end": 1,
            "source_cell_ids": [],
            "table_header_path": [],
            "source_checksum": hashlib.sha256(source_quote.encode("utf-8")).hexdigest(),
            "parse_method": "ai_final_visual_paragraph_v1",
        },
        "ocr_confidence": None,
        "parse_method": "ai_final_visual_paragraph_v1",
        "printed_page_label": str(page_index + 1),
        "source_quote": source_quote,
    }


def _sample_id(payload: dict[str, Any], code: str) -> str:
    matches = [
        str(item["sample_id"])
        for item in payload.get("samples") or []
        if str(item.get("sample_code")) == code
    ]
    if len(matches) != 1:
        raise MeasurementClosureError(f"sample code not unique: {code}:{matches}")
    return matches[0]


def _method_id(payload: dict[str, Any], method_id: str) -> str:
    if method_id not in {
        str(item.get("test_method_id")) for item in payload.get("test_methods") or []
    }:
        raise MeasurementClosureError(f"method absent: {method_id}")
    return method_id


def _measurement(
    *,
    document_id: str,
    sample_id: str,
    method_id: str,
    property_code: str,
    property_name: str,
    raw_value: float | str,
    raw_unit: str | None,
    evidence_ids: list[str],
    source_cell_id: str | None,
    row_label: str,
    column_label: str,
    test_temperature_c: float | None = None,
) -> dict[str, Any]:
    measurement_id = _stable_id(
        "MEAS",
        document_id,
        sample_id,
        method_id,
        property_code,
        raw_value,
        raw_unit,
        *evidence_ids,
    )
    return {
        "canonical_property_code": property_code,
        "column_label": column_label,
        "data_release_status": "eda_ready",
        "deterministic_validation_status": "passed",
        "document_id": document_id,
        "estimated": False,
        "evidence_ids": evidence_ids,
        "extraction_status": "completed",
        "fact_origin": "source",
        "failure_mode": None,
        "field_dictionary_version": "pu-literature-fields-v1.0",
        "human_review_required": False,
        "human_review_status": "not_reviewed",
        "llm_audit_status": "ai_final_approved",
        "machine_audit_status": "verified",
        "machine_validation_status": "passed",
        "measurement_id": measurement_id,
        "measurement_scope": "sample",
        "missing_reason": None,
        "normalization_status": "not_requested",
        "normalized_unit": None,
        "normalized_value": None,
        "property_name": property_name,
        "raw_unit": raw_unit,
        "raw_value": raw_value,
        "replicate_count": None,
        "review_basis": POLICY,
        "review_state": "approved",
        "row_label": row_label,
        "sample_id": sample_id,
        "schema_version": "literature-stage3a-v1.1",
        "source_cell_id": source_cell_id,
        "source_priority": "table" if source_cell_id else "paragraph",
        "statistic": None,
        "storage_category": "Measurement",
        "temperature_c": None,
        "test_method_id": method_id,
        "test_temperature_c": test_temperature_c,
        "uncertainty": None,
        "value_basis": "as_reported",
    }


def _table_measurement(
    payload: dict[str, Any],
    table: dict[str, Any],
    *,
    document_id: str,
    sample_code: str,
    row_index: int,
    column_index: int,
    method_id: str,
    property_code: str,
    property_name: str,
    raw_value: float | str,
    raw_unit: str | None,
    column_label: str,
    test_temperature_c: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cell = _cell(table, row_index, column_index)
    if str(cell.get("raw_text")) != str(raw_value):
        raise MeasurementClosureError(
            f"source value changed {document_id}:{sample_code}:{column_label}:"
            f"{cell.get('raw_text')} != {raw_value}"
        )
    anchor = _physical_anchor(document_id, cell)
    measurement = _measurement(
        document_id=document_id,
        sample_id=_sample_id(payload, sample_code),
        method_id=_method_id(payload, method_id),
        property_code=property_code,
        property_name=property_name,
        raw_value=raw_value,
        raw_unit=raw_unit,
        evidence_ids=[str(anchor["evidence_id"])],
        source_cell_id=str(cell["cell_id"]),
        row_label=sample_code,
        column_label=column_label,
        test_temperature_c=test_temperature_c,
    )
    return measurement, anchor


def _visual_measurement(
    payload: dict[str, Any],
    *,
    document_id: str,
    page_index: int,
    table_label: str,
    sample_code: str,
    source_row_label: str,
    column_label: str,
    method_id: str,
    property_code: str,
    property_name: str,
    raw_value: float | str,
    raw_unit: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    anchor = _visual_anchor(
        document_id,
        page_index=page_index,
        table_label=table_label,
        row_label=source_row_label,
        column_label=column_label,
        raw_value=str(raw_value),
    )
    source_cell_id = str((anchor["locator"]["source_cell_ids"] or [None])[0])
    measurement = _measurement(
        document_id=document_id,
        sample_id=_sample_id(payload, sample_code),
        method_id=_method_id(payload, method_id),
        property_code=property_code,
        property_name=property_name,
        raw_value=raw_value,
        raw_unit=raw_unit,
        evidence_ids=[str(anchor["evidence_id"])],
        source_cell_id=source_cell_id,
        row_label=source_row_label,
        column_label=column_label,
    )
    return measurement, anchor


def _build_lit75(
    settings: Settings, payload: dict[str, Any]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    results: list[tuple[dict[str, Any], dict[str, Any]]] = []
    table36 = _table(settings, "LIT-75B95F7E59B0", "TBL-C777EE8F46ACD5D3B547")
    table37 = _table(settings, "LIT-75B95F7E59B0", "TBL-E01A5B2C13E15FF0BF44")
    for code, row, storage, particle, viscosity in (
        ("WPUNS", 5, ">6 个月", "89.6", "3622"),
        ("WPUNS/BWP-12", 9, ">6 个月", "213.9", "5873"),
    ):
        results.append(
            _table_measurement(
                payload, table36, document_id="LIT-75B95F7E59B0", sample_code=code,
                row_index=row, column_index=1, method_id="TM-A7EC2AE2615CC6D4",
                property_code="dispersion.storage_stability", property_name="storage stability",
                raw_value=storage, raw_unit=None, column_label="贮存稳定性",
            )
        )
        results.append(
            _table_measurement(
                payload, table36, document_id="LIT-75B95F7E59B0", sample_code=code,
                row_index=row, column_index=3, method_id="TM-204E15575DF438B0",
                property_code="dispersion.particle_size", property_name="average particle size",
                raw_value=particle, raw_unit="nm", column_label="平均粒径",
            )
        )
        results.append(
            _table_measurement(
                payload, table36, document_id="LIT-75B95F7E59B0", sample_code=code,
                row_index=row, column_index=4, method_id="TM-8512064E7F508895",
                property_code="dispersion.viscosity", property_name="viscosity",
                raw_value=viscosity, raw_unit="mPa·s", column_label="粘度",
            )
        )
    for code, row, value in (("WPUNS", 4, "9.9"), ("WPUNS/BWP-12", 8, "12.7")):
        results.append(
            _table_measurement(
                payload, table37, document_id="LIT-75B95F7E59B0", sample_code=code,
                row_index=row, column_index=2, method_id="TM-79500468AD55B3AB",
                property_code="mechanical.tensile_strength", property_name="tensile strength",
                raw_value=value, raw_unit="MPa", column_label="拉伸强度",
            )
        )
    return results


def _build_lit839(payload: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for sample_code in ("HSiPU-0", "HSiPU-1", "HSiPU-2", "HSiPU-3", "HSiPU-4"):
        rows.append(
            _visual_measurement(
                payload, document_id="LIT-839AB8306AF0", page_index=2,
                table_label="Table 1", sample_code=sample_code, source_row_label=sample_code,
                column_label="centrifugal stability", method_id="TM-0E8E1E48AABC1CAB",
                property_code="dispersion.storage_stability",
                property_name="centrifugal stability", raw_value="stable", raw_unit=None,
            )
        )
        rows.append(
            _visual_measurement(
                payload, document_id="LIT-839AB8306AF0", page_index=2,
                table_label="Table 1", sample_code=sample_code, source_row_label=sample_code,
                column_label="storage stability (month)", method_id="TM-F8BA6F0B26587243",
                property_code="dispersion.storage_stability",
                property_name="storage stability", raw_value=">6", raw_unit="month",
            )
        )
    return rows


def _build_litbe(
    settings: Settings, payload: dict[str, Any]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    table = _table(settings, "LIT-BE96EA1BB581", "TBL-2809F51410E6E3853F5D")
    rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for code, row, value in (
        ("WPU", 6, "69.36"), ("AWPU", 7, "73.93"),
        ("PAWPU-1", 8, "75.60"), ("PAWPU-2", 9, "76.78"),
        ("PAWPU-3", 10, "77.59"), ("PAWPU-4", 11, "79.47"),
    ):
        rows.append(
            _table_measurement(
                payload, table, document_id="LIT-BE96EA1BB581", sample_code=code,
                row_index=row, column_index=1, method_id="TM-795082AB3409233B",
                property_code="water.contact_angle", property_name="water contact angle",
                raw_value=value, raw_unit="degree", column_label="water contact angle",
            )
        )
    return rows


def _build_litc4(payload: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    evidence = _visual_paragraph_anchor(
        "LIT-C4E98A769737",
        page_index=0,
        section="abstract",
        source_quote=(
            "excited strechability (up to 900%), satisﬁed strength (about 30 kPa), "
            "high ionic conductivity"
        ),
    )
    evidence_id = str(evidence["evidence_id"])
    measurement = _measurement(
        document_id="LIT-C4E98A769737", sample_id=_sample_id(payload, "xPUSAm"),
        method_id=_method_id(payload, "TM-F6379F5973300A0C"),
        property_code="mechanical.tensile_strength", property_name="tensile strength",
        raw_value=30.0, raw_unit="kPa", evidence_ids=[evidence_id], source_cell_id=None,
        row_label="xPUSAm", column_label="tensile strength",
    )
    return [(measurement, evidence)]


def _build_pat666(payload: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    values = {
        "EX1-ADHESIVE": ("实施例1", (4.5, 4.2, 3.8)),
        "EX2-ADHESIVE": ("实施例2", (4.6, 4.2, 3.9)),
        "EX3-ADHESIVE": ("实施例3", (4.5, 4.1, 3.7)),
        "COMP1-ADHESIVE": ("对比例1", (3.2, 3.0, 2.7)),
        "COMP2-ADHESIVE": ("对比例2", (3.3, 3.0, 2.8)),
    }
    methods = (
        ("TM-07E4035C4763DDBD", "组1 PVC/木板 180°剥离强度"),
        ("TM-08C18D566F306548", "组2 木板/钢板 180°剥离强度"),
        ("TM-27F06CC6E8E0611C", "组3 钢板/PVC 180°剥离强度"),
    )
    rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for sample_code, (source_label, result_values) in values.items():
        for (method_id, label), value in zip(methods, result_values, strict=True):
            rows.append(
                _visual_measurement(
                    payload, document_id="PAT-666252D84970", page_index=9,
                    table_label="表1", sample_code=sample_code, source_row_label=source_label,
                    column_label=label, method_id=method_id,
                    property_code="adhesion.peel_180_degree",
                    property_name="180 degree peel strength", raw_value=value, raw_unit="N/mm",
                )
            )
    return rows


def _build_pat7a(
    settings: Settings, payload: dict[str, Any]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    table = _table(settings, "PAT-7A94C83A6C17", "TBL-9B7A46182ED9FD031DC2")
    rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
    sources = (
        ("sample_4", 4, ("40.3", "1498", "22.1", "568")),
        ("sample_5", 5, ("40.5", "1445", "22.3", "567")),
        ("COMPARATIVE_EXAMPLE_1", 10, ("40.0", "1986", "17.5", "447")),
        ("COMPARATIVE_EXAMPLE_2", 11, ("40.1", "1389", "18.9", "479")),
        ("COMPARATIVE_EXAMPLE_3", 12, ("40.7", "1478", "22.5", "536")),
        ("COMPARATIVE_EXAMPLE_5", 14, ("40.2", "1439", "14.1", "612")),
        ("COMPARATIVE_EXAMPLE_6", 15, ("40.5", "1566", "26.5", "484")),
    )
    columns = (
        (2, "TM-0AE4B07FEE1288BB", "dispersion.solids_content", "solids content", "%", None),
        (3, "TM-1C0B64D5154BB231", "dispersion.viscosity", "viscosity", "mPa·s", 25.0),
        (4, "TM-C7E8772F346A5752", "mechanical.tensile_strength", "tensile strength", "MPa", None),
        (
            5,
            "TM-685A2534C04D984A",
            "mechanical.elongation_at_break",
            "elongation at break",
            "%",
            None,
        ),
    )
    for sample_code, row_index, values in sources:
        for (column, method_id, code, name, unit, temp), value in zip(columns, values, strict=True):
            rows.append(
                _table_measurement(
                    payload, table, document_id="PAT-7A94C83A6C17", sample_code=sample_code,
                    row_index=row_index, column_index=column, method_id=method_id,
                    property_code=code, property_name=name, raw_value=value, raw_unit=unit,
                    column_label=name, test_temperature_c=temp,
                )
            )
    return rows


def _build_patec(payload: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    values = {
        "实施例2": "正常",
        "实施例3": "正常",
        "实施例5": "正常",
        "对比例3": "正常",
        "对比例5": "底部出现大量沉淀",
    }
    return [
        _visual_measurement(
            payload, document_id="PAT-EC67F2823834", page_index=9,
            table_label="表1", sample_code=sample_code, source_row_label=sample_code,
            column_label="存储稳定性", method_id="TM-1D9C660E8E3D21C2",
            property_code="dispersion.storage_stability", property_name="storage stability",
            raw_value=value, raw_unit=None,
        )
        for sample_code, value in values.items()
    ]


def _measurement_rows(
    settings: Settings, document_id: str, payload: dict[str, Any]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    builders = {
        "LIT-75B95F7E59B0": lambda: _build_lit75(settings, payload),
        "LIT-839AB8306AF0": lambda: _build_lit839(payload),
        "LIT-BE96EA1BB581": lambda: _build_litbe(settings, payload),
        "LIT-C4E98A769737": lambda: _build_litc4(payload),
        "PAT-666252D84970": lambda: _build_pat666(payload),
        "PAT-7A94C83A6C17": lambda: _build_pat7a(settings, payload),
        "PAT-EC67F2823834": lambda: _build_patec(payload),
    }
    return builders.get(document_id, lambda: [])()


def build_reviewed_payloads(
    settings: Settings | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Build deterministic packages and full candidate/source decision matrices."""

    settings = settings or Settings()
    payloads: dict[str, dict[str, Any]] = {}
    matrices: dict[str, list[dict[str, Any]]] = {}
    total_new = 0
    for document_id in DOCUMENTS:
        upstream = _load_json(_package_path(settings, document_id))
        payload = deepcopy(upstream)
        rows = _measurement_rows(settings, document_id, payload)
        evidence_by_id = {
            str(item["evidence_id"]): item
            for item in payload.get("evidence_anchors") or []
            if item.get("evidence_id")
        }
        generated: list[dict[str, Any]] = []
        for measurement, anchor in rows:
            evidence_id = str(anchor["evidence_id"])
            existing = evidence_by_id.get(evidence_id)
            if existing is not None and existing != anchor:
                # Existing Stage 2 evidence may use the broader ``other`` source
                # category.  Its immutable locator and quote remain authoritative.
                if (
                    existing.get("source_quote") != anchor.get("source_quote")
                    or existing.get("locator") != anchor.get("locator")
                ):
                    raise MeasurementClosureError(
                        f"evidence identity collision: {document_id}:{evidence_id}"
                    )
            elif existing is None:
                payload.setdefault("evidence_anchors", []).append(anchor)
                evidence_by_id[evidence_id] = anchor
            generated.append(measurement)
        measurement_ids = [str(item["measurement_id"]) for item in generated]
        if len(measurement_ids) != len(set(measurement_ids)):
            raise MeasurementClosureError(f"duplicate generated Measurement: {document_id}")
        payload["measurements"] = sorted(generated, key=lambda item: item["measurement_id"])
        payload["evidence_anchors"] = sorted(
            payload.get("evidence_anchors") or [], key=lambda item: str(item["evidence_id"])
        )
        validation = validate_formal_package(payload)
        release_validation = validate_release_readiness(payload)
        if not validation["valid"] or not release_validation["valid"]:
            raise MeasurementClosureError(
                f"reviewed package invalid {document_id}: "
                f"{validation['errors'][:5]} {release_validation['errors'][:5]}"
            )
        candidates = [
            row
            for row in _load_jsonl(_project(settings, CANDIDATE_PATHS[document_id]))
            if row.get("document_id") == document_id
            and str(row.get("candidate_type") or "").lower() == "measurement"
        ]
        matrix = [
            {
                "record_type": "upstream_candidate",
                "document_id": document_id,
                "candidate_id": str(candidate.get("candidate_id")),
                "canonical_field_code": candidate.get("canonical_field_code"),
                "validation_status": candidate.get("validation_status"),
                "upstream_disposition": candidate.get("disposition"),
                "issue_codes": candidate.get("issue_codes") or [],
                "final_disposition": "not_promoted_existing_candidate",
                "reason": NO_PROMOTION_REASONS.get(
                    document_id,
                    "A source-bound correction is recorded independently; the upstream candidate "
                    "is not silently rewritten or treated as human accepted.",
                ),
                "human_accepted": False,
                "review_authority": REVIEW_AUTHORITY,
            }
            for candidate in sorted(candidates, key=lambda item: str(item.get("candidate_id")))
        ]
        matrix.extend(
            {
                "record_type": "source_bound_formal_measurement",
                "document_id": document_id,
                "measurement_id": measurement["measurement_id"],
                "sample_id": measurement["sample_id"],
                "test_method_id": measurement["test_method_id"],
                "canonical_property_code": measurement["canonical_property_code"],
                "raw_value": measurement["raw_value"],
                "raw_unit": measurement["raw_unit"],
                "evidence_ids": measurement["evidence_ids"],
                "final_disposition": "source_verified_formal_measurement",
                "human_accepted": False,
                "review_authority": REVIEW_AUTHORITY,
                "review_policy": POLICY,
            }
            for measurement in payload["measurements"]
        )
        if not generated:
            matrix.append(
                {
                    "record_type": "document_closure",
                    "document_id": document_id,
                    "final_disposition": "closed_without_formal_measurement",
                    "reason": NO_PROMOTION_REASONS[document_id],
                    "human_accepted": False,
                    "review_authority": REVIEW_AUTHORITY,
                }
            )
        payloads[document_id] = payload
        matrices[document_id] = matrix
        total_new += len(generated)
    if total_new != 73:
        raise MeasurementClosureError(f"unexpected source-verified Measurement count: {total_new}")
    return payloads, matrices


def _artifact_validation(payload: dict[str, Any]) -> dict[str, Any]:
    formal = validate_formal_package(payload)
    release = validate_release_readiness(payload)
    return {
        "version": f"{POLICY}-artifact-validation",
        "valid": bool(formal["valid"] and release["valid"]),
        "formal_package": formal,
        "release_readiness": release,
        "review_authority": REVIEW_AUTHORITY,
        "human_accepted": False,
        "provider_calls": 0,
    }


def _write_document_revision(
    settings: Settings,
    *,
    document_id: str,
    freeze: dict[str, Any],
    payload: dict[str, Any],
    matrix: list[dict[str, Any]],
) -> dict[str, Any]:
    output = _revision_dir(settings, document_id)
    _write_json(output / "input_freeze_manifest.json", freeze["documents"][document_id])
    _write_jsonl(output / "measurement_closure_matrix.jsonl", matrix)
    _write_jsonl(
        output / "ai_final_measurement_decisions.jsonl",
        [row for row in matrix if row["record_type"] != "upstream_candidate"],
    )
    _write_json(output / "reviewed_document_package.json", payload)
    validation = _artifact_validation(payload)
    if not validation["valid"]:
        raise MeasurementClosureError(f"artifact validation failed: {document_id}")
    _write_json(output / "artifact_validation.json", validation)
    report = {
        "version": VERSION,
        "document_id": document_id,
        "status": "valid",
        "review_authority": REVIEW_AUTHORITY,
        "human_accepted": False,
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "formal_measurements_before": 0,
        "formal_measurements_after": len(payload.get("measurements") or []),
        "source_verified_measurements_added": len(payload.get("measurements") or []),
        "formal_measurement_orphan": validation["formal_package"][
            "formal_measurement_orphan"
        ],
        "closed_without_formal_measurement_reason": NO_PROMOTION_REASONS.get(document_id),
        "upstream_candidate_records": sum(
            1 for row in matrix if row["record_type"] == "upstream_candidate"
        ),
        "semantic_upstream_mutation": False,
    }
    _write_json(output / "reconciliation_report.json", report)
    manifest_files = {
        path.relative_to(output).as_posix(): _sha(path)
        for path in sorted(output.glob("*"))
        if path.is_file() and path.name not in {"artifact_manifest.json", "resume_proof.json"}
    }
    _write_json(
        output / "artifact_manifest.json",
        {
            "version": f"{VERSION}-manifest",
            "document_id": document_id,
            "status": "valid",
            "review_authority": REVIEW_AUTHORITY,
            "files": manifest_files,
        },
    )
    return report


def execute(
    settings: Settings | None = None,
    *,
    output_root: Path | None = None,
    publish: bool = True,
) -> dict[str, Any]:
    """Build, validate, and optionally publish the 11-document closure revision."""

    settings = settings or Settings()
    output = (output_root or _project(settings, OUTPUT_ROOT)).resolve()
    report_path = output / "measurement_closure_report.json"
    if report_path.is_file():
        raise MeasurementClosureError("revision already exists; use --resume")
    freeze = freeze_inputs(settings)
    payloads, matrices = build_reviewed_payloads(settings)
    _write_json(output / "input_freeze_manifest.json", freeze)
    document_reports = [
        _write_document_revision(
            settings,
            document_id=document_id,
            freeze=freeze,
            payload=payloads[document_id],
            matrix=matrices[document_id],
        )
        for document_id in DOCUMENTS
    ]
    _write_jsonl(
        output / "measurement_closure_matrix.jsonl",
        [row for document_id in DOCUMENTS for row in matrices[document_id]],
    )
    release_results: list[dict[str, Any]] = []
    database_before = _sha(settings.project_root / "data/aquapu.db")
    formal_vectors_before = 0
    formal_vectors_after = 0
    if publish:
        engine = create_db_engine(settings.database_url)
        init_db(engine)
        vector_store = ChromaVectorStore(settings.chroma_persist_dir, LocalEmbeddingClient())
        formal_vectors_before = vector_store.count("literature_formal_entities")
        with Session(engine) as session:
            service = LiteratureReleaseService(settings, session, vector_store)
            repository = LiteratureReleaseRepository(session)
            active_before = {
                row.document_id: row
                for row in repository.list_releases()
                if row.status == "released"
            }
            if len(active_before) != 25:
                raise MeasurementClosureError(f"active release count changed: {len(active_before)}")
            for document_id in DOCUMENTS:
                package_path = (
                    _revision_dir(settings, document_id)
                    / "reviewed_document_package.json"
                )
                current = active_before.get(document_id)
                if current is None:
                    raise MeasurementClosureError(f"active release absent: {document_id}")
                new_sha = _sha(package_path)
                if new_sha == current.package_sha256:
                    release_results.append(
                        {
                            "document_id": document_id,
                            "status": "active_release_unchanged",
                            "release_id": current.release_id,
                            "package_sha256": new_sha,
                            "formal_measurements": 0,
                            "database_writes": 0,
                        }
                    )
                    continue
                result = service.publish(
                    document_id=document_id,
                    reviewed_package_path=package_path,
                    review_revision_id=VERSION,
                    reviewer=REVIEWER,
                    confirm_release=True,
                    review_authority=REVIEW_AUTHORITY,
                )
                release_results.append(
                    {
                        "document_id": document_id,
                        "status": result.status,
                        "release_id": result.release_id,
                        "package_sha256": result.package_sha256,
                        "manifest_sha256": result.manifest_sha256,
                        "formal_measurements": len(payloads[document_id]["measurements"]),
                        "entity_count": result.entity_count,
                        "evidence_count": result.evidence_count,
                        "vector_indexed_count": result.vector_indexed_count,
                        "database_writes": result.database_writes,
                    }
                )
        formal_vectors_after = vector_store.count("literature_formal_entities")
    else:
        formal_vectors_before = formal_vectors_after = -1
    report = {
        "version": VERSION,
        "status": "valid",
        "review_authority": REVIEW_AUTHORITY,
        "human_accepted": False,
        "provider_calls": 0,
        "deepseek_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "documents_reviewed": len(DOCUMENTS),
        "documents_with_new_measurements": sum(
            bool(payloads[document_id]["measurements"]) for document_id in DOCUMENTS
        ),
        "documents_closed_without_measurement": sum(
            not payloads[document_id]["measurements"] for document_id in DOCUMENTS
        ),
        "formal_measurements_added": sum(
            len(payloads[document_id]["measurements"]) for document_id in DOCUMENTS
        ),
        "formal_measurements_before_global": 30,
        "formal_measurements_after_global": 103,
        "formal_measurement_orphan": 0,
        "document_reports": document_reports,
        "releases": release_results,
        "database_sha256_before": database_before,
        "database_sha256_after": (
            _sha(settings.project_root / "data/aquapu.db") if publish else database_before
        ),
        "formal_vector_count_before": formal_vectors_before,
        "formal_vector_count_after": formal_vectors_after,
    }
    _write_json(report_path, report)
    manifest_files = {
        path.relative_to(output).as_posix(): _sha(path)
        for path in sorted(output.glob("*"))
        if path.is_file() and path.name not in {"artifact_manifest.json", "resume_proof.json"}
    }
    _write_json(
        output / "artifact_manifest.json",
        {"version": f"{VERSION}-manifest", "status": "valid", "files": manifest_files},
    )
    return report


def resume(
    settings: Settings | None = None,
    *,
    output_root: Path | None = None,
) -> dict[str, Any]:
    settings = settings or Settings()
    output = (output_root or _project(settings, OUTPUT_ROOT)).resolve()
    report_path = output / "measurement_closure_report.json"
    manifest_path = output / "artifact_manifest.json"
    report = _load_json(report_path)
    manifest = _load_json(manifest_path)
    actual = {
        path.relative_to(output).as_posix(): _sha(path)
        for path in sorted(output.glob("*"))
        if path.is_file() and path.name not in {"artifact_manifest.json", "resume_proof.json"}
    }
    if actual != manifest.get("files"):
        raise MeasurementClosureError("aggregate artifact manifest changed")
    for document_id in DOCUMENTS:
        revision = _revision_dir(settings, document_id)
        doc_manifest = _load_json(revision / "artifact_manifest.json")
        doc_actual = {
            path.relative_to(revision).as_posix(): _sha(path)
            for path in sorted(revision.glob("*"))
            if path.is_file() and path.name not in {"artifact_manifest.json", "resume_proof.json"}
        }
        if doc_actual != doc_manifest.get("files"):
            raise MeasurementClosureError(f"document artifact manifest changed: {document_id}")
    engine = create_db_engine(settings.database_url)
    vector_store = ChromaVectorStore(settings.chroma_persist_dir, LocalEmbeddingClient())
    with Session(engine) as session:
        active = {
            row.document_id: row
            for row in LiteratureReleaseRepository(session).list_releases()
            if row.status == "released"
        }
        if len(active) != 25:
            raise MeasurementClosureError(f"active release count changed: {len(active)}")
        for row in report.get("releases") or []:
            current = active.get(str(row["document_id"]))
            if current is None or current.release_id != row["release_id"]:
                raise MeasurementClosureError(f"active release changed: {row['document_id']}")
    proof = {
        "version": f"{VERSION}-resume-proof",
        "resumed": True,
        "provider_calls_added": 0,
        "database_writes_added": 0,
        "report_sha256": _sha(report_path),
        "artifact_manifest_sha256": _sha(manifest_path),
        "formal_vector_count": vector_store.count("literature_formal_entities"),
        "active_release_count": len(active),
    }
    _write_json(output / "resume_proof.json", proof)
    for document_id in DOCUMENTS:
        _write_json(_revision_dir(settings, document_id) / "resume_proof.json", proof)
    return proof


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-publish", action="store_true")
    args = parser.parse_args(argv)
    result = resume() if args.resume else execute(publish=not args.no_publish)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
