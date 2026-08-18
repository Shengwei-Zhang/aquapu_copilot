"""Prepare and validate artifact-tool Stage 4A workbooks for Wave 2."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, cast

from openpyxl import load_workbook

from backend.core.config import Settings
from backend.domain.literature_stage4a import (
    ENTITY_SHEET_COLUMNS_WITH_LLM,
    LLM_SUGGESTION_COLUMNS,
    MISSING_FACT_COLUMNS,
    REVIEWER_COLUMNS,
    WORKBOOK_SHEETS,
    Stage4AReport,
)
from backend.domain.unified_extraction_schemas import (
    document_package_from_canonical_payload,
)
from backend.services.literature.production_batch1_wave1_lit839_stage3b_deterministic_r1 import (
    _atomic,
    _bytes,
    _tree_hash,
    _write_once,
)
from backend.services.literature.production_batch1_wave1_lit839_stage3c_deterministic_r1 import (
    _json,
)
from backend.services.literature.production_batch1_wave2_stage2_execution_r1 import (
    DOCUMENTS,
    Wave2Stage2Error,
)
from backend.services.literature.stage3c_pipeline import validate_stage3c_artifact_set
from backend.services.literature.stage4a_pipeline import (
    Stage4APipelineService,
    validate_stage4a_artifact_set,
)
from backend.services.literature.stage4a_workbook import (
    build_workbook_payload,
    read_manifest,
    sheet_row_counts,
)

VERSION = "production-batch1-wave2-stage4a-review-r3"
STAGE3B_REVISION = "production-batch1-wave2-stage3b-deterministic-r2"
STAGE3C_REVISION = "production-batch1-wave2-stage3c-deterministic-r1"
LEDGER = {"billable_calls": 371, "input_tokens": 3_574_075, "output_tokens": 730_205}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _paths(settings: Settings, document_id: str) -> dict[str, Path]:
    stage3b = (
        settings.literature_v2_stage3b_root
        / "real"
        / document_id
        / "revisions"
        / STAGE3B_REVISION
        / "active_artifacts"
    )
    stage3c = (
        settings.literature_v2_stage3c_root
        / "real"
        / document_id
        / "revisions"
        / STAGE3C_REVISION
        / "active_artifacts"
    )
    output = (
        settings.literature_v2_stage4a_root
        / "real"
        / document_id
        / "revisions"
        / VERSION
        / "active_artifacts"
    )
    audit = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness"
        / VERSION
        / "documents"
        / document_id
    )
    return {"stage3b": stage3b, "stage3c": stage3c, "output": output, "audit": audit}


def _headers(sheets: dict[str, list[dict[str, Any]]]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    entity = {
        "Samples",
        "Formulation",
        "Procedures",
        "Test_Methods",
        "Measurements",
        "Derived_Features",
        "Unresolved_Quarantined",
    }
    for name in WORKBOOK_SHEETS:
        if name == "__Manifest":
            continue
        if name in entity:
            result[name] = list(ENTITY_SHEET_COLUMNS_WITH_LLM)
        elif name == "Review_Summary":
            result[name] = ["metric", "value"]
        elif name == "Document":
            result[name] = list(sheets[name][0]) if sheets[name] else ["document_id"]
        elif name == "Missing_Facts":
            result[name] = list(MISSING_FACT_COLUMNS)
        elif name == "Evidence_Index":
            result[name] = [
                "evidence_id",
                "document_id",
                "page",
                "table_id",
                "cell_ref",
                "header_path",
                "source_quote",
                "locator_type",
                "parse_method",
            ]
        else:
            result[name] = [
                "canonical_field_code",
                "storage_category",
                "value_type",
                "label_en",
                "label_zh",
            ]
    return result


def _final_manifest(sheets: dict[str, list[dict[str, Any]]], manifest: Any) -> dict[str, Any]:
    payload = {
        "sheets": {
            name: [
                {
                    key: row.get(key, "")
                    for key in row
                    if key not in REVIEWER_COLUMNS and key not in LLM_SUGGESTION_COLUMNS
                }
                for row in sheets.get(name, [])
            ]
            for name in WORKBOOK_SHEETS
            if name != "__Manifest"
        },
        "manifest_core": {
            "document_id": manifest.document_id,
            "source_hash": manifest.source_hash,
            "stage3c_artifact_hashes": manifest.stage3c_artifact_hashes,
            "schema_version": manifest.schema_version,
            "review_export_version": manifest.review_export_version,
            "immutable_row_fingerprint": manifest.immutable_row_fingerprint,
            "entity_counts": manifest.entity_counts,
            "summary_counts": manifest.summary_counts,
        },
    }
    fingerprint = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return cast(
        dict[str, Any],
        manifest.model_copy(update={"workbook_content_fingerprint": fingerprint}).model_dump(
            mode="json"
        ),
    )


def prepare() -> dict[str, Any]:
    settings = Settings()
    root = settings.project_root / "data/real_data/literature/11_scale_readiness" / VERSION
    root.mkdir(parents=True, exist_ok=True)
    documents: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        paths = _paths(settings, document_id)
        if not validate_stage3c_artifact_set(paths["stage3c"]).get("valid"):
            raise Wave2Stage2Error(f"Stage3C invalid: {document_id}")
        package = document_package_from_canonical_payload(
            json.loads(
                (paths["stage3c"] / "normalized_document_package.json").read_text(encoding="utf-8")
            )
        )
        report3c = _json(paths["stage3c"] / "stage3c_report.json")
        unresolved = [
            row
            for row in _jsonl(paths["stage3b"] / "candidate_resolution.jsonl")
            if row.get("status") in {"unresolved", "quarantined"}
        ]
        sheets, manifest, _hashes = build_workbook_payload(
            package,
            stage3c_dir=paths["stage3c"],
            slash_dispositions=[],
            unresolved_resolutions=unresolved,
            stage3c_report=report3c,
            corpus_root=settings.literature_v2_corpus_root,
        )
        paths["output"].mkdir(parents=True, exist_ok=True)
        paths["audit"].mkdir(parents=True, exist_ok=True)
        prepared = {
            "version": VERSION,
            "document_id": document_id,
            "workbook_path": str(paths["output"] / "review_workbook.xlsx"),
            "preview_dir": str(paths["audit"] / "previews"),
            "sheet_order": list(WORKBOOK_SHEETS),
            "headers": _headers(sheets),
            "sheets": sheets,
            "manifest": _final_manifest(sheets, manifest),
            "stage3b_report_sha256": _sha(paths["stage3b"] / "stage3b_report.json"),
            "stage3c_report_sha256": _sha(paths["stage3c"] / "stage3c_report.json"),
            "stage3c_checkpoint_sha256": _sha(paths["stage3c"] / "stage3c_checkpoint.json"),
            "ledger": LEDGER,
        }
        prepared_path = paths["audit"] / "prepared_workbook_payload.json"
        _write_once(prepared_path, prepared)
        documents[document_id] = {
            "prepared_payload": str(prepared_path),
            "prepared_payload_sha256": _sha(prepared_path),
            "workbook_path": prepared["workbook_path"],
            "row_counts": {name: len(rows) for name, rows in sheets.items()},
        }
    index = {
        "version": VERSION,
        "status": "prepared",
        "documents": documents,
        "provider_calls_added": 0,
        "ledger": LEDGER,
    }
    _write_once(root / "preparation_report.json", index)
    return index


class _RevisionService(Stage4APipelineService):
    def __init__(self, settings: Settings, document_id: str) -> None:
        super().__init__(settings)
        self.document_id = document_id

    def stage3b_dir(self, document_id: str, mode: str) -> Path:
        return _paths(self.settings, self.document_id)["stage3b"]

    def output_dir(self, document_id: str, mode: str) -> Path:
        return _paths(self.settings, self.document_id)["output"]


def _ensure_excel_compatibility(workbook_path: Path) -> None:
    """Persist metadata omitted by the artifact-tool XLSX compatibility layer."""
    workbook = load_workbook(workbook_path, data_only=False)
    changed = False
    for sheet in workbook.worksheets:
        if sheet.title != "__Manifest" and sheet.freeze_panes != "A2":
            sheet.freeze_panes = "A2"
            changed = True
        if sheet.sheet_view.showGridLines:
            sheet.sheet_view.showGridLines = False
            changed = True
    manifest = workbook["__Manifest"]
    if manifest.sheet_state != "hidden":
        manifest.sheet_state = "hidden"
        changed = True
    if not changed:
        return
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{workbook_path.name}.", suffix=".xlsx", dir=workbook_path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        workbook.save(temporary)
        os.replace(temporary, workbook_path)
    finally:
        temporary.unlink(missing_ok=True)


def finalize(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    root = settings.project_root / "data/real_data/literature/11_scale_readiness" / VERSION
    if resume_only:
        resume_report = _json(root / "closure_report.json")
        before = {
            doc: row["artifact_set_sha256"] for doc, row in resume_report["documents"].items()
        }
        after: dict[str, str] = {}
        for document_id in DOCUMENTS:
            paths = _paths(settings, document_id)
            if not validate_stage4a_artifact_set(paths["output"]).get("valid"):
                raise Wave2Stage2Error(f"Stage4A resume invalid: {document_id}")
            after[document_id] = _tree_hash(paths["output"])
        if before != after:
            raise Wave2Stage2Error("Stage4A artifacts changed during resume")
        proof = {
            "version": VERSION,
            "resumed": True,
            "provider_calls_added": 0,
            "ledger_before": LEDGER,
            "ledger_after": LEDGER,
            "artifact_set_sha256_before": before,
            "artifact_set_sha256_after": after,
        }
        _write_once(root / "resume_proof.json", proof)
        return proof
    prepared = _json(root / "preparation_report.json")
    documents: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        paths = _paths(settings, document_id)
        workbook = paths["output"] / "review_workbook.xlsx"
        if not workbook.is_file():
            raise Wave2Stage2Error(f"workbook missing: {workbook}")
        _ensure_excel_compatibility(workbook)
        manifest = read_manifest(workbook)
        _write_once(paths["output"] / "export_manifest.json", manifest.model_dump(mode="json"))
        report3c = _json(paths["stage3c"] / "stage3c_report.json")
        stage4a_report = Stage4AReport(
            document_id=document_id,
            status="validated",
            source_hash=manifest.source_hash,
            stage3c_package_hash=_sha(paths["stage3c"] / "normalized_document_package.json"),
            workbook_path=str(workbook),
            workbook_content_fingerprint=manifest.workbook_content_fingerprint,
            sheet_row_counts=sheet_row_counts(workbook),
            summary_counts=manifest.summary_counts,
            provider_calls=0,
            database_writes=0,
            patent_inheritance_status=str(
                report3c.get("patent_inheritance_status") or "not_applicable"
            ),
            stage4b_recommended=True,
        )
        _write_once(
            paths["output"] / "stage4a_report.json",
            stage4a_report.model_dump(mode="json"),
        )
        validation = _RevisionService(settings, document_id).validate(
            document_id=document_id,
            workbook=workbook,
            stage3c_dir=paths["stage3c"],
        )
        artifact_validation = validate_stage4a_artifact_set(paths["output"])
        _write_once(paths["output"] / "artifact_validation.json", artifact_validation)
        if not validation.get("valid") or not artifact_validation.get("valid"):
            raise Wave2Stage2Error(f"Stage4A invalid {document_id}: {validation}")
        pointer = {
            "document_id": document_id,
            "active_revision": VERSION,
            "active_artifacts": str(paths["output"].relative_to(settings.project_root)),
            "workbook_sha256": _sha(workbook),
            "workbook_content_fingerprint": manifest.workbook_content_fingerprint,
        }
        pointer_path = paths["output"].parents[2] / "stage4a_active_revision.json"
        if not pointer_path.exists() or pointer_path.read_bytes() != _bytes(pointer):
            _atomic(pointer_path, _bytes(pointer))
        documents[document_id] = {
            "status": "valid",
            "workbook_path": str(workbook),
            "workbook_sha256": _sha(workbook),
            "row_counts": stage4a_report.sheet_row_counts,
            "artifact_set_sha256": _tree_hash(paths["output"]),
            "provider_calls_added": 0,
        }
    closure = {
        "version": VERSION,
        "status": "valid",
        "documents": documents,
        "provider_calls_added": 0,
        "ledger_before": LEDGER,
        "ledger_after": LEDGER,
        "source_preparation_sha256": _sha(root / "preparation_report.json"),
        "prepared_documents": prepared["documents"],
    }
    _write_once(root / "closure_report.json", closure)
    return closure


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    result = prepare() if args.prepare else finalize(resume_only=args.resume_only)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
