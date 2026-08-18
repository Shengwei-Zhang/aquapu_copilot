"""Artifact-tool Stage 4A review export for Production Expansion R2."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.services.literature import production_batch1_wave2_stage4a_r1 as implementation
from backend.services.literature.production_batch1_wave1_lit839_stage3b_deterministic_r1 import (
    _atomic,
    _tree_hash,
    _write_once,
)
from backend.services.literature.stage3c_pipeline import validate_stage3c_artifact_set
from backend.services.literature.stage4a_deterministic import _apply_ooxml_compatibility

DOCUMENTS = (
    "LIT-1E9389943453",
    "LIT-826764186176",
    "LIT-AAEEF490E221",
    "LIT-6CE9F328EE0B",
    "PAT-10744598F872",
    "PAT-15246AEA7768",
)
VERSION = "production-expansion-r2-stage4a-review-r1"
STAGE3B_REVISION = "production-expansion-r2-stage3b-execution-r1-reconciliation-r2"
STAGE3C_REVISION = "production-expansion-r2-stage3c-deterministic-r1"
LEDGER = {
    "billable_calls": 376,
    "input_tokens": 2_620_491,
    "output_tokens": 1_203_589,
}
APPROVED_STAGE3C_HASHES = {
    "input_preflight": "a05c3eb9dc7af42b030629551f60211cde036202e6dfdb900128f306375dadd9",
    "closure_report": "948d0955ce5674bdef1299658fb648326d4a4894f3fd9d1ac3762c3704a66b83",
    "resume_proof": "ac286ca3ee7f162d009a71b5632d82d04e33db3ed142331cb014907447e29c3f",
    "ledger": "a76115b69c22ca865467a6f5f579dafa36981773927d8a6350cf879a099d705e",
}
DELIVERY_DIRECTORY = (
    "outputs/019f89bd-a2bb-77b2-95fe-eb10d43f6327/"
    "production-expansion-r2-stage4a-review-r1"
)


class ProductionExpansionStage4AError(RuntimeError):
    """The frozen Stage 3C inputs cannot safely enter workbook export."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ProductionExpansionStage4AError(f"expected JSON object: {path}")
    return value


def _preflight(settings: Settings) -> dict[str, Any]:
    scale_root = settings.project_root / "data/real_data/literature/11_scale_readiness"
    stage3c_run = scale_root / STAGE3C_REVISION
    ledger_path = (
        scale_root
        / "production-expansion-r2-stage3a-completeness-execution-r1"
        / "canary_stage3a_r2_ledger.json"
    )
    paths = {
        "input_preflight": stage3c_run / "stage3c_input_preflight.json",
        "closure_report": stage3c_run / "closure_report.json",
        "resume_proof": stage3c_run / "resume_proof.json",
        "ledger": ledger_path,
    }
    actual_hashes = {name: _sha(path) for name, path in paths.items()}
    if actual_hashes != APPROVED_STAGE3C_HASHES:
        raise ProductionExpansionStage4AError(
            f"frozen Stage3C lineage changed: {actual_hashes}"
        )
    if _json(ledger_path).get("cumulative_usage") != LEDGER:
        raise ProductionExpansionStage4AError("ledger changed")
    closure = _json(paths["closure_report"])
    resume = _json(paths["resume_proof"])
    if closure.get("status") != "valid":
        raise ProductionExpansionStage4AError("Stage3C closure not valid")
    if resume.get("resumed") is not True or resume.get("provider_calls_added") != 0:
        raise ProductionExpansionStage4AError("Stage3C resume proof invalid")

    documents: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        document_root = settings.literature_v2_stage3c_root / "real" / document_id
        pointer_path = document_root / "stage3c_active_revision.json"
        pointer = _json(pointer_path)
        if pointer.get("active_revision") != STAGE3C_REVISION:
            raise ProductionExpansionStage4AError(
                f"{document_id} active Stage3C revision changed"
            )
        active = document_root / "revisions" / STAGE3C_REVISION / "active_artifacts"
        validation = validate_stage3c_artifact_set(active)
        if not validation.get("valid"):
            raise ProductionExpansionStage4AError(
                f"{document_id} Stage3C invalid: {validation.get('issues')}"
            )
        artifact_set_sha = _tree_hash(active)
        expected_sha = closure["documents"][document_id]["artifact_set_sha256"]
        if artifact_set_sha != expected_sha:
            raise ProductionExpansionStage4AError(
                f"{document_id} Stage3C artifact set changed"
            )
        documents[document_id] = {
            "active_revision": STAGE3C_REVISION,
            "active_pointer_sha256": _sha(pointer_path),
            "artifact_set_sha256": artifact_set_sha,
            "formal_counts": closure["documents"][document_id]["formal_counts"],
            "validator": "valid",
        }
    locks = sorted(
        str(path)
        for root in (
            settings.literature_v2_stage3c_root,
            settings.literature_v2_stage4a_root,
        )
        for path in root.rglob("run.lock")
    )
    if locks:
        raise ProductionExpansionStage4AError(f"active run locks: {locks}")
    return {
        "version": f"{VERSION}-input-preflight-v1",
        "status": "valid",
        "bound_hashes": actual_hashes,
        "ledger": LEDGER,
        "documents": documents,
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
        "run_locks": [],
    }


def _compatibility(workbook_path: Path) -> None:
    """Apply minimal OOXML metadata without another workbook authoring library."""
    _apply_ooxml_compatibility(workbook_path)


implementation.VERSION = VERSION
implementation.STAGE3B_REVISION = STAGE3B_REVISION
implementation.STAGE3C_REVISION = STAGE3C_REVISION
implementation.LEDGER = LEDGER
implementation.DOCUMENTS = DOCUMENTS  # type: ignore[attr-defined,assignment]
implementation._ensure_excel_compatibility = _compatibility


def prepare() -> dict[str, Any]:
    settings = Settings()
    preflight = _preflight(settings)
    output = settings.project_root / "data/real_data/literature/11_scale_readiness" / VERSION
    output.mkdir(parents=True, exist_ok=True)
    _write_once(output / "stage4a_input_preflight.json", preflight)
    return implementation.prepare()


def _delivery_paths(settings: Settings) -> dict[str, Path]:
    root = settings.project_root / DELIVERY_DIRECTORY
    return {
        document_id: root / f"{document_id}_stage4a_review.xlsx"
        for document_id in DOCUMENTS
    }


def _sync_deliveries(settings: Settings) -> dict[str, Any]:
    deliveries: dict[str, Any] = {}
    for document_id, destination in _delivery_paths(settings).items():
        source = (
            settings.literature_v2_stage4a_root
            / "real"
            / document_id
            / "revisions"
            / VERSION
            / "active_artifacts/review_workbook.xlsx"
        )
        content = source.read_bytes()
        if destination.exists() and destination.read_bytes() != content:
            raise ProductionExpansionStage4AError(
                f"write-once delivery workbook changed: {destination}"
            )
        if not destination.exists():
            _atomic(destination, content)
        deliveries[document_id] = {
            "path": str(destination),
            "sha256": _sha(destination),
            "matches_active_workbook": _sha(destination) == _sha(source),
        }
    return deliveries


def finalize(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    _preflight(settings)
    result = implementation.finalize(resume_only=resume_only)
    deliveries = _sync_deliveries(settings)
    output = settings.project_root / "data/real_data/literature/11_scale_readiness" / VERSION
    delivery_report = {
        "version": f"{VERSION}-delivery-report-v1",
        "resumed": resume_only,
        "provider_calls_added": 0,
        "ledger": LEDGER,
        "deliveries": deliveries,
    }
    path = output / ("delivery_resume_report.json" if resume_only else "delivery_report.json")
    _write_once(path, delivery_report)
    return {**result, "deliveries": deliveries}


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
