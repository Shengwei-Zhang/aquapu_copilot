"""Zero-provider deterministic Stage 3C closure for Production Expansion R2.

The module binds the reusable deterministic Stage 3C implementation to the
six currently active Stage 3B reconciliation-r2 artifact sets.  The explicit
preflight prevents an older or partially reconciled Stage 3B revision from
silently becoming normalization input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.services.literature import (
    production_batch1_wave2_stage3c_deterministic_r1 as implementation,
)
from backend.services.literature.production_batch1_wave1_lit839_stage3b_deterministic_r1 import (
    _write_once,
)
from backend.services.literature.stage3b_pipeline import validate_stage3b_artifact_set

DOCUMENTS = (
    "LIT-1E9389943453",
    "LIT-826764186176",
    "LIT-AAEEF490E221",
    "LIT-6CE9F328EE0B",
    "PAT-10744598F872",
    "PAT-15246AEA7768",
)
REVISION = "production-expansion-r2-stage3c-deterministic-r1"
STAGE3B_REVISION = "production-expansion-r2-stage3b-execution-r1-reconciliation-r2"
LEDGER = {
    "billable_calls": 376,
    "input_tokens": 2_620_491,
    "output_tokens": 1_203_589,
}
EXPECTED_COUNTS = {
    "LIT-1E9389943453": (0, 0, 0, 0, 0, 0),
    "LIT-826764186176": (0, 0, 0, 0, 0, 0),
    "LIT-AAEEF490E221": (6, 1, 18, 0, 8, 0),
    "LIT-6CE9F328EE0B": (6, 0, 4, 0, 26, 2),
    "PAT-10744598F872": (0, 0, 0, 0, 4, 0),
    "PAT-15246AEA7768": (0, 0, 0, 0, 3, 0),
}
APPROVED_HASHES = {
    "ledger": "a76115b69c22ca865467a6f5f579dafa36981773927d8a6350cf879a099d705e",
    "routing": "cb5a786aa39b011707eaa5083ccc5d022eab27fdbb89f79d18caadd6e400f438",
    "execution_report": "511385932bd5f94bb3bde160d4f0fd5e1439a1b8b8fc3a944be6519e05fc244e",
    "reconciliation_report": "5835d1ead312b56f72f4e4eab296ef909a6c17b0b3db065f0c8faac473b72bfb",
    "resume_proof": "93735d7f1760d8aec1bcae34d1f6a5783c012af3855f85c009fbfffbb39576ec",
}


class ProductionExpansionStage3CError(RuntimeError):
    """The frozen Stage 3B input cannot safely enter deterministic Stage 3C."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ProductionExpansionStage3CError(f"expected JSON object: {path}")
    return payload


def _formal_counts(package: dict[str, Any]) -> tuple[int, int, int, int, int, int]:
    procedures = package.get("procedures") or []
    return (
        len(package.get("samples") or []),
        len(package.get("experiment_series") or []),
        len(package.get("formulation_facts") or []),
        sum(len(item.get("steps") or []) for item in procedures),
        len(package.get("test_methods") or []),
        len(package.get("measurements") or []),
    )


def _preflight(settings: Settings) -> dict[str, Any]:
    scale_root = settings.project_root / "data/real_data/literature/11_scale_readiness"
    execution_root = scale_root / "production-expansion-r2-stage3b-execution-r1"
    reconciliation_root = (
        scale_root / "production-expansion-r2-stage3b-execution-r1-reconciliation-r2"
    )
    ledger_path = (
        scale_root
        / "production-expansion-r2-stage3a-completeness-execution-r1"
        / "canary_stage3a_r2_ledger.json"
    )
    bound_paths = {
        "ledger": ledger_path,
        "routing": execution_root / "routing/routing_usage.csv",
        "execution_report": reconciliation_root / "canary_stage3b_execution_report.json",
        "reconciliation_report": reconciliation_root
        / "production_expansion_r2_stage3b_reconciliation_r2_report.json",
        "resume_proof": reconciliation_root / "production_expansion_r2_stage3b_resume_proof.json",
    }
    actual_hashes = {name: _sha(path) for name, path in bound_paths.items()}
    if actual_hashes != APPROVED_HASHES:
        raise ProductionExpansionStage3CError(
            f"frozen Stage3B lineage changed: {actual_hashes} != {APPROVED_HASHES}"
        )
    if _json(ledger_path).get("cumulative_usage") != LEDGER:
        raise ProductionExpansionStage3CError("ledger baseline changed")
    reconciliation = _json(bound_paths["reconciliation_report"])
    if reconciliation.get("status") != "valid":
        raise ProductionExpansionStage3CError("Stage3B reconciliation is not valid")
    if reconciliation.get("formal_measurement_orphan_count") != 0:
        raise ProductionExpansionStage3CError("Stage3B formal Measurement orphan is nonzero")
    resume = _json(bound_paths["resume_proof"])
    if resume.get("resumed") is not True or resume.get("provider_calls_added") != 0:
        raise ProductionExpansionStage3CError("Stage3B zero-call resume proof invalid")

    documents: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        document_root = settings.literature_v2_stage3b_root / "real" / document_id
        pointer_path = document_root / "stage3b_active_revision.json"
        pointer = _json(pointer_path)
        if pointer.get("active_revision") != STAGE3B_REVISION:
            raise ProductionExpansionStage3CError(
                f"{document_id} active Stage3B revision changed"
            )
        active = document_root / "revisions" / STAGE3B_REVISION / "active_artifacts"
        validation = validate_stage3b_artifact_set(active)
        if not validation.get("valid"):
            raise ProductionExpansionStage3CError(
                f"{document_id} Stage3B invalid: {validation.get('issues')}"
            )
        active_hashes = {
            path.name: _sha(path) for path in sorted(active.iterdir()) if path.is_file()
        }
        expected_hashes = reconciliation["active_artifact_hashes"].get(document_id)
        if active_hashes != expected_hashes:
            raise ProductionExpansionStage3CError(
                f"{document_id} active Stage3B artifact hashes changed"
            )
        package_path = active / "resolved_document_package.json"
        counts = _formal_counts(_json(package_path))
        if counts != EXPECTED_COUNTS[document_id]:
            raise ProductionExpansionStage3CError(
                f"{document_id} formal counts changed: {counts}"
            )
        documents[document_id] = {
            "active_revision": STAGE3B_REVISION,
            "active_pointer_sha256": _sha(pointer_path),
            "active_artifact_hashes": active_hashes,
            "formal_counts": {
                "samples": counts[0],
                "experiment_series": counts[1],
                "formulation_facts": counts[2],
                "procedure_steps": counts[3],
                "test_methods": counts[4],
                "measurements": counts[5],
            },
            "validator": "valid",
        }

    locks = sorted(
        str(path)
        for stage_root in (
            settings.literature_v2_stage3b_root,
            settings.literature_v2_stage3c_root,
        )
        for path in stage_root.rglob("run.lock")
    )
    if locks:
        raise ProductionExpansionStage3CError(f"active run locks: {locks}")
    return {
        "version": f"{REVISION}-input-preflight-v1",
        "status": "valid",
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
        "ledger": LEDGER,
        "bound_hashes": actual_hashes,
        "documents": documents,
        "run_locks": [],
    }


implementation.VERSION = REVISION
implementation.STAGE3B_REVISION = STAGE3B_REVISION
implementation.LEDGER = LEDGER
implementation.DOCUMENTS = DOCUMENTS  # type: ignore[attr-defined,assignment]


def run(*, resume_only: bool = False) -> dict[str, Any]:
    """Run Stage 3C or prove that the active artifacts resume without calls."""
    settings = Settings()
    preflight = _preflight(settings)
    output = settings.project_root / "data/real_data/literature/11_scale_readiness" / REVISION
    output.mkdir(parents=True, exist_ok=True)
    _write_once(output / "stage3c_input_preflight.json", preflight)
    return implementation.run(resume_only=resume_only)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(resume_only=args.resume_only), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
