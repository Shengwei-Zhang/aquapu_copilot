"""Zero-provider deterministic Stage 3C for Production Expansion pre-scale R2.

This adapter freezes the six active Stage 3B artifact sets produced by the
approved relation request set and delegates artifact construction to the
shared deterministic Stage 3C implementation.  It deliberately has no LLM
execution path.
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
    "LIT-04E2B784D659",
    "LIT-7D3FC1E75EF3",
    "LIT-F66C749FA762",
    "LIT-F93F05AF99DF",
    "PAT-C3B70D9CF037",
    "PAT-E09C7B2A7867",
)
REVISION = "production-expansion-pre-scale-r2-stage3c-deterministic-r1"
STAGE3B_REVISION = "production-expansion-pre-scale-r2-stage3b-execution-r1"
LEDGER = {
    "billable_calls": 163,
    "input_tokens": 1_307_717,
    "output_tokens": 267_862,
}
EXPECTED_COUNTS = {
    "LIT-04E2B784D659": (0, 0, 0, 0, 2, 0),
    "LIT-7D3FC1E75EF3": (2, 0, 14, 0, 4, 0),
    "LIT-F66C749FA762": (1, 0, 0, 0, 1, 0),
    "LIT-F93F05AF99DF": (0, 0, 0, 0, 7, 0),
    "PAT-C3B70D9CF037": (0, 0, 0, 0, 0, 0),
    "PAT-E09C7B2A7867": (1, 0, 8, 0, 0, 0),
}
BOUND_HASHES = {
    "ledger": "6e1a5739877dbcabad24299a9c0ee68efedfe72a9f7c438c90a9cb3287d49479",
    "routing": "1f4f45b3333e939c3c4ec177e86b44aa7c4dc60eb179e83799741dd53d631b02",
    "checkpoint": "0acf76907f240d63395c4a02e1e8be8a0e4cdc8734a51b28195ab28a6dbab354",
    "execution_report": "7a48d3882a55bcb5831c649f25d0761a0606f7b0e5a4dfeaf08b7a88dbc30de5",
    "resume_proof": "efdd5733669044a0be8be5d65f54ffe4c201a5eab748ed44045d0ed0a222068e",
}


class PreScaleStage3CError(RuntimeError):
    """The frozen Stage 3B input cannot safely enter Stage 3C."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PreScaleStage3CError(f"expected JSON object: {path}")
    return payload


def _formal_counts(package: dict[str, Any]) -> tuple[int, int, int, int, int, int]:
    return (
        len(package.get("samples") or []),
        len(package.get("experiment_series") or []),
        len(package.get("formulation_facts") or []),
        sum(len(item.get("steps") or []) for item in package.get("procedures") or []),
        len(package.get("test_methods") or []),
        len(package.get("measurements") or []),
    )


def _preflight(settings: Settings) -> dict[str, Any]:
    execution_root = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness"
        / "production-expansion-pre-scale-r2"
        / "stage3b-execution-r1"
    )
    paths = {
        "ledger": execution_root / "stage3b_aggregate_ledger.json",
        "routing": execution_root / "routing/routing_usage.csv",
        "checkpoint": execution_root / "stage3b_execution_checkpoint.json",
        "execution_report": execution_root / "canary_stage3b_execution_report.json",
        "resume_proof": execution_root / "canary_stage3b_resume_proof.json",
    }
    hashes = {name: _sha(path) for name, path in paths.items()}
    if hashes != BOUND_HASHES:
        raise PreScaleStage3CError(
            f"frozen Stage3B lineage changed: {hashes} != {BOUND_HASHES}"
        )
    if _json(paths["ledger"]).get("cumulative_usage") != LEDGER:
        raise PreScaleStage3CError("Stage3B ledger changed")
    report = _json(paths["execution_report"])
    if report.get("status") != "valid":
        raise PreScaleStage3CError("Stage3B execution report is not valid")
    if report.get("formal_measurement_orphan_count") != 0:
        raise PreScaleStage3CError("Stage3B formal Measurement orphan is nonzero")
    resume = _json(paths["resume_proof"])
    if resume.get("resumed") is not True or resume.get("provider_calls_added") != 0:
        raise PreScaleStage3CError("Stage3B zero-call resume proof is invalid")

    documents: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        document_root = settings.literature_v2_stage3b_root / "real" / document_id
        pointer_path = document_root / "stage3b_active_revision.json"
        pointer = _json(pointer_path)
        if pointer.get("active_revision") != STAGE3B_REVISION:
            raise PreScaleStage3CError(
                f"{document_id}: active Stage3B revision changed"
            )
        active = document_root / "revisions" / STAGE3B_REVISION / "active_artifacts"
        validation = validate_stage3b_artifact_set(active)
        if not validation.get("valid"):
            raise PreScaleStage3CError(
                f"{document_id}: Stage3B invalid: {validation.get('issues')}"
            )
        active_hashes = {
            path.name: _sha(path) for path in sorted(active.iterdir()) if path.is_file()
        }
        expected_hashes = report["documents"][document_id]["active_artifact_hashes"]
        if active_hashes != expected_hashes:
            raise PreScaleStage3CError(
                f"{document_id}: active Stage3B artifact hashes changed"
            )
        counts = _formal_counts(_json(active / "resolved_document_package.json"))
        if counts != EXPECTED_COUNTS[document_id]:
            raise PreScaleStage3CError(
                f"{document_id}: formal counts changed: {counts}"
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
        raise PreScaleStage3CError(f"active run locks: {locks}")
    return {
        "version": f"{REVISION}-input-preflight-v1",
        "status": "valid",
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
        "ledger": LEDGER,
        "bound_hashes": hashes,
        "documents": documents,
        "run_locks": [],
    }


implementation.VERSION = REVISION
implementation.STAGE3B_REVISION = STAGE3B_REVISION
implementation.LEDGER = LEDGER
implementation.DOCUMENTS = DOCUMENTS  # type: ignore[attr-defined,assignment]


def run(*, resume_only: bool = False) -> dict[str, Any]:
    """Run deterministic Stage 3C or prove an idempotent resume."""
    settings = Settings()
    preflight = _preflight(settings)
    output = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness"
        / REVISION
    )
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
