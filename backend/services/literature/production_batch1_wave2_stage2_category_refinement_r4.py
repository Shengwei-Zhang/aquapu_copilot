"""Zero-call category refinement over the valid Wave 2 Stage 2 closure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.services.literature.production_batch1_wave2_stage2_deterministic_closure_r3 import (
    BASELINE,
    DeterministicClosureService,
    _profile_from_cache,
)
from backend.services.literature.production_batch1_wave2_stage2_execution_r1 import (
    DOCUMENTS,
    SOURCE_SHA256,
    Wave2Stage2Error,
    _json,
    _sha,
    _write_once,
)
from backend.services.literature.stage2_pipeline import (
    validate_stage2_artifact_set,
)

VERSION = "production-batch1-wave2-stage2-category-refinement-r4"
R3_REPORT_SHA256 = "55deb5666b035146d8165bcd704dc5bccc7781db9aad2d86e5762cc1a9410657"


def _paths(settings: Settings) -> dict[str, Path]:
    scale = settings.project_root / "data/real_data/literature/11_scale_readiness"
    return {
        "r1": scale / "production-batch1-wave2-stage2-execution-r1",
        "r3": scale / "production-batch1-wave2-stage2-deterministic-closure-r3",
        "output": scale / VERSION,
    }


def run(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings().model_copy(update={"aquapu_allow_real_api": True})
    paths = _paths(settings)
    output = paths["output"]
    output.mkdir(parents=True, exist_ok=True)
    if _sha(paths["r3"] / "closure_report.json") != R3_REPORT_SHA256:
        raise Wave2Stage2Error("R3 report changed")
    report_path = output / "category_refinement_report.json"
    if resume_only:
        report = _json(report_path)
        for document_id, row in cast(dict[str, Any], report["documents"]).items():
            validation = validate_stage2_artifact_set(Path(row["output_dir"]))
            if not validation.get("valid"):
                raise Wave2Stage2Error(f"R4 resume invalid: {document_id}")
        report_sha = _sha(report_path)
        resume_sha = _write_once(
            output / "resume_proof.json",
            {
                "version": f"{VERSION}-resume-proof-v1",
                "resumed": True,
                "provider_calls_added": 0,
                "ledger_before": BASELINE,
                "ledger_after": BASELINE,
                "report_sha256": report_sha,
            },
        )
        return {
            "status": "valid",
            "provider_calls_added": 0,
            "report_sha256": report_sha,
            "resume_proof_sha256": resume_sha,
        }
    frozen_documents: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        root = settings.literature_v2_stage2_root / "real" / document_id
        frozen_documents[document_id] = {
            "source_sha256": SOURCE_SHA256[document_id],
            "r3_stage2_report_sha256": _sha(root / "stage2_report.json"),
            "r3_checkpoint_sha256": _sha(root / "stage2_checkpoint.json"),
        }
    freeze = {
        "version": f"{VERSION}-input-freeze-v1",
        "r3_report_sha256": R3_REPORT_SHA256,
        "ledger": BASELINE,
        "documents": frozen_documents,
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
    }
    freeze["input_freeze_sha256"] = canonical_request_payload_hash(freeze)
    freeze_sha = _write_once(output / "input_freeze.json", freeze)
    documents: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        cache = paths["r1"] / "documents" / document_id / "cache"
        profile, profile_path = _profile_from_cache([cache], document_id)
        service = DeterministicClosureService(
            settings,
            document_id=document_id,
            profile=profile,
            audit_dir=output / "documents" / document_id,
        )
        result = service.run(
            manifest_path=settings.literature_v2_manifest_path,
            document_id=document_id,
            mode="real",
            stop_after="classification",
            resume=False,
            allow_real_api=True,
            budget=RealAPIBudget(
                max_billable_calls=1,
                max_input_tokens=1,
                max_output_tokens=1,
            ),
        )
        validation = validate_stage2_artifact_set(result.output_dir)
        if not validation.get("valid"):
            raise Wave2Stage2Error(f"R4 invalid: {document_id}: {validation}")
        packs = [
            json.loads(line)
            for line in (result.output_dir / "candidate_context_packs.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        category_counts: dict[str, int] = {}
        for pack in packs:
            for category in pack.get("categories") or []:
                category_counts[str(category)] = category_counts.get(str(category), 0) + 1
        documents[document_id] = {
            "status": "valid",
            "output_dir": result.output_dir.as_posix(),
            "profile_cache_sha256": _sha(profile_path),
            "stage2_report_sha256": _sha(result.output_dir / "stage2_report.json"),
            "stage2_checkpoint_sha256": _sha(result.output_dir / "stage2_checkpoint.json"),
            "context_pack_count": len(packs),
            "category_counts": dict(sorted(category_counts.items())),
            "validator": validation,
        }
    report = {
        "version": f"{VERSION}-report-v1",
        "status": "valid",
        "documents": documents,
        "ledger_before": BASELINE,
        "ledger_after": BASELINE,
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
        "semantic_policy": "explicit-section-marker-category-only-v1",
        "unresolved_categories_not_promoted": True,
        "next_gate": "Wave 2 Stage 3A planning",
    }
    report_sha = _write_once(report_path, report)
    return {
        "status": "valid",
        "provider_calls_added": 0,
        "input_freeze_sha256": freeze_sha,
        "report_sha256": report_sha,
        "documents": {
            key: value["category_counts"] for key, value in documents.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(resume_only=args.resume_only), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
