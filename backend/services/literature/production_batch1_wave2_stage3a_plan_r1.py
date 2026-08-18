"""Deterministic Stage 3A extraction plan for Production Batch 1 Wave 2."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.literature_v2 import CandidateContextPack, ChunkCategory
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.services.literature.canary_stage3a_planner import _pack_batches
from backend.services.literature.production_batch1_wave2_stage2_execution_r1 import (
    DOCUMENTS,
    Wave2Stage2Error,
)
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set
from backend.services.literature.stage3a_pipeline import _load_stage2_artifacts

VERSION = "production-batch1-wave2-stage3a-plan-r1"
BASELINE = {
    "billable_calls": 341,
    "input_tokens": 3_342_118,
    "output_tokens": 693_193,
}
STAGE2_R4_REPORT_SHA256 = "cab55bc7882bc8ef784d4ff2a1868616339b53f8c4dada2c6c522abe43ecaafc"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode()


def _atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_once(path: Path, value: Any) -> str:
    content = _bytes(value)
    if path.exists() and path.read_bytes() != content:
        raise Wave2Stage2Error(f"write-once plan changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    content = b"".join(_bytes(row) for row in rows)
    if path.exists() and path.read_bytes() != content:
        raise Wave2Stage2Error(f"write-once plan changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _output(settings: Settings) -> Path:
    return (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness"
        / VERSION
    )


def _dispositions(artifacts: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for payload in artifacts["candidate_context_packs"]:
        pack = CandidateContextPack.model_validate(payload)
        categories = {item.value for item in pack.categories}
        task_families: list[str] = []
        if categories & {
            ChunkCategory.SAMPLE_DEFINITION.value,
            ChunkCategory.FORMULATION.value,
        }:
            task_families.append("sample_formulation")
        if ChunkCategory.PROCEDURE.value in categories:
            task_families.append("procedure")
        if ChunkCategory.TEST_METHOD.value in categories:
            task_families.append("test_method")
        if categories & {
            ChunkCategory.MEASUREMENT.value,
            ChunkCategory.OBSERVATION.value,
        }:
            task_families.append("measurement")
        rows.append(
            {
                "context_pack_id": pack.context_pack_id,
                "task_families": task_families,
                "inheritance_relation_candidate": False,
                "stage2_context_unresolved": ChunkCategory.AMBIGUOUS.value in categories,
                "disposition": (
                    "provider_extraction"
                    if task_families
                    else "context_only_or_unresolved"
                ),
                "evidence_ids": pack.evidence_ids,
            }
        )
    return rows


def _build(settings: Settings) -> dict[str, Any]:
    r4_report = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness/"
        "production-batch1-wave2-stage2-category-refinement-r4/"
        "category_refinement_report.json"
    )
    if _sha(r4_report) != STAGE2_R4_REPORT_SHA256:
        raise Wave2Stage2Error("Stage2 R4 report changed")
    loaded: dict[str, Any] = {}
    frozen: dict[str, Any] = {}
    all_units: list[dict[str, Any]] = []
    disposition_rows: list[dict[str, Any]] = []
    for document_id in DOCUMENTS:
        stage2 = settings.literature_v2_stage2_root / "real" / document_id
        validation = validate_stage2_artifact_set(stage2)
        if not validation.get("valid"):
            raise Wave2Stage2Error(f"Stage2 invalid: {document_id}")
        artifacts = _load_stage2_artifacts(stage2)
        loaded[document_id] = artifacts
        dispositions = _dispositions(artifacts)
        for row in dispositions:
            disposition_rows.append({"document_id": document_id, **row})
        units = _pack_batches(
            settings=settings,
            document_id=document_id,
            artifacts=artifacts,
            dispositions=dispositions,
        )
        all_units.extend(units)
        frozen[document_id] = {
            "source_sha256": artifacts["document_profile"]["source_hash"],
            "stage2_report_sha256": _sha(stage2 / "stage2_report.json"),
            "stage2_checkpoint_sha256": _sha(stage2 / "stage2_checkpoint.json"),
            "context_pack_count": len(artifacts["candidate_context_packs"]),
            "provider_target_pack_count": sum(bool(row["task_families"]) for row in dispositions),
            "context_only_or_unresolved_pack_count": sum(
                not row["task_families"] for row in dispositions
            ),
        }
    if len({row["execution_id"] for row in all_units}) != len(all_units):
        raise Wave2Stage2Error("duplicate Stage3A execution ID")
    if len({row["request_sha256"] for row in all_units}) != len(all_units):
        raise Wave2Stage2Error("duplicate Stage3A request identity")
    if any(
        not row["input_feasible"]
        or not row["output_feasible"]
        or row["model_tier"] == "pro" and row["reasoning_effort"] in {"high", "max"}
        for row in all_units
    ):
        raise Wave2Stage2Error("Stage3A feasibility gate failed")
    serialized = sum(int(row["serialized_input_tokens"]) for row in all_units)
    output = sum(int(row["configured_max_output_tokens"]) for row in all_units)
    formal_calls = len(all_units)
    structured_reserve = min(6, max(1, math.ceil(formal_calls * 0.15)))
    transport_reserve = 6
    maximum_attempts = formal_calls + structured_reserve + transport_reserve
    incremental = {
        "billable_calls": maximum_attempts,
        "input_tokens": math.ceil(serialized * 1.5),
        "output_tokens": output + (structured_reserve + transport_reserve) * 6_000,
    }
    cumulative = {key: BASELINE[key] + incremental[key] for key in BASELINE}
    return {
        "frozen": frozen,
        "loaded": loaded,
        "dispositions": disposition_rows,
        "units": sorted(all_units, key=lambda row: (row["document_id"], row["execution_id"])),
        "budget": {
            "version": f"{VERSION}-budget-v1",
            "status": "authorized_by_user_complete_all_tasks",
            "baseline": BASELINE,
            "formal_calls": formal_calls,
            "structured_repair_reserve": structured_reserve,
            "transport_retry_reserve": transport_reserve,
            "maximum_attempts": maximum_attempts,
            "serialized_input_tokens": serialized,
            "incremental_hard_limit": incremental,
            "cumulative_hard_limit": cumulative,
            "unused_reserve_not_transferable": True,
        },
    }


def plan() -> dict[str, Any]:
    settings = Settings()
    root = _output(settings)
    root.mkdir(parents=True, exist_ok=True)
    builds = [_build(settings) for _ in range(3)]
    projections = [
        {
            "frozen": row["frozen"],
            "units": row["units"],
            "dispositions": row["dispositions"],
            "budget": row["budget"],
        }
        for row in builds
    ]
    hashes = [canonical_request_payload_hash(row) for row in projections]
    if len(set(hashes)) != 1:
        raise Wave2Stage2Error("Stage3A planning is not byte-stable")
    payload = builds[0]
    input_snapshot = {
        "version": f"{VERSION}-input-snapshot-v1",
        "stage2_r4_report_sha256": STAGE2_R4_REPORT_SHA256,
        "ledger": BASELINE,
        "documents": payload["frozen"],
        "provider_calls_added": 0,
    }
    input_sha = _write_once(root / "input_snapshot.json", input_snapshot)
    disposition_sha = _write_jsonl(root / "pack_dispositions.jsonl", payload["dispositions"])
    units_sha = _write_jsonl(root / "execution_units.jsonl", payload["units"])
    request_set_sha = canonical_request_payload_hash(
        [row["request_sha256"] for row in payload["units"]]
    )
    plan_payload = {
        "version": f"{VERSION}-execution-plan-v1",
        "input_snapshot_sha256": input_sha,
        "pack_dispositions_sha256": disposition_sha,
        "execution_units_sha256": units_sha,
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": canonical_request_payload_hash(
            [row["execution_id"] for row in payload["units"]]
        ),
        "unit_count": len(payload["units"]),
        "route_distribution": dict(
            Counter(
                f"{row['model_tier']}/{row['thinking']}"
                for row in payload["units"]
            )
        ),
        "provider_calls_added_during_planning": 0,
    }
    plan_sha = _write_once(root / "execution_plan.json", plan_payload)
    budget = {
        **payload["budget"],
        "execution_plan_sha256": plan_sha,
        "request_set_sha256": request_set_sha,
    }
    budget_sha = _write_once(root / "budget_proposal.json", budget)
    stability_sha = _write_once(
        root / "stability_proof.json",
        {
            "version": f"{VERSION}-stability-v1",
            "run_projection_sha256": hashes,
            "stable": True,
            "provider_calls_added": 0,
        },
    )
    return {
        "status": "planned",
        "provider_calls_added": 0,
        "unit_count": len(payload["units"]),
        "route_distribution": plan_payload["route_distribution"],
        "serialized_input_tokens": budget["serialized_input_tokens"],
        "cumulative_hard_limit": budget["cumulative_hard_limit"],
        "input_snapshot_sha256": input_sha,
        "execution_plan_sha256": plan_sha,
        "request_set_sha256": request_set_sha,
        "budget_proposal_sha256": budget_sha,
        "stability_proof_sha256": stability_sha,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    print(json.dumps(plan(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
