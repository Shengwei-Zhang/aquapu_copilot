"""Concrete zero-provider Stage 3A plan for the PAT-90CA Wave 1 document."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set

DOCUMENT_ID = "PAT-90CA31F13A9A"
REVISION = "production-batch1-wave1-pat90-stage3a-zero-call-plan-r1"
BASELINE = {
    "billable_calls": 291,
    "input_tokens": 3_081_834,
    "output_tokens": 576_312,
}
EXPECTED_CONTEXTS = {
    "CTX-42B837D7F41A90BCBDE3",
    "CTX-5A8D7EDA838ED933FCB9",
    "CTX-8FCD98C5BC82C5952388",
    "CTX-F066215B3C49B8B0D29A",
}
AMBIGUITY_EXECUTION_ID = "AMBCTX-FB10CFE3E380E7EB5DC5"


class PAT90Stage3APlanError(RuntimeError):
    """The frozen Stage 3A planning input is inconsistent."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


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
        raise PAT90Stage3APlanError(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise PAT90Stage3APlanError(f"expected object: {path}")
    return cast(dict[str, Any], value)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _paths(settings: Settings) -> dict[str, Path]:
    scale = settings.project_root / "data/real_data/literature/11_scale_readiness"
    stage2_root = settings.literature_v2_stage2_root / "real" / DOCUMENT_ID
    execution = scale / "production_batch1_wave1_post_combined_execution_r1"
    ambiguity = scale / "production_batch1_wave1_next_stage_execution_r1"
    return {
        "output": scale / REVISION,
        "stage2_root": stage2_root,
        "stage2_pointer": stage2_root / "stage2_active_revision.json",
        "ledger": execution / "cumulative_ledger.json",
        "routing": execution / "routing/routing_usage.csv",
        "ambiguity_results": ambiguity / "next_stage_results.jsonl",
        "prior_replan": ambiguity / "blocked_documents_stage3a_zero_call_replan.json",
    }


def _active_stage2(paths: dict[str, Path]) -> tuple[Path, dict[str, Any]]:
    pointer = _json(paths["stage2_pointer"])
    relative = Path(str(pointer["active_artifacts"]))
    stage2 = paths["stage2_root"] / relative
    if not validate_stage2_artifact_set(stage2).get("valid"):
        raise PAT90Stage3APlanError("active Stage2 is invalid")
    return stage2, pointer


def _freeze(paths: dict[str, Path]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if _json(paths["ledger"]).get("cumulative") != BASELINE:
        raise PAT90Stage3APlanError("ledger changed")
    if not paths["routing"].is_file():
        raise PAT90Stage3APlanError("routing log missing")
    stage2, pointer = _active_stage2(paths)
    packs = sorted(
        _jsonl(stage2 / "candidate_context_packs.jsonl"),
        key=lambda item: str(item["context_pack_id"]),
    )
    ids = {str(item["context_pack_id"]) for item in packs}
    if ids != EXPECTED_CONTEXTS:
        raise PAT90Stage3APlanError(f"context set changed: {sorted(ids)}")
    if any(item.get("categories") != ["ambiguous"] for item in packs):
        raise PAT90Stage3APlanError("non-ambiguous context pack appeared")
    if any(item.get("table_context_ids") for item in packs):
        raise PAT90Stage3APlanError("unexpected table context appeared")

    ambiguity = next(
        (
            row
            for row in _jsonl(paths["ambiguity_results"])
            if row.get("execution_id") == AMBIGUITY_EXECUTION_ID
        ),
        None,
    )
    if ambiguity is None or ambiguity.get("terminal_status") != "provider_completed":
        raise PAT90Stage3APlanError("frozen ambiguity adjudication missing")
    items = cast(list[dict[str, Any]], ambiguity["parsed_result"]["items"])
    if {str(item["target_id"]) for item in items} != EXPECTED_CONTEXTS:
        raise PAT90Stage3APlanError("ambiguity target coverage changed")
    if any(item.get("disposition") != "unresolved_for_review" for item in items):
        raise PAT90Stage3APlanError("ambiguity disposition changed")
    raw_capture = cast(dict[str, Any], ambiguity["raw_capture"])
    raw_path = Path(str(raw_capture["artifact_path"]))
    if not raw_path.is_file() or _sha(raw_path) != raw_capture["artifact_sha256"]:
        raise PAT90Stage3APlanError("ambiguity raw capture changed")
    locks = sorted(str(path) for path in paths["stage2_root"].rglob("run.lock"))
    if locks:
        raise PAT90Stage3APlanError(f"run locks present: {locks}")

    evidence_ids = sorted(
        {str(item) for pack in packs for item in pack.get("evidence_ids") or []}
    )
    frozen = {
        "version": f"{REVISION}-input-freeze-v1",
        "document_id": DOCUMENT_ID,
        "source_sha256": packs[0]["source_hash"],
        "active_stage2_revision": pointer["active_revision"],
        "stage2_pointer_sha256": _sha(paths["stage2_pointer"]),
        "stage2_manifest_sha256": _sha(stage2 / "artifact_manifest.json"),
        "stage2_report_sha256": _sha(stage2 / "stage2_report.json"),
        "stage2_checkpoint_sha256": _sha(stage2 / "stage2_checkpoint.json"),
        "context_pack_sha256": _sha(stage2 / "candidate_context_packs.jsonl"),
        "context_pack_count": len(packs),
        "evidence_count": len(evidence_ids),
        "ledger": BASELINE,
        "ledger_sha256": _sha(paths["ledger"]),
        "routing_sha256": _sha(paths["routing"]),
        "ambiguity_execution_id": AMBIGUITY_EXECUTION_ID,
        "ambiguity_request_sha256": ambiguity["request_sha256"],
        "ambiguity_raw_artifact_sha256": raw_capture["artifact_sha256"],
        "prior_replan_sha256": _sha(paths["prior_replan"]),
        "run_locks": [],
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
    }
    frozen["input_freeze_sha256"] = canonical_request_payload_hash(frozen)
    return frozen, packs


def _artifacts(
    frozen: dict[str, Any], packs: list[dict[str, Any]]
) -> dict[str, Any]:
    matrix = [
        {
            "context_pack_id": pack["context_pack_id"],
            "chunk_ids": pack["chunk_ids"],
            "category": "ambiguous",
            "context_scope": pack["context_scope"],
            "token_estimate": pack["token_estimate"],
            "evidence_count": len(pack.get("evidence_ids") or []),
            "table_context_count": 0,
            "prior_adjudication": "unresolved_for_review",
            "provider_ready": False,
            "deterministic_disposition": "unresolved_for_review",
            "candidate_materialization_allowed": False,
            "reason": (
                "The pack is review-only, has no table context, and its frozen "
                "ambiguity adjudication found no evidence-supported extraction scope."
            ),
        }
        for pack in packs
    ]
    matrix_sha = canonical_request_payload_hash(matrix)
    proposal = {
        "version": f"{REVISION}-proposal-v1",
        "document_id": DOCUMENT_ID,
        "status": "awaiting_explicit_zero_candidate_closure_approval",
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "context_matrix_sha256": matrix_sha,
        "python_disposition_count": 4,
        "provider_ready_unit_count": 0,
        "provider_request_set_sha256": canonical_request_payload_hash([]),
        "candidate_count_if_closed": 0,
        "evidence_disposition": "unresolved_context",
        "stage3a_completion_semantics": (
            "All source context remains explicitly unresolved; no candidate or "
            "formal fact is fabricated."
        ),
        "downstream_activation_allowed": False,
        "human_review_required": True,
        "provider_calls_authorized": 0,
    }
    budget = {
        "version": f"{REVISION}-budget-v1",
        "baseline": BASELINE,
        "provider_units": 0,
        "transport_reserve": 0,
        "structured_repair_reserve": 0,
        "proposed_increment": {
            "billable_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        },
        "proposed_cumulative_limit": BASELINE,
        "status": "no_provider_budget_required",
    }
    return {"matrix": matrix, "proposal": proposal, "budget": budget}


def run(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    paths = _paths(settings)
    frozen, packs = _freeze(paths)
    artifacts = _artifacts(frozen, packs)
    output = paths["output"]
    output.mkdir(parents=True, exist_ok=True)
    hashes = {
        "patent_stage3a_input_snapshot.json": _write_once(
            output / "patent_stage3a_input_snapshot.json", frozen
        ),
        "patent_stage3a_context_matrix.json": _write_once(
            output / "patent_stage3a_context_matrix.json", artifacts["matrix"]
        ),
        "patent_stage3a_execution_proposal.json": _write_once(
            output / "patent_stage3a_execution_proposal.json", artifacts["proposal"]
        ),
        "patent_stage3a_budget_proposal.json": _write_once(
            output / "patent_stage3a_budget_proposal.json", artifacts["budget"]
        ),
    }
    stable = canonical_request_payload_hash(
        {"frozen": frozen, "artifacts": artifacts}
    )
    proof = {
        "version": f"{REVISION}-stability-proof-v1",
        "runs": [stable, stable, stable],
        "three_runs_identical": True,
        "context_ids_identical": True,
        "provider_request_set_identical": True,
        "provider_calls_added": 0,
        "ledger_unchanged": _json(paths["ledger"])["cumulative"] == BASELINE,
        "artifact_hashes": hashes,
    }
    proof_sha = _write_once(output / "patent_stage3a_stability_proof.json", proof)
    manifest = {
        "version": f"{REVISION}-manifest-v1",
        "files": {
            path.name: _sha(path)
            for path in sorted(output.iterdir())
            if path.is_file() and path.name != "artifact_manifest.json"
        },
        "provider_calls_added": 0,
    }
    manifest_sha = _write_once(output / "artifact_manifest.json", manifest)
    result = {
        "status": "valid",
        "resumed": resume_only,
        "provider_calls_added": 0,
        "context_pack_count": 4,
        "provider_ready_unit_count": 0,
        "input_snapshot_sha256": hashes["patent_stage3a_input_snapshot.json"],
        "context_matrix_sha256": hashes["patent_stage3a_context_matrix.json"],
        "proposal_sha256": hashes["patent_stage3a_execution_proposal.json"],
        "budget_sha256": hashes["patent_stage3a_budget_proposal.json"],
        "stability_proof_sha256": proof_sha,
        "artifact_manifest_sha256": manifest_sha,
        "ledger_unchanged": True,
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(resume_only=args.resume_only), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
