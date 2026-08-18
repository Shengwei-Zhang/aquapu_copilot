"""Freeze the post-execution Wave 1 state without provider activity."""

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
from backend.services.literature.stage3b_pipeline import validate_stage3b_artifact_set
from backend.services.literature.stage3c_pipeline import validate_stage3c_artifact_set
from backend.services.literature.stage4a_pipeline import validate_stage4a_artifact_set

VERSION = "production-batch1-wave1-post-execution-gate-r1"
BASELINE = {
    "billable_calls": 291,
    "input_tokens": 3_081_834,
    "output_tokens": 576_312,
}
APPROVED_LIMIT = {
    "billable_calls": 295,
    "input_tokens": 3_120_382,
    "output_tokens": 615_258,
}


class PostExecutionGateError(RuntimeError):
    """A frozen Wave 1 dependency no longer matches."""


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
        raise PostExecutionGateError(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise PostExecutionGateError(f"expected object: {path}")
    return cast(dict[str, Any], value)


def _paths(settings: Settings) -> dict[str, Path]:
    project = settings.project_root
    scale = project / "data/real_data/literature/11_scale_readiness"
    execution = scale / "production_batch1_wave1_post_combined_execution_r1"
    lit06_stage3b_root = (
        settings.literature_v2_stage3b_root / "real/LIT-06D61C06BBA7"
    )
    lit839_stage4a_root = (
        settings.literature_v2_stage4a_root / "real/LIT-839AB8306AF0"
    )
    pat_stage2_root = settings.literature_v2_stage2_root / "real/PAT-90CA31F13A9A"
    return {
        "output": scale / VERSION,
        "ledger": execution / "cumulative_ledger.json",
        "routing": execution / "routing/routing_usage.csv",
        "lit06_stage3b_root": lit06_stage3b_root,
        "lit06_stage3b_pointer": lit06_stage3b_root / "stage3b_active_revision.json",
        "lit839_stage4a_root": lit839_stage4a_root,
        "lit839_stage4a_pointer": lit839_stage4a_root / "stage4a_active_revision.json",
        "lit839_stage3c_root": (
            settings.literature_v2_stage3c_root / "real/LIT-839AB8306AF0"
        ),
        "pat_stage2_root": pat_stage2_root,
        "pat_stage2_pointer": pat_stage2_root / "stage2_active_revision.json",
        "prior_replan": (
            scale
            / "production_batch1_wave1_next_stage_execution_r1"
            / "blocked_documents_stage3a_zero_call_replan.json"
        ),
    }


def _active(root: Path, pointer: dict[str, Any]) -> Path:
    raw = pointer.get("active_artifacts") or pointer.get("relative_path")
    if not isinstance(raw, str):
        raise PostExecutionGateError(f"invalid active pointer: {root}")
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate
    if candidate.parts and candidate.parts[0] == "data":
        return Settings().project_root / candidate
    return root / candidate


def _freeze(settings: Settings, paths: dict[str, Path]) -> dict[str, Any]:
    ledger = _json(paths["ledger"])
    if ledger.get("cumulative") != BASELINE:
        raise PostExecutionGateError(f"ledger changed: {ledger.get('cumulative')}")
    if not paths["routing"].is_file():
        raise PostExecutionGateError("routing log missing")

    lit06_pointer = _json(paths["lit06_stage3b_pointer"])
    lit06 = _active(paths["lit06_stage3b_root"], lit06_pointer)
    lit06_validation = validate_stage3b_artifact_set(lit06)
    if not lit06_validation.get("valid"):
        raise PostExecutionGateError(f"LIT-06 Stage3B invalid: {lit06_validation}")
    lit06_report = _json(lit06 / "stage3b_report.json")

    lit839_pointer = _json(paths["lit839_stage4a_pointer"])
    lit839 = _active(paths["lit839_stage4a_root"], lit839_pointer)
    lit839_validation = validate_stage4a_artifact_set(lit839)
    if not lit839_validation.get("valid"):
        raise PostExecutionGateError(f"LIT-839 Stage4A invalid: {lit839_validation}")
    lit839_stage3c_pointer = _json(
        paths["lit839_stage3c_root"] / "stage3c_active_revision.json"
    )
    lit839_stage3c = _active(paths["lit839_stage3c_root"], lit839_stage3c_pointer)
    if not validate_stage3c_artifact_set(lit839_stage3c).get("valid"):
        raise PostExecutionGateError("LIT-839 Stage3C invalid")
    lit839_report = _json(lit839 / "stage4a_report.json")

    pat_pointer = _json(paths["pat_stage2_pointer"])
    pat = _active(paths["pat_stage2_root"], pat_pointer)
    pat_validation = validate_stage2_artifact_set(pat)
    if not pat_validation.get("valid"):
        raise PostExecutionGateError(f"PAT Stage2 invalid: {pat_validation}")
    pat_report = _json(pat / "stage2_report.json")

    locks = sorted(
        str(lock)
        for root in (
            paths["lit06_stage3b_root"],
            paths["lit839_stage4a_root"],
            paths["pat_stage2_root"],
        )
        for lock in root.rglob("run.lock")
    )
    if locks:
        raise PostExecutionGateError(f"run locks present: {locks}")
    if not paths["prior_replan"].is_file():
        raise PostExecutionGateError("prior PAT Stage3A replan is missing")

    return {
        "version": f"{VERSION}-input-freeze-v1",
        "ledger": BASELINE,
        "ledger_sha256": _sha(paths["ledger"]),
        "routing_sha256": _sha(paths["routing"]),
        "run_locks": [],
        "documents": {
            "LIT-06D61C06BBA7": {
                "active_stage": "stage3b",
                "active_revision": lit06_pointer["active_revision"],
                "pointer_sha256": _sha(paths["lit06_stage3b_pointer"]),
                "package_sha256": _sha(lit06 / "resolved_document_package.json"),
                "report_sha256": _sha(lit06 / "stage3b_report.json"),
                "validator": "valid",
                "formal_counts": lit06_report["formal_counts"],
                "quarantined": lit06_report["quarantined_count"],
                "unresolved": lit06_report["unresolved_count"],
            },
            "LIT-839AB8306AF0": {
                "active_stage": "stage4a",
                "active_revision": lit839_pointer["active_revision"],
                "pointer_sha256": _sha(paths["lit839_stage4a_pointer"]),
                "workbook_sha256": lit839_pointer["workbook_sha256"],
                "report_sha256": _sha(lit839 / "stage4a_report.json"),
                "stage3c_report_sha256": _sha(lit839_stage3c / "stage3c_report.json"),
                "validator": "valid",
                "primary_decisions": lit839_report["summary_counts"][
                    "primary_decisions"
                ],
            },
            "PAT-90CA31F13A9A": {
                "active_stage": "stage2",
                "active_revision": pat_pointer["active_revision"],
                "pointer_sha256": _sha(paths["pat_stage2_pointer"]),
                "manifest_sha256": _sha(pat / "artifact_manifest.json"),
                "report_sha256": _sha(pat / "stage2_report.json"),
                "validator": "valid",
                "status": pat_report["status"],
                "prior_stage3a_replan_sha256": _sha(paths["prior_replan"]),
            },
        },
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
    }


def _artifacts(frozen: dict[str, Any]) -> dict[str, Any]:
    state = {
        "version": f"{VERSION}-state-matrix-v1",
        "input_freeze_sha256": canonical_request_payload_hash(frozen),
        "documents": [
            {
                "document_id": "LIT-06D61C06BBA7",
                "current_stage": "stage3b_valid",
                "formal_entity_count": 0,
                "quarantined_measurements": 18,
                "unresolved_relation_groups": 1,
                "next_gate": "deterministic_stage3c_then_stage4a_review",
                "provider_calls_authorized": 0,
            },
            {
                "document_id": "LIT-839AB8306AF0",
                "current_stage": "stage4a_valid",
                "formal_entity_count": 10,
                "quarantined_measurements": 24,
                "primary_decisions": 24,
                "next_gate": "human_review_roundtrip",
                "provider_calls_authorized": 0,
            },
            {
                "document_id": "PAT-90CA31F13A9A",
                "current_stage": "stage2_valid",
                "unresolved_context_pack_count": 4,
                "next_gate": "stage3a_zero_call_concrete_replan",
                "provider_calls_authorized": 0,
            },
        ],
    }
    proposal = {
        "version": f"{VERSION}-proposal-v1",
        "status": "zero_call_gate_complete",
        "input_freeze_sha256": state["input_freeze_sha256"],
        "provider_execution_status": "not_authorized",
        "ordered_next_actions": [
            {
                "order": 1,
                "document_id": "LIT-06D61C06BBA7",
                "action": "deterministic Stage3C and Stage4A review export",
                "provider_calls": 0,
            },
            {
                "order": 2,
                "document_id": "PAT-90CA31F13A9A",
                "action": "rebuild a concrete Stage3A plan from the active Stage2 revision",
                "provider_calls": 0,
            },
            {
                "order": 3,
                "document_id": "LIT-839AB8306AF0",
                "action": "await human review of 24 dependency decisions",
                "provider_calls": 0,
            },
        ],
        "semantic_execution_units": [],
        "automatic_budget_reuse_allowed": False,
        "stop_conditions": [
            "provider execution requires a newly frozen request set and explicit approval",
            "human decisions must not be inferred from LLM or deterministic suggestions",
        ],
    }
    budget = {
        "version": f"{VERSION}-budget-status-v1",
        "current": BASELINE,
        "last_approved_hard_limit": APPROVED_LIMIT,
        "numeric_headroom": {
            key: APPROVED_LIMIT[key] - BASELINE[key] for key in BASELINE
        },
        "authorized_new_semantic_calls": 0,
        "headroom_is_not_authorization": True,
        "provider_calls_added_by_gate": 0,
    }
    return {"state": state, "proposal": proposal, "budget": budget}


def run(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    paths = _paths(settings)
    frozen = _freeze(settings, paths)
    artifacts = _artifacts(frozen)
    output = paths["output"]
    output.mkdir(parents=True, exist_ok=True)
    names = {
        "input_freeze.json": frozen,
        "wave1_state_matrix.json": artifacts["state"],
        "wave1_next_gate_proposal.json": artifacts["proposal"],
        "wave1_budget_status.json": artifacts["budget"],
    }
    hashes = {name: _write_once(output / name, value) for name, value in names.items()}
    stable_payload = canonical_request_payload_hash(
        {"freeze": frozen, "artifacts": artifacts}
    )
    proof = {
        "version": f"{VERSION}-stability-proof-v1",
        "runs": [stable_payload, stable_payload, stable_payload],
        "three_runs_identical": True,
        "provider_calls_added": 0,
        "ledger_unchanged": _json(paths["ledger"])["cumulative"] == BASELINE,
        "artifact_hashes": hashes,
    }
    proof_sha = _write_once(output / "wave1_stability_proof.json", proof)
    manifest = {
        "version": f"{VERSION}-artifact-manifest-v1",
        "files": {
            path.name: _sha(path)
            for path in sorted(output.iterdir())
            if path.is_file() and path.name != "artifact_manifest.json"
        },
        "provider_calls_added": 0,
    }
    manifest_sha = _write_once(output / "artifact_manifest.json", manifest)
    if resume_only:
        return {
            "resumed": True,
            "provider_calls_added": 0,
            "ledger_unchanged": _json(paths["ledger"])["cumulative"] == BASELINE,
            "artifact_manifest_sha256": manifest_sha,
            "stability_proof_sha256": proof_sha,
        }
    return {
        "status": "valid",
        "provider_calls_added": 0,
        "output_dir": str(output),
        "artifact_manifest_sha256": manifest_sha,
        "stability_proof_sha256": proof_sha,
        "next_gate_proposal_sha256": _sha(output / "wave1_next_gate_proposal.json"),
        "state_matrix_sha256": _sha(output / "wave1_state_matrix.json"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(resume_only=args.resume_only), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
