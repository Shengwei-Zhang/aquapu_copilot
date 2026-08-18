"""Zero-provider immutable completeness planning for Stage 3A.

The V3 wave has four strictly separated phases:

1. hydrate and deterministically validate the extractor checkpoint;
2. freeze immutable, local audit inputs;
3. validate historical responses against that frozen input;
4. write a write-once proposal.  Provider results and repair waves live in
   separate artifacts and can never mutate the frozen snapshot or proposal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
    CompletenessAuditResponse,
    ExtractionCandidate,
    ExtractionIssue,
    PackCoverage,
    Stage3AExtractorKind,
)
from backend.domain.literature_v2 import (
    CandidateContextPack,
    ContextPackScope,
)
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature.stage2_pipeline import (
    validate_stage2_artifact_set,
)
from backend.services.literature.stage3a_pipeline import (
    _EXCLUDED_CATEGORIES,
    _PROCEDURE_CATEGORIES,
    _SAMPLE_FORMULATION_CATEGORIES,
    _TEST_MEASUREMENT_CATEGORIES,
    COMPLETENESS_AUDIT_POLICY_VERSION,
    COMPLETENESS_PROMPT_VERSION,
    Stage3ABlockedError,
    Stage3APipelineService,
    _audit_input_issues,
    _audit_route_class,
    _BatchState,
    _build_coverage,
    _build_validation_context,
    _canonical_json_hash,
    _dedupe_and_conflict,
    _load_stage2_artifacts,
    _local_completeness_projection,
    _projection_whitelist,
    _select_packs,
    _validate_completeness_response_projection,
)

PLAN_VERSION = "local-projection-v3"
SNAPSHOT_VERSION = "stage3a-audit-input-snapshot-v1"
PROPOSAL_FILENAME = "stage3a_completeness_audit_v3_proposal.json"
SNAPSHOT_FILENAME = "stage3a_audit_input_snapshot.jsonl"
SNAPSHOT_MANIFEST_FILENAME = "stage3a_audit_input_snapshot_manifest.json"
REUSE_VALIDATION_FILENAME = (
    "stage3a_completeness_audit_v3_reuse_validation.json"
)
RESULTS_FILENAME = "stage3a_completeness_audit_v3_results.json"


class CompletenessV3Error(ValueError):
    """The immutable V3 planning or result contract failed closed."""


@dataclass(frozen=True)
class ImmutableAuditSnapshot:
    """Immutable canonical JSONL bytes.

    Nested dictionaries are never exposed by reference.  ``rows`` reparses
    the canonical bytes and therefore returns independent copies.
    """

    canonical_jsonl: bytes
    sha256: str
    unit_ids: tuple[str, ...]

    def rows(self) -> list[dict[str, Any]]:
        return [
            json.loads(line)
            for line in self.canonical_jsonl.decode("utf-8").splitlines()
            if line
        ]


def _canonical_json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _canonical_jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return (
        "\n".join(
            json.dumps(
                row,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            for row in rows
        )
        + "\n"
    ).encode("utf-8")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _write_once(path: Path, data: bytes, *, mismatch_kind: str) -> bool:
    """Create ``path`` once; an identical rerun is a read-only no-op."""

    if path.is_file():
        existing = path.read_bytes()
        if existing == data:
            return False
        proposed_sha256 = hashlib.sha256(data).hexdigest()
        revision_path = path.with_name(
            f"{path.stem}_replan_{proposed_sha256[:12]}{path.suffix}"
        )
        if not revision_path.exists():
            _atomic_write_bytes(revision_path, data)
        elif revision_path.read_bytes() != data:
            raise CompletenessV3Error(
                f"replan revision collision: {revision_path}"
            )
        mismatch = {
            "status": "immutable_artifact_mismatch",
            "artifact": path.name,
            "existing_sha256": hashlib.sha256(existing).hexdigest(),
            "proposed_sha256": proposed_sha256,
            "replan_revision_artifact": revision_path.name,
            "provider_calls": 0,
        }
        mismatch_path = path.with_name(
            f"{path.stem}_{mismatch_kind}_"
            f"{proposed_sha256[:12]}.json"
        )
        mismatch_bytes = _canonical_json_bytes(mismatch)
        if not mismatch_path.exists():
            _atomic_write_bytes(mismatch_path, mismatch_bytes)
        elif mismatch_path.read_bytes() != mismatch_bytes:
            raise CompletenessV3Error(
                f"mismatch evidence collision: {mismatch_path}"
            )
        raise CompletenessV3Error(
            f"write-once artifact changed: {path.name}"
        )
    _atomic_write_bytes(path, data)
    return True


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hydrate_checkpoint_only(
    *,
    service: Stage3APipelineService,
    progress: dict[str, Any],
    document_id: str,
    ctx: Any,
) -> tuple[_BatchState, dict[str, Any]]:
    """Hydrate only embedded checkpoint payloads, never stale final artifacts."""

    state = _BatchState()
    candidates: dict[str, ExtractionCandidate] = {}
    candidate_hashes: dict[str, str] = {}
    issues: dict[str, ExtractionIssue] = {}
    batch_count = 0
    for batch_id, entry in sorted(
        (progress.get("completed_batches") or {}).items()
    ):
        candidate_rows = list(entry.get("candidates") or [])
        issue_rows = list(entry.get("issues") or [])
        if not candidate_rows and entry.get("candidate_ids"):
            raise CompletenessV3Error(
                f"checkpoint batch has IDs but no payloads: {batch_id}"
            )
        payload = {"candidates": candidate_rows, "issues": issue_rows}
        payload_hash = _canonical_json_hash(payload)
        if entry.get("payload_hash") and entry["payload_hash"] != payload_hash:
            raise CompletenessV3Error(
                f"checkpoint payload hash mismatch: {batch_id}"
            )
        expected_count = len(candidate_rows) + len(issue_rows)
        if (
            entry.get("record_count") is not None
            and int(entry["record_count"]) != expected_count
        ):
            raise CompletenessV3Error(
                f"checkpoint record count mismatch: {batch_id}"
            )
        for row in candidate_rows:
            candidate = ExtractionCandidate.model_validate(row)
            serialized_hash = _canonical_json_hash(
                candidate.model_dump(mode="json")
            )
            prior_hash = candidate_hashes.get(candidate.candidate_id)
            if prior_hash is not None and prior_hash != serialized_hash:
                raise CompletenessV3Error(
                    "same candidate ID has different checkpoint payload: "
                    f"{candidate.candidate_id}"
                )
            candidate_hashes[candidate.candidate_id] = serialized_hash
            candidates[candidate.candidate_id] = candidate
        for row in issue_rows:
            issue = ExtractionIssue.model_validate(row)
            issues.setdefault(issue.issue_id, issue)
        batch_count += 1
    state.candidates = [
        candidates[candidate_id] for candidate_id in sorted(candidates)
    ]
    state.issues = [issues[issue_id] for issue_id in sorted(issues)]
    service._revalidate_hydrated_candidates(state, ctx=ctx)
    service._reconcile_sample_dependencies(state, ctx=ctx)
    base_candidates = _dedupe_and_conflict(
        state.candidates,
        state.issues,
        document_id,
    )
    state.candidates = sorted(
        base_candidates, key=lambda item: item.candidate_id
    )
    state.issues = sorted(
        _audit_input_issues(state.issues),
        key=lambda item: item.issue_id,
    )
    return state, {
        "completed_batch_count": batch_count,
        "candidate_count": len(state.candidates),
        "candidate_id_count": len(
            {candidate.candidate_id for candidate in state.candidates}
        ),
        "base_issue_count": len(state.issues),
    }


def _pack_coverage_from_checkpoint(
    *,
    primary_packs: list[CandidateContextPack],
    candidates: list[ExtractionCandidate],
    progress: dict[str, Any],
) -> list[PackCoverage]:
    completed_keys = set(progress.get("completed_pack_keys") or [])
    plan = (
        (
            Stage3AExtractorKind.SAMPLE_FORMULATION,
            _SAMPLE_FORMULATION_CATEGORIES,
        ),
        (Stage3AExtractorKind.PROCEDURE, _PROCEDURE_CATEGORIES),
        (
            Stage3AExtractorKind.TEST_MEASUREMENT,
            _TEST_MEASUREMENT_CATEGORIES,
        ),
    )
    rows: list[PackCoverage] = []
    for kind, categories in plan:
        for pack in _select_packs(primary_packs, categories):
            key = f"{kind.value}:{pack.context_pack_id}"
            rows.append(
                PackCoverage(
                    context_pack_id=pack.context_pack_id,
                    extractor_kind=kind,
                    processed=key in completed_keys,
                    candidate_count=sum(
                        1
                        for candidate in candidates
                        if candidate.context_pack_id
                        == pack.context_pack_id
                    ),
                    notes="immutable_checkpoint_snapshot",
                )
            )
    return rows


def _source_hashes(stage2_dir: Path, progress_path: Path) -> dict[str, str]:
    paths = [
        path
        for path in sorted(stage2_dir.iterdir())
        if path.is_file() and path.suffix in {".json", ".jsonl"}
    ]
    paths.append(progress_path)
    return {
        path.name: _sha256_file(path)
        for path in paths
        if path.is_file()
    }


def _route_contract(
    *,
    route_class: str,
    routing_policy: Any,
) -> dict[str, Any]:
    if route_class == "clear":
        return {
            "model_name": routing_policy.flash_model,
            "model_tier": "flash",
            "thinking_mode": "disabled",
            "reasoning_effort": None,
        }
    return {
        "model_name": routing_policy.pro_model,
        "model_tier": "pro",
        "thinking_mode": "enabled",
        "reasoning_effort": (
            "high" if route_class == "complex" else "medium"
        ),
    }


def _validate_saved_result(
    *,
    saved: dict[str, Any],
    payload: dict[str, Any],
    route_class: str,
    routing_policy: Any,
) -> dict[str, Any]:
    reasons: list[str] = []
    legacy_hash = str(
        (payload.get("migration_contract") or {}).get(
            "source_v1_dependency_hash"
        )
        or ""
    )
    if not saved:
        reasons.append("historical_result_missing")
    else:
        if saved.get("status") != "provider_completed":
            reasons.append("historical_status_not_provider_completed")
        if saved.get("response") is None:
            reasons.append("historical_response_missing")
        if saved.get("dependency_hash") != legacy_hash:
            reasons.append("canonical_request_payload_changed")
        if saved.get("prompt_version") != COMPLETENESS_PROMPT_VERSION:
            reasons.append("prompt_version_mismatch")
        if (
            saved.get("schema_version")
            != LITERATURE_V2_STAGE3A_SCHEMA_VERSION
        ):
            reasons.append("schema_version_mismatch")
        if saved.get("routing_policy_version") != routing_policy.version:
            reasons.append("routing_policy_version_mismatch")
        if saved.get("audit_policy_version") != "local-projection-v1":
            reasons.append("source_audit_policy_not_v1")
        if saved.get("route_class") != route_class:
            reasons.append("route_class_mismatch")
        expected = _route_contract(
            route_class=route_class,
            routing_policy=routing_policy,
        )
        for key in (
            "model_name",
            "thinking_mode",
            "reasoning_effort",
        ):
            if saved.get(key) != expected[key]:
                reasons.append(f"{key}_mismatch")
        if saved.get("response") is not None:
            try:
                response = CompletenessAuditResponse.model_validate(
                    saved["response"]
                )
            except ValueError:
                reasons.append("response_schema_invalid")
            else:
                try:
                    _validate_completeness_response_projection(
                        response,
                        payload=payload,
                    )
                except Stage3ABlockedError as exc:
                    reasons.append(str(exc).replace(" ", "_"))
    response_hash = (
        _canonical_json_hash(saved.get("response"))
        if saved.get("response") is not None
        else None
    )
    target_hash = _canonical_json_hash(payload)
    return {
        "status": "reusable" if not reasons else "cache_incompatible",
        "reasons": sorted(set(reasons)),
        "source_request_hash": saved.get("dependency_hash"),
        "source_response_hash": response_hash,
        "migrated_request_hash": target_hash if not reasons else None,
        "migrated_response_hash": response_hash if not reasons else None,
        "projection_whitelist": _projection_whitelist(payload),
    }


def build_immutable_snapshot(
    *,
    settings: Settings,
    document_id: str,
    mode: str = "real",
) -> tuple[
    ImmutableAuditSnapshot,
    dict[str, Any],
    dict[str, Any],
    Any,
]:
    """Hydrate, validate, reconcile, and freeze all 155 local audit inputs."""

    stage2_dir = settings.literature_v2_stage2_root / mode / document_id
    stage3a_dir = settings.literature_v2_stage3a_root / mode / document_id
    stage2_validation = validate_stage2_artifact_set(stage2_dir)
    if not stage2_validation.get("valid"):
        raise CompletenessV3Error(
            "invalid Stage 2 artifacts: "
            + "; ".join(stage2_validation.get("issues") or [])
        )
    artifacts = _load_stage2_artifacts(stage2_dir)
    ctx = _build_validation_context(document_id, artifacts)
    progress_path = stage3a_dir / "stage3a_batch_progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    service = Stage3APipelineService(settings)
    state, hydration = _hydrate_checkpoint_only(
        service=service,
        progress=progress,
        document_id=document_id,
        ctx=ctx,
    )
    packs = [
        CandidateContextPack.model_validate(row)
        for row in artifacts["candidate_context_packs"]
    ]
    primary_packs = [
        pack
        for pack in packs
        if pack.context_scope == ContextPackScope.PRIMARY
        and not set(pack.categories) <= _EXCLUDED_CATEGORIES
    ]
    pack_coverage = _pack_coverage_from_checkpoint(
        primary_packs=primary_packs,
        candidates=state.candidates,
        progress=progress,
    )
    coverage = _build_coverage(
        document_id=document_id,
        primary_packs=primary_packs,
        pack_coverage=pack_coverage,
        table_semantics=artifacts["table_semantics"],
        candidates=state.candidates,
    )
    table_rows = [
        row.model_dump(mode="json")
        for row in coverage.table_row_coverage
    ]
    pack_rows = [
        row.model_dump(mode="json") for row in coverage.pack_coverage
    ]
    rows: list[dict[str, Any]] = []
    for pack in primary_packs:
        payload, _ = _local_completeness_projection(
            pack=pack,
            primary_packs=primary_packs,
            artifacts=artifacts,
            ctx=ctx,
            candidates=state.candidates,
            issues=state.issues,
            table_rows=table_rows,
            pack_coverage_rows=pack_rows,
        )
        rows.append(payload)
    rows.sort(key=lambda row: str(row["audit_unit_id"]))
    canonical_jsonl = _canonical_jsonl_bytes(rows)
    snapshot_sha = hashlib.sha256(canonical_jsonl).hexdigest()
    snapshot = ImmutableAuditSnapshot(
        canonical_jsonl=canonical_jsonl,
        sha256=snapshot_sha,
        unit_ids=tuple(str(row["audit_unit_id"]) for row in rows),
    )
    manifest = {
        "snapshot_version": SNAPSHOT_VERSION,
        "plan_version": PLAN_VERSION,
        "document_id": document_id,
        "snapshot_sha256": snapshot_sha,
        "snapshot_record_count": len(rows),
        "candidate_count": hydration["candidate_count"],
        "candidate_id_count": hydration["candidate_id_count"],
        "base_issue_count": hydration["base_issue_count"],
        "completed_extraction_batches": hydration[
            "completed_batch_count"
        ],
        "source_artifact_hashes": _source_hashes(
            stage2_dir, progress_path
        ),
        "provider_calls": 0,
    }
    audit_progress_path = (
        stage3a_dir / "stage3a_completeness_audit_progress.json"
    )
    try:
        audit_progress = json.loads(
            audit_progress_path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        audit_progress = {}
    return snapshot, manifest, audit_progress, ctx


def build_v3_plan(
    *,
    settings: Settings,
    document_id: str,
    mode: str = "real",
) -> dict[str, Any]:
    """Create or idempotently verify the immutable V3 planning artifacts."""

    stage3a_dir = settings.literature_v2_stage3a_root / mode / document_id
    snapshot, manifest, progress, ctx = build_immutable_snapshot(
        settings=settings,
        document_id=document_id,
        mode=mode,
    )
    routing_policy = load_routing_policy(settings)
    saved_units = progress.get("completed_units") or {}
    rows = snapshot.rows()
    units: list[dict[str, Any]] = []
    reuse_rows: list[dict[str, Any]] = []
    route_distribution: dict[str, int] = {}
    for payload in rows:
        unit_id = str(payload["audit_unit_id"])
        reasons = list(payload.get("python_coverage_reasons") or [])
        dependency_hash = _canonical_json_hash(payload)
        context_pack_id = str(
            (payload.get("current_pack") or {}).get("context_pack_id")
            or ""
        )
        if not reasons:
            units.append(
                {
                    "audit_unit_id": unit_id,
                    "context_pack_id": context_pack_id,
                    "dependency_hash": dependency_hash,
                    "route_class": "python_covered",
                    "status": "python_covered",
                    "reuse_status": "python_covered",
                    "reasons": [],
                    "estimated_input_tokens": 0,
                    "estimated_input_tokens_with_margin": 0,
                    "estimated_output_tokens": 0,
                }
            )
            continue
        route_class = _audit_route_class(reasons)
        route_distribution[route_class] = (
            route_distribution.get(route_class, 0) + 1
        )
        validation = _validate_saved_result(
            saved=saved_units.get(unit_id) or {},
            payload=payload,
            route_class=route_class,
            routing_policy=routing_policy,
        )
        reuse_rows.append(
            {
                "audit_unit_id": unit_id,
                "context_pack_id": context_pack_id,
                "route_class": route_class,
                "target_dependency_hash": dependency_hash,
                **validation,
            }
        )
        raw_estimate = max(
            1,
            len(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
            // 4,
        )
        input_with_margin = math.ceil((raw_estimate + 1_500) * 1.10)
        reusable = validation["status"] == "reusable"
        units.append(
            {
                "audit_unit_id": unit_id,
                "context_pack_id": context_pack_id,
                "dependency_hash": dependency_hash,
                "route_class": route_class,
                "status": "provider_required",
                "reuse_status": (
                    "migrated_v1" if reusable else "provider_required"
                ),
                "reasons": reasons,
                "route_contract": _route_contract(
                    route_class=route_class,
                    routing_policy=routing_policy,
                ),
                "estimated_input_tokens": raw_estimate,
                "estimated_input_tokens_with_margin": (
                    0 if reusable else input_with_margin
                ),
                "estimated_output_tokens": 0 if reusable else 8_192,
            }
        )
    units.sort(key=lambda row: str(row["audit_unit_id"]))
    reuse_rows.sort(key=lambda row: str(row["audit_unit_id"]))
    reusable_count = sum(
        1 for row in reuse_rows if row["status"] == "reusable"
    )
    incompatible_count = sum(
        1
        for row in reuse_rows
        if row["status"] == "cache_incompatible"
        and "historical_result_missing" not in row["reasons"]
    )
    missing_count = sum(
        1
        for row in reuse_rows
        if "historical_result_missing" in row["reasons"]
    )
    remaining = [
        row
        for row in units
        if row["status"] == "provider_required"
        and row["reuse_status"] == "provider_required"
    ]
    proposal = {
        "plan_version": PLAN_VERSION,
        "audit_policy_version": COMPLETENESS_AUDIT_POLICY_VERSION,
        "prompt_version": COMPLETENESS_PROMPT_VERSION,
        "schema_version": LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
        "routing_policy_version": routing_policy.version,
        "document_id": document_id,
        "status": "awaiting_explicit_budget_approval",
        "snapshot_sha256": snapshot.sha256,
        "total_units": len(units),
        "python_covered_units": sum(
            1 for row in units if row["status"] == "python_covered"
        ),
        "provider_required_units": sum(
            1 for row in units if row["status"] == "provider_required"
        ),
        "reusable_provider_units": reusable_count,
        "cache_incompatible_units": incompatible_count,
        "missing_provider_units": missing_count,
        "remaining_provider_units": len(remaining),
        "remaining_provider_unit_ids": [
            row["audit_unit_id"] for row in remaining
        ],
        "route_distribution": route_distribution,
        "estimated_remaining_input_tokens": sum(
            int(row["estimated_input_tokens_with_margin"])
            for row in remaining
        ),
        "estimated_remaining_output_tokens": sum(
            int(row["estimated_output_tokens"]) for row in remaining
        ),
        "provider_calls_made_during_planning": 0,
        "units": units,
    }
    reuse_validation = {
        "plan_version": PLAN_VERSION,
        "document_id": document_id,
        "snapshot_sha256": snapshot.sha256,
        "provider_unit_count": len(reuse_rows),
        "reusable_count": reusable_count,
        "cache_incompatible_count": incompatible_count,
        "missing_count": missing_count,
        "provider_calls": 0,
        "units": reuse_rows,
    }
    manifest_bytes = _canonical_json_bytes(
        {
            **manifest,
            "snapshot_artifact": SNAPSHOT_FILENAME,
            "snapshot_artifact_sha256": snapshot.sha256,
        }
    )
    proposal_bytes = _canonical_json_bytes(proposal)
    reuse_bytes = _canonical_json_bytes(reuse_validation)
    _write_once(
        stage3a_dir / SNAPSHOT_FILENAME,
        snapshot.canonical_jsonl,
        mismatch_kind="mismatch",
    )
    _write_once(
        stage3a_dir / SNAPSHOT_MANIFEST_FILENAME,
        manifest_bytes,
        mismatch_kind="mismatch",
    )
    _write_once(
        stage3a_dir / PROPOSAL_FILENAME,
        proposal_bytes,
        mismatch_kind="mismatch",
    )
    _write_once(
        stage3a_dir / REUSE_VALIDATION_FILENAME,
        reuse_bytes,
        mismatch_kind="mismatch",
    )
    return {
        "document_id": document_id,
        "plan_version": PLAN_VERSION,
        "snapshot_sha256": snapshot.sha256,
        "proposal_sha256": hashlib.sha256(proposal_bytes).hexdigest(),
        "reuse_validation_sha256": hashlib.sha256(
            reuse_bytes
        ).hexdigest(),
        "proposal": proposal,
        "reuse_validation": reuse_validation,
        "provider_calls": 0,
    }


def record_audit_result(
    *,
    output_dir: Path,
    snapshot_sha256: str,
    audit_unit_id: str,
    dependency_hash: str,
    response: dict[str, Any],
) -> None:
    """Persist a result separately from base candidates and the snapshot."""

    path = output_dir / RESULTS_FILENAME
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = {
            "version": "stage3a-completeness-audit-results-v3",
            "snapshot_sha256": snapshot_sha256,
            "audit_results": {},
        }
    if payload.get("snapshot_sha256") != snapshot_sha256:
        raise CompletenessV3Error("audit result snapshot mismatch")
    row = {
        "audit_unit_id": audit_unit_id,
        "dependency_hash": dependency_hash,
        "response": response,
        "response_sha256": _canonical_json_hash(response),
    }
    prior = (payload.get("audit_results") or {}).get(audit_unit_id)
    if prior is not None and prior != row:
        raise CompletenessV3Error(
            f"audit result payload changed: {audit_unit_id}"
        )
    payload.setdefault("audit_results", {})[audit_unit_id] = row
    _atomic_write_bytes(path, _canonical_json_bytes(payload))


def write_repair_wave_proposal(
    *,
    output_dir: Path,
    parent_proposal_sha256: str,
    proposed_repairs: list[dict[str, Any]],
) -> Path:
    """Create a new immutable wave; never mutate the parent proposal."""

    payload = {
        "plan_version": "local-projection-v3-repair-wave-v1",
        "parent_proposal_sha256": parent_proposal_sha256,
        "proposed_repairs": proposed_repairs,
        "provider_calls": 0,
        "status": "awaiting_explicit_budget_approval",
    }
    data = _canonical_json_bytes(payload)
    digest = hashlib.sha256(data).hexdigest()
    path = output_dir / (
        f"stage3a_completeness_audit_v3_repair_wave_{digest[:12]}.json"
    )
    _write_once(path, data, mismatch_kind="mismatch")
    return path


def _main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--mode", default="real")
    parser.add_argument("--json-output", action="store_true")
    args = parser.parse_args()
    result = build_v3_plan(
        settings=Settings(),
        document_id=args.document_id,
        mode=args.mode,
    )
    if args.json_output:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(
            f"proposal_sha256={result['proposal_sha256']} "
            f"snapshot_sha256={result['snapshot_sha256']} "
            "provider_calls=0"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
