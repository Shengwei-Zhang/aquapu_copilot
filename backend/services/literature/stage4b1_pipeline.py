"""Thin Stage 4B-1 orchestration: preflight → Stages 2–4A → LLM suggestions."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import uuid
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.literature_stage4b1 import (
    PreflightStatus,
    Stage4B1DocKind,
    Stage4B1Report,
)
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.budget import ProviderBudgetExceeded
from backend.services.literature.corpus_manifest import (
    load_literature_v2_config,
    read_manifest,
)
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage2_pipeline import (
    Stage2PipelineService,
    validate_stage2_artifact_set,
)
from backend.services.literature.stage3a_pipeline import (
    Stage3APipelineService,
    _build_validation_context,
    _load_stage2_artifacts,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3b_pipeline import Stage3BPipelineService
from backend.services.literature.stage3c_pipeline import Stage3CPipelineService
from backend.services.literature.stage4a_pipeline import Stage4APipelineService
from backend.services.literature.stage4b1_llm_review import (
    generate_llm_review_artifacts,
    llm_review_artifacts_stale,
)
from backend.services.literature.stage4b1_preflight import run_native_text_preflight

BASELINE_DOC = "LIT-1424950D5CED"
PRIOR_BILLABLE_FLOOR = {
    "PAT-666252D84970": {
        # Cumulative floor after Stage3C/4A success + LLM-review context overflow.
        # Must not reset below archived ledger (34 calls / 221857 output).
        "provider_calls": 34,
        "input_tokens": 290929,
        "output_tokens": 221857,
        "cache_hits": 9,
    },
    "THS-EF260825E03E": {
        # After Stage2 section_map duplicate-id / depth-cap resume (keep ledger floor).
        "provider_calls": 16,
        "input_tokens": 98695,
        "output_tokens": 195316,
        "cache_hits": 1,
    },
}

PATENT_OUTPUT_BUDGET = {
    "original_budget": 80_000,
    "approved_extension": 40_000,
    # Further approved extensions to finish Stage 3A→4A after mid-pipeline blocks.
    "second_approved_extension": 160_000,
    "third_approved_extension": 120_000,
    "cumulative_limit": 400_000,
}

THESIS_HARD_LIMITS = {
    "provider_calls": 200,
    "input_tokens": 7_000_000,
    "output_tokens": 2_500_000,
}
THESIS_RECOVERY_APPROVAL_DOCUMENT_ID = "THS-EF260825E03E"
DOCUMENT_BUDGET_APPROVAL_VERSION = "stage4b1-document-budget-v1"
DOCUMENT_BUDGET_APPROVAL_REVISION_2_VERSION = (
    "stage4b1-document-budget-stage3a-completion-r2"
)
DOCUMENT_BUDGET_APPROVAL_REVISION_2_FILENAME = (
    "budget_approval_stage3a_completion_r2.json"
)
DOCUMENT_BUDGET_APPROVAL_LOCAL_PROJECTION_V2_VERSION = (
    "stage4b1-document-budget-stage3a-local-projection-v2"
)
DOCUMENT_BUDGET_APPROVAL_LOCAL_PROJECTION_V2_FILENAME = (
    "budget_approval_stage3a_local_projection_v2.json"
)
DOWNSTREAM_BUDGET_PLAN_VERSION = "stage4b1-downstream-budget-plan-v1"


def build_dynamic_budget_plan(
    current: dict[str, int],
    estimated_remaining: dict[str, int],
    *,
    hard_limits: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Apply the approved cumulative headroom formula without resetting usage."""

    limits = hard_limits or THESIS_HARD_LIMITS
    proposed = {
        "provider_calls": int(current.get("provider_calls") or 0)
        + math.ceil(int(estimated_remaining.get("provider_calls") or 0) * 1.30)
        + 5,
        "input_tokens": int(current.get("input_tokens") or 0)
        + math.ceil(int(estimated_remaining.get("input_tokens") or 0) * 1.30),
        "output_tokens": int(current.get("output_tokens") or 0)
        + math.ceil(int(estimated_remaining.get("output_tokens") or 0) * 1.50),
    }
    exceeded = [
        key for key, value in proposed.items() if value > int(limits[key])
    ]
    return {
        "status": "budget_plan_exceeded" if exceeded else "approved",
        "current": dict(current),
        "estimated_remaining": dict(estimated_remaining),
        "proposed_limits": proposed,
        "hard_limits": dict(limits),
        "exceeded_dimensions": exceeded,
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = payload.model_dump(mode="json") if hasattr(payload, "model_dump") else payload
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _remaining(budget: RealAPIBudget, used: dict[str, int]) -> RealAPIBudget | None:
    calls = budget.max_billable_calls - used["provider_calls"]
    inp = budget.max_input_tokens - used["input_tokens"]
    out = budget.max_output_tokens - used["output_tokens"]
    if calls <= 0 or inp <= 0 or out <= 0:
        return None
    return RealAPIBudget(
        max_billable_calls=calls,
        max_input_tokens=inp,
        max_output_tokens=out,
    )


def _load_document_budget_approval(
    *,
    document_id: str,
    output_dir: Path,
    stage3a_dir: Path,
) -> dict[str, Any] | None:
    """Load the latest valid, document-scoped thesis recovery approval."""

    if document_id != THESIS_RECOVERY_APPROVAL_DOCUMENT_ID:
        return None
    local_v2_path = (
        output_dir / DOCUMENT_BUDGET_APPROVAL_LOCAL_PROJECTION_V2_FILENAME
    )
    revision_path = output_dir / DOCUMENT_BUDGET_APPROVAL_REVISION_2_FILENAME
    path = (
        local_v2_path
        if local_v2_path.is_file()
        else revision_path
        if revision_path.is_file()
        else output_dir / "budget_approval.json"
    )
    if not path.is_file():
        return None
    try:
        approval = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    is_revision_2 = (
        approval.get("budget_version")
        == DOCUMENT_BUDGET_APPROVAL_REVISION_2_VERSION
    )
    is_local_projection_v2 = (
        approval.get("budget_version")
        == DOCUMENT_BUDGET_APPROVAL_LOCAL_PROJECTION_V2_VERSION
    )
    plan_path = stage3a_dir / (
        str(approval.get("runtime_plan_artifact"))
        if is_local_projection_v2
        else
        "stage3a_completeness_audit_runtime_replan.json"
        if is_revision_2
        else "stage3a_completeness_audit_plan.json"
    )
    validation_path = stage3a_dir / "stage3a_checkpoint_revalidation.json"
    expected = {
        "document_id": document_id,
        "approval_status": "approved",
        "effective_scope": (
            "stage3a_completion_only"
            if is_revision_2 or is_local_projection_v2
            else "stage4b1_recovery"
        ),
        "budget_version": (
            DOCUMENT_BUDGET_APPROVAL_LOCAL_PROJECTION_V2_VERSION
            if is_local_projection_v2
            else DOCUMENT_BUDGET_APPROVAL_REVISION_2_VERSION
            if is_revision_2
            else DOCUMENT_BUDGET_APPROVAL_VERSION
        ),
    }
    if any(approval.get(key) != value for key, value in expected.items()):
        return None
    if not plan_path.is_file() or not validation_path.is_file():
        return None
    plan_hash_field = (
        "runtime_exact_plan_sha256"
        if is_revision_2 or is_local_projection_v2
        else "local_v3_audit_plan_sha256"
    )
    if approval.get(plan_hash_field) != _sha256_file(plan_path):
        return None
    if approval.get("checkpoint_revalidation_sha256") != _sha256_file(
        validation_path
    ):
        return None
    caps = approval.get("approved_cumulative_cap") or {}
    ceilings = approval.get("absolute_token_ceiling") or {}
    approval_hash_gate_mode = "approval_baseline"
    if is_local_projection_v2:
        previous_path = (
            output_dir / DOCUMENT_BUDGET_APPROVAL_REVISION_2_FILENAME
        )
        spent = approval.get("current_spent_at_approval") or {}
        supersedes = approval.get("supersedes") or {}
        allowed_units = set(approval.get("approved_provider_unit_ids") or [])
        expected_units = {
            "AUDIT-CTX-911C7A89B84CFD8B4E62",
            "AUDIT-CTX-8C1599DD0AFD3020B416",
            "AUDIT-CTX-7DE62241F5E3B205B51C",
        }
        hash_files = {
            "proposal_sha256": plan_path,
            "ledger_sha256": output_dir / "billable_budget_ledger.json",
            "routing_usage_sha256": stage3a_dir.parent / "routing_usage.csv",
            "audit_progress_sha256": (
                stage3a_dir / "stage3a_completeness_audit_progress.json"
            ),
        }
        baseline_hashes_match = all(
            file_path.is_file()
            and approval.get(field) == _sha256_file(file_path)
            for field, file_path in hash_files.items()
        )
        if (
            str(approval.get("runtime_plan_artifact"))
            != "stage3a_completeness_audit_replan_proposal.json"
            or not previous_path.is_file()
            or supersedes.get("artifact_sha256")
            != _sha256_file(previous_path)
            or int(caps.get("provider_calls") or 0) != 400
            or int(caps.get("input_tokens") or 0) != 5_800_000
            or int(caps.get("output_tokens") or 0) != 2_000_000
            or int(spent.get("provider_calls") or 0) != 386
            or int(spent.get("input_tokens") or 0) != 5_672_879
            or int(spent.get("output_tokens") or 0) != 1_678_051
            or int(approval.get("approved_semantic_audit_units") or 0) != 55
            or int(approval.get("remaining_python_covered_units") or 0) != 100
            or int(approval.get("remaining_provider_units") or 0) != 3
            or allowed_units != expected_units
            or not bool(approval.get("strict_one_billable_call_per_unit"))
        ):
            return None
        if not baseline_hashes_match:
            try:
                progress = json.loads(
                    (
                        stage3a_dir
                        / "stage3a_completeness_audit_progress.json"
                    ).read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                return None
            completed = progress.get("completed_units") or {}
            unit_approvals = {
                str(row.get("audit_unit_id")): row
                for row in approval.get("approved_provider_units") or []
            }
            approved_units_complete = all(
                (
                    completed.get(unit_id) or {}
                ).get("status")
                == "provider_completed"
                and (
                    completed.get(unit_id) or {}
                ).get("dependency_hash")
                == (unit_approvals.get(unit_id) or {}).get("dependency_hash")
                and (
                    completed.get(unit_id) or {}
                ).get("route_class")
                == "cross_pack"
                and (
                    completed.get(unit_id) or {}
                ).get("model_name")
                == str(approval.get("approved_resolved_model"))
                and (
                    completed.get(unit_id) or {}
                ).get("thinking_mode")
                == "enabled"
                and (
                    completed.get(unit_id) or {}
                ).get("reasoning_effort")
                == "medium"
                for unit_id in expected_units
            )
            python_completed = sum(
                1
                for row in completed.values()
                if row.get("status") == "python_covered"
            )
            provider_completed = sum(
                1
                for row in completed.values()
                if row.get("status") == "provider_completed"
            )
            post_completion_valid = (
                len(completed) == 155
                and python_completed == 100
                and provider_completed == 55
                and approved_units_complete
                and bool(validate_stage3a_artifact_set(stage3a_dir).get("valid"))
            )
            if not post_completion_valid:
                return None
            approval_hash_gate_mode = "post_stage3a_completed"
    elif is_revision_2:
        previous_path = output_dir / "budget_approval.json"
        prior = approval.get("previous_cumulative_limit") or {}
        spent = approval.get("current_spent_at_approval") or {}
        allowance = approval.get("approved_incremental_allowance") or {}
        supersedes = approval.get("supersedes") or {}
        if (
            not previous_path.is_file()
            or supersedes.get("artifact_sha256")
            != _sha256_file(previous_path)
            or int(prior.get("provider_calls") or 0) != 370
            or int(caps.get("provider_calls") or 0) != 400
            or int(caps.get("input_tokens") or 0) != 5_800_000
            or int(caps.get("output_tokens") or 0) != 2_000_000
            or int(ceilings.get("input_tokens") or 0) != 7_000_000
            or int(ceilings.get("output_tokens") or 0) != 2_500_000
            or int(spent.get("provider_calls") or 0) != 359
            or int(spent.get("input_tokens") or 0) != 5_223_467
            or int(spent.get("output_tokens") or 0) != 1_619_653
            or int(allowance.get("provider_calls") or 0) != 41
            or int(allowance.get("input_tokens") or 0) != 576_533
            or int(allowance.get("output_tokens") or 0) != 380_347
            or int(approval.get("approved_semantic_audit_units") or 0) != 94
            or int(approval.get("remaining_python_covered_units") or 0) != 10
            or int(approval.get("remaining_provider_units") or 0) != 27
            or int(approval.get("repair_reserve_calls") or 0) != 14
        ):
            return None
    elif (
        int(approval.get("previous_absolute_call_cap") or 0) != 200
        or
        int(caps.get("provider_calls") or 0) != 370
        or int(caps.get("input_tokens") or 0) != 5_500_000
        or int(caps.get("output_tokens") or 0) != 2_250_000
        or int(ceilings.get("input_tokens") or 0) != 7_000_000
        or int(ceilings.get("output_tokens") or 0) != 2_500_000
    ):
        return None
    if not is_revision_2 and not is_local_projection_v2:
        spent = approval.get("current_spent_at_approval") or {}
        allowance = approval.get("approved_incremental_allowance") or {}
        if (
            int(spent.get("provider_calls") or 0) != 292
            or int(allowance.get("provider_calls") or 0) != 78
            or int(approval.get("approved_semantic_audit_units") or 0) != 56
            or int(caps["provider_calls"]) - int(spent["provider_calls"]) != 78
            or approval.get("configuration_version")
            != "ths-local-v3-recovery-v1"
        ):
            return None
    return {
        **approval,
        "artifact_path": path.as_posix(),
        "artifact_sha256": _sha256_file(path),
        "hash_gate_mode": approval_hash_gate_mode,
    }


class Stage4B1PipelineService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def output_dir(self, document_id: str, mode: str = "real") -> Path:
        root = self.settings.project_root / "data/real_data/literature/10_stage4b1/documents"
        return root / mode / document_id

    def _entry(self, document_id: str) -> Any:
        entries = read_manifest(self.settings.literature_v2_manifest_path)
        matches = [e for e in entries if e.document_id == document_id]
        if len(matches) != 1:
            raise ValueError(f"manifest entry not found: {document_id}")
        return matches[0]

    def _pdf_path(self, document_id: str) -> Path:
        entry = self._entry(document_id)
        return Path(self.settings.literature_v2_corpus_root) / str(entry.relative_path)

    def _kind(self, document_id: str) -> Stage4B1DocKind:
        entry = self._entry(document_id)
        if entry.document_type.value == "patent":
            return Stage4B1DocKind.PATENT_ZH
        return Stage4B1DocKind.THESIS_ZH

    def _budget(
        self,
        kind: Stage4B1DocKind,
        *,
        document_id: str | None = None,
        raise_input_for_split: bool = False,
    ) -> RealAPIBudget:
        if kind == Stage4B1DocKind.PATENT_ZH:
            max_input = 350_000 if raise_input_for_split else 300_000
            return RealAPIBudget(
                max_billable_calls=55,
                max_input_tokens=max_input,
                max_output_tokens=PATENT_OUTPUT_BUDGET["cumulative_limit"],
            )
        del document_id
        # Absolute thesis safety limits. A run receives a smaller dynamic plan
        # once cumulative usage and remaining work have been estimated.
        return RealAPIBudget(
            max_billable_calls=THESIS_HARD_LIMITS["provider_calls"],
            max_input_tokens=THESIS_HARD_LIMITS["input_tokens"],
            max_output_tokens=THESIS_HARD_LIMITS["output_tokens"],
        )

    def _estimate_remaining_usage(
        self,
        document_id: str,
        *,
        document_approval: dict[str, Any] | None = None,
    ) -> dict[str, int]:
        stage3a_dir = (
            self.settings.literature_v2_stage3a_root
            / "real"
            / document_id
        )
        progress_path = stage3a_dir / "stage3a_completeness_audit_progress.json"
        plan_path = stage3a_dir / "stage3a_completeness_audit_plan.json"
        runtime_plan_path = (
            stage3a_dir
            / str(
                (
                    document_approval or {}
                ).get(
                    "runtime_plan_artifact",
                    "stage3a_completeness_audit_runtime_replan.json",
                )
            )
        )
        split_plan_path = (
            stage3a_dir
            / "stage3a_completeness_split_recovery_plan.json"
        )
        try:
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            progress = {}
        try:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            plan = {}
        try:
            runtime_plan = json.loads(
                runtime_plan_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            runtime_plan = {}
        if runtime_plan:
            completed = progress.get("completed_units") or {}
            remaining_units = [
                unit
                for unit in runtime_plan.get("units") or []
                if unit.get("status") == "provider_required"
                and unit.get("reuse_status")
                not in {"exact", "revalidated_legacy"}
                and not (
                    (
                        completed.get(str(unit.get("audit_unit_id"))) or {}
                    ).get("dependency_hash")
                    == unit.get("dependency_hash")
                    and (
                        completed.get(str(unit.get("audit_unit_id"))) or {}
                    ).get("response")
                    is not None
                )
            ]
            average_output = int(
                runtime_plan.get("average_output_tokens") or 8_192
            )
            try:
                split_plan = json.loads(
                    split_plan_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                split_plan = {}
            if (
                split_plan.get("runtime_exact_plan_sha256")
                == _sha256_file(runtime_plan_path)
                and int(
                    split_plan.get("remaining_parent_provider_units") or 0
                )
                == len(remaining_units)
                and int(split_plan.get("estimated_provider_calls") or 0) > 0
            ):
                return {
                    "provider_calls": int(
                        split_plan["estimated_provider_calls"]
                    ),
                    "input_tokens": int(
                        split_plan.get("estimated_input_tokens") or 0
                    ),
                    "output_tokens": int(
                        split_plan.get("estimated_output_tokens") or 0
                    ),
                }
            return {
                "provider_calls": len(remaining_units),
                "input_tokens": sum(
                    int(unit.get("estimated_input_tokens") or 0)
                    for unit in remaining_units
                ),
                "output_tokens": len(remaining_units) * average_output,
            }
        provider_required = int(progress.get("provider_required_units") or 0)
        completed_provider = sum(
            1
            for entry in (progress.get("completed_units") or {}).values()
            if entry.get("status") == "provider_completed"
        )
        remaining_calls = max(0, provider_required - completed_provider)
        if not progress:
            remaining_calls = int(plan.get("estimated_remaining_calls") or 1)
        average_input = int(
            progress.get("average_input_tokens")
            or plan.get("average_input_tokens")
            or 12_000
        )
        average_output = int(
            progress.get("average_output_tokens")
            or plan.get("average_output_tokens")
            or 4_000
        )
        return {
            "provider_calls": remaining_calls,
            "input_tokens": int(
                (plan.get("estimated_remaining_input_tokens") or 0)
                if not progress
                else remaining_calls * average_input
            )
            or remaining_calls * average_input,
            "output_tokens": int(
                (plan.get("estimated_remaining_output_tokens") or 0)
                if not progress
                else remaining_calls * average_output
            )
            or remaining_calls * average_output,
        }

    def _dependency_status(self, document_id: str, out: Path) -> dict[str, Any]:
        stage3a_dir = (
            self.settings.literature_v2_stage3a_root / "real" / document_id
        )
        stage3a_validation = validate_stage3a_artifact_set(stage3a_dir)
        stage3a_stale = not bool(stage3a_validation.get("valid"))
        stage3c_package = (
            self.settings.literature_v2_stage3c_root
            / "real"
            / document_id
            / "normalized_document_package.json"
        )
        review_stale = llm_review_artifacts_stale(
            stage3c_package_path=stage3c_package,
            report_path=out / "llm_review_report.json",
        )
        stale = {
            "stage3a_final_candidates": stage3a_stale,
            "stage3b_resolution": stage3a_stale,
            "stage3c_normalized_package": stage3a_stale,
            "llm_review_suggestions": stage3a_stale or review_stale,
            "llm_provisional_package": stage3a_stale or review_stale,
            "review_workbook": stage3a_stale or review_stale,
        }
        payload = {
            "document_id": document_id,
            "status": "stale" if any(stale.values()) else "current",
            "stale_artifacts": stale,
            "stage3a_validation_issues": stage3a_validation.get("issues") or [],
            "note": (
                "Stale artifacts are not human-review inputs and will be rebuilt "
                "after upstream dependency hashes validate."
            ),
        }
        _write_json(out / "artifact_dependency_status.json", payload)
        return payload

    def _archive_failed_stage3a_before_local_v2(
        self,
        *,
        document_id: str,
        approval_sha256: str,
    ) -> dict[str, Any]:
        stage3a_dir = (
            self.settings.literature_v2_stage3a_root / "real" / document_id
        )
        archive_dir = (
            stage3a_dir / "lineage" / "pre_local_projection_v2_failed"
        )
        manifest_path = archive_dir / "archive_manifest.json"
        if manifest_path.is_file():
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError(
                    "Stage 3A lineage archive manifest must be an object"
                )
            return loaded
        archive_dir.mkdir(parents=True, exist_ok=True)
        names = (
            "extraction_candidates.jsonl",
            "extraction_issues.jsonl",
            "extraction_coverage.json",
            "usage_report.json",
            "stage3a_report.json",
            "stage3a_checkpoint.json",
            "stage3a_batch_progress.json",
            "stage3a_completeness_audit_progress.json",
            "stage3a_completeness_audit_runtime_replan.json",
            "stage3a_completeness_audit_replan_proposal.json",
            "stage3a_completeness_plan_mismatch.json",
        )
        hashes: dict[str, str] = {}
        for name in names:
            source = stage3a_dir / name
            if not source.is_file():
                continue
            destination = archive_dir / name
            temporary = destination.with_name(f".{destination.name}.tmp")
            shutil.copy2(source, temporary)
            temporary.replace(destination)
            hashes[name] = _sha256_file(destination)
        payload = {
            "document_id": document_id,
            "status": "historical_failed_stage3a_archived",
            "approval_sha256": approval_sha256,
            "files": hashes,
        }
        _write_json(manifest_path, payload)
        return payload

    def _stage3a_completion_gate(
        self,
        *,
        document_id: str,
        stage3a_result: Any,
        expected_python_units: int = 99,
        expected_provider_units: int = 56,
    ) -> dict[str, Any]:
        stage3a_dir = Path(stage3a_result.output_dir)
        artifact_validation = validate_stage3a_artifact_set(stage3a_dir)
        candidates: list[dict[str, Any]] = []
        for line in (
            stage3a_dir / "extraction_candidates.jsonl"
        ).read_text(encoding="utf-8").splitlines():
            if line.strip():
                candidates.append(json.loads(line))
        candidate_ids = [str(row.get("candidate_id") or "") for row in candidates]
        payload_by_id: dict[str, str] = {}
        payload_conflicts: set[str] = set()
        for row in candidates:
            candidate_id = str(row.get("candidate_id") or "")
            payload_hash = hashlib.sha256(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            prior = payload_by_id.setdefault(candidate_id, payload_hash)
            if prior != payload_hash:
                payload_conflicts.add(candidate_id)

        stage2_dir = (
            self.settings.literature_v2_stage2_root / "real" / document_id
        )
        ctx = _build_validation_context(
            document_id, _load_stage2_artifacts(stage2_dir)
        )
        evidence_fields = (
            "evidence_ids",
            "cell_evidence_ids",
            "row_header_evidence_ids",
            "column_header_evidence_ids",
        )
        invalid_evidence = {
            evidence_id
            for row in candidates
            for field in evidence_fields
            for evidence_id in row.get(field) or []
            if evidence_id not in ctx.evidence
        }
        active_table_provenance_invalid = [
            row["candidate_id"]
            for row in candidates
            if row.get("table_id")
            and row.get("validation_status") == "validated"
            and not row.get("cell_evidence_ids")
        ]
        final_disposition_missing = [
            row["candidate_id"]
            for row in candidates
            if not row.get("disposition")
        ]

        audit_progress_path = (
            stage3a_dir / "stage3a_completeness_audit_progress.json"
        )
        try:
            audit_progress = json.loads(
                audit_progress_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            audit_progress = {}
        completed_units = audit_progress.get("completed_units") or {}
        unit_status_counts: dict[str, int] = {}
        route_counts: dict[str, int] = {}
        for entry in completed_units.values():
            status = str(entry.get("status") or "unknown")
            unit_status_counts[status] = unit_status_counts.get(status, 0) + 1
            route = str(entry.get("route_class") or "none")
            route_counts[route] = route_counts.get(route, 0) + 1

        audit_runs = [
            run
            for run in stage3a_result.usage.provider_runs
            if run.route_scenario
            == "literature_pu_extraction_completeness_audit"
            and run.prompt_version
            == "literature-pu-extraction-completeness-audit-v3"
        ]
        successful_provider_runs = [run for run in audit_runs if not run.cache_hit]
        input_values = [
            int(run.input_tokens or 0) for run in successful_provider_runs
        ]
        output_values = [
            int(run.output_tokens or 0) for run in successful_provider_runs
        ]
        route_distribution: dict[str, int] = {}
        for run in successful_provider_runs:
            key = (
                f"{run.model_tier}/{run.thinking_mode}/"
                f"{run.reasoning_effort or 'none'}"
            )
            route_distribution[key] = route_distribution.get(key, 0) + 1

        revalidation_path = stage3a_dir / "stage3a_checkpoint_revalidation.json"
        try:
            revalidation = json.loads(
                revalidation_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            revalidation = {}
        planned_units = int(audit_progress.get("planned_units") or 0)
        valid = all(
            (
                bool(artifact_validation.get("valid")),
                len(candidates) == 626,
                len(candidate_ids) == len(set(candidate_ids)),
                not payload_conflicts,
                not invalid_evidence,
                not active_table_provenance_invalid,
                not final_disposition_missing,
                planned_units == 155,
                len(completed_units) == 155,
                int(audit_progress.get("python_covered_units") or 0)
                == expected_python_units,
                int(audit_progress.get("provider_required_units") or 0)
                == expected_provider_units,
                int(revalidation.get("stale_partial_artifact_payloads_ignored") or 0)
                == 272,
            )
        )
        return {
            "valid": valid,
            "artifact_validator": artifact_validation,
            "candidate_count": len(candidates),
            "unique_candidate_id_count": len(set(candidate_ids)),
            "same_id_different_payload_count": len(payload_conflicts),
            "final_disposition_missing_count": len(final_disposition_missing),
            "invalid_evidence_reference_count": len(invalid_evidence),
            "active_table_cell_provenance_invalid_count": len(
                active_table_provenance_invalid
            ),
            "stale_partial_payloads_not_promoted": int(
                revalidation.get("stale_partial_artifact_payloads_ignored") or 0
            ),
            "audit_coverage": {
                "planned_units": planned_units,
                "completed_units": len(completed_units),
                "python_covered_units": int(
                    audit_progress.get("python_covered_units") or 0
                ),
                "provider_required_units": int(
                    audit_progress.get("provider_required_units") or 0
                ),
                "unit_status_counts": unit_status_counts,
                "route_class_counts": route_counts,
            },
            "audit_actual_usage": {
                "provider_calls": len(successful_provider_runs),
                "cache_hits": sum(1 for run in audit_runs if run.cache_hit),
                "input_tokens": sum(input_values),
                "output_tokens": sum(output_values),
                "average_input_tokens": (
                    round(sum(input_values) / len(input_values))
                    if input_values
                    else 0
                ),
                "maximum_input_tokens": max(input_values, default=0),
                "average_output_tokens": (
                    round(sum(output_values) / len(output_values))
                    if output_values
                    else 0
                ),
                "maximum_output_tokens": max(output_values, default=0),
                "route_distribution": route_distribution,
            },
        }

    def _downstream_budget_plan(
        self,
        *,
        document_id: str,
        usage_total: dict[str, int],
        budget: RealAPIBudget,
        approval_hash: str | None,
    ) -> dict[str, Any]:
        """Conservatively plan downstream work without executing a provider."""

        stage3a_dir = (
            self.settings.literature_v2_stage3a_root / "real" / document_id
        )
        candidates = [
            json.loads(line)
            for line in (
                stage3a_dir / "extraction_candidates.jsonl"
            ).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        review_candidate_types = {
            "sample_mention",
            "formulation_fact",
            "procedure_step",
            "test_method",
            "measurement",
        }
        potential_rows = [
            row
            for row in candidates
            if row.get("candidate_type") in review_candidate_types
            and row.get("validation_status") == "validated"
        ]
        ambiguous_rows = [
            row
            for row in potential_rows
            if row.get("candidate_type") in {"test_method", "measurement"}
            or row.get("table_id")
            or row.get("cell_evidence_ids")
            or len(row.get("evidence_ids") or []) > 1
            or not row.get("origin_context_pack_id")
            or len(row.get("supporting_context_pack_ids") or []) > 1
        ]
        ambiguous_ids = {str(row["candidate_id"]) for row in ambiguous_rows}
        simple_rows = [
            row
            for row in potential_rows
            if str(row["candidate_id"]) not in ambiguous_ids
        ]
        candidate_type_counts: dict[str, int] = {}
        for row in candidates:
            candidate_type = str(row.get("candidate_type") or "unknown")
            candidate_type_counts[candidate_type] = (
                candidate_type_counts.get(candidate_type, 0) + 1
            )
        orphan_measurements = [
            row
            for row in candidates
            if row.get("candidate_type") == "measurement"
            and "orphan_measurement" in (row.get("issue_codes") or [])
        ]
        review_simple_calls = math.ceil(len(simple_rows) / 4)
        review_ambiguous_calls = math.ceil(len(ambiguous_rows) / 2)
        estimates: dict[str, dict[str, Any]] = {
            "stage3b": {
                "provider_calls": 4,
                "input_tokens": max(100_000, len(candidates) * 400),
                "output_tokens": 32_768,
                "python_only_workload": {
                    "candidate_rows": len(candidates),
                    "sample_candidates": candidate_type_counts.get(
                        "sample_mention", 0
                    ),
                    "formulation_candidates": candidate_type_counts.get(
                        "formulation_fact", 0
                    ),
                    "orphan_measurements_to_resolve": len(
                        orphan_measurements
                    ),
                    "tasks": [
                        "sample/series namespace reconciliation",
                        "relation and linkage validation",
                        "deterministic quarantine for unresolved measurements",
                    ],
                },
                "route_plan": {
                    "flash_disabled": 0,
                    "pro_medium": 4,
                    "pro_high": 0,
                },
            },
            "stage3c": {
                "provider_calls": 3,
                "input_tokens": 150_000,
                "output_tokens": 24_576,
                "python_only_workload": {
                    "normalization_candidate_rows": len(candidates),
                    "tasks": [
                        "unit and field normalization",
                        "derived feature trace invalidation/recomputation",
                        "source-fact preservation checks",
                    ],
                },
                "route_plan": {
                    "flash_disabled": 0,
                    "pro_medium": 3,
                    "pro_high": 0,
                },
            },
            "llm_review": {
                "provider_calls": review_simple_calls + review_ambiguous_calls,
                "input_tokens": (
                    review_simple_calls * 15_000
                    + review_ambiguous_calls * 20_000
                ),
                "output_tokens": (
                    review_simple_calls * 2_048
                    + review_ambiguous_calls * 8_192
                ),
                "potential_review_rows": len(potential_rows),
                "simple_rows": len(simple_rows),
                "ambiguous_rows": len(ambiguous_rows),
                "python_only_workload": {
                    "suggestions_to_revalidate": len(potential_rows),
                    "tasks": [
                        "evidence-ID support validation",
                        "corrected value/code/unit/linkage validation",
                        "risk and extractor/reviewer agreement rollup",
                    ],
                },
                "route_plan": {
                    "flash_disabled": review_simple_calls,
                    "pro_medium": 0,
                    "pro_high": review_ambiguous_calls,
                },
            },
            "workbook": {
                "provider_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "python_only_workload": {
                    "rows": len(potential_rows),
                    "tasks": [
                        "export independent LLM suggestion columns",
                        "preserve pending human review columns",
                        "read-only workbook validation",
                    ],
                },
                "route_plan": {
                    "flash_disabled": 0,
                    "pro_medium": 0,
                    "pro_high": 0,
                },
            },
            "repair_reserve": {
                "provider_calls": 5,
                "input_tokens": 100_000,
                "output_tokens": 40_000,
                "python_only_workload": {
                    "tasks": [
                        "bounded JSON/schema repair",
                        "bounded context split recovery",
                    ]
                },
                "route_plan": {
                    "flash_disabled": 0,
                    "pro_medium": 5,
                    "pro_high": 0,
                },
            },
        }
        totals = {
            key: sum(int(value.get(key) or 0) for value in estimates.values())
            for key in ("provider_calls", "input_tokens", "output_tokens")
        }
        required_cumulative = {
            key: int(usage_total.get(key) or 0) + totals[key]
            for key in totals
        }
        suggested_cumulative = {
            "provider_calls": int(usage_total.get("provider_calls") or 0)
            + math.ceil(totals["provider_calls"] * 1.30)
            + 5,
            "input_tokens": int(usage_total.get("input_tokens") or 0)
            + math.ceil(totals["input_tokens"] * 1.30),
            "output_tokens": int(usage_total.get("output_tokens") or 0)
            + math.ceil(totals["output_tokens"] * 1.50),
        }
        limits = {
            "provider_calls": budget.max_billable_calls,
            "input_tokens": budget.max_input_tokens,
            "output_tokens": budget.max_output_tokens,
        }
        exceeded = [
            key
            for key in required_cumulative
            if required_cumulative[key] > limits[key]
        ]
        return {
            "version": DOWNSTREAM_BUDGET_PLAN_VERSION,
            "document_id": document_id,
            "status": (
                "downstream_budget_plan_exceeded" if exceeded else "approved"
            ),
            "provider_calls_executed_during_planning": 0,
            "current_actual_usage": dict(usage_total),
            "stage_estimates": estimates,
            "bounded_downstream_total": totals,
            "approved_cumulative_limits": limits,
            "minimum_required_cumulative_limits": required_cumulative,
            "suggested_cumulative_limits": suggested_cumulative,
            "exceeded_dimensions": exceeded,
            "budget_approval_sha256": approval_hash,
            "stage3a_candidates_sha256": _sha256_file(
                stage3a_dir / "extraction_candidates.jsonl"
            ),
        }

    def _archive_stale_downstream(
        self,
        *,
        document_id: str,
        output_dir: Path,
    ) -> dict[str, Any]:
        """Copy stale downstream artifacts aside before any deterministic rebuild."""

        stage3a_candidates = (
            self.settings.literature_v2_stage3a_root
            / "real"
            / document_id
            / "extraction_candidates.jsonl"
        )
        dependency = _sha256_file(stage3a_candidates)
        archive = output_dir / "lineage" / f"stale_before_{dependency[:16]}"
        sources = {
            "stage3b": (
                self.settings.literature_v2_stage3b_root / "real" / document_id
            ),
            "stage3c": (
                self.settings.literature_v2_stage3c_root / "real" / document_id
            ),
            "stage4a": (
                self.settings.literature_v2_stage4a_root / "real" / document_id
            ),
        }
        copied: dict[str, list[str]] = {}
        for label, source in sources.items():
            target = archive / label
            if source.is_dir():
                shutil.copytree(source, target, dirs_exist_ok=True)
                copied[label] = sorted(
                    str(path.relative_to(target))
                    for path in target.rglob("*")
                    if path.is_file()
                )
        review_files = (
            "llm_review_suggestions.jsonl",
            "llm_review_issues.jsonl",
            "llm_provisional_document_package.json",
            "llm_review_report.json",
        )
        review_target = archive / "stage4b1_review"
        for name in review_files:
            source = output_dir / name
            if not source.is_file():
                continue
            review_target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, review_target / name)
            copied.setdefault("stage4b1_review", []).append(name)
        manifest = {
            "document_id": document_id,
            "status": "stale_archived",
            "new_stage3a_candidates_sha256": dependency,
            "archive_path": archive.as_posix(),
            "copied_files": copied,
        }
        _write_json(archive / "stale_archive_manifest.json", manifest)
        return manifest

    def baseline_hashes(self) -> dict[str, str]:
        paths = {
            "stage3c": (
                self.settings.literature_v2_stage3c_root
                / "real"
                / BASELINE_DOC
                / "normalized_document_package.json"
            ),
            "stage4a_decisions": (
                self.settings.literature_v2_stage4a_root
                / "real"
                / BASELINE_DOC
                / "review_decisions.jsonl"
            ),
            "stage4a2_package": (
                self.settings.project_root
                / "data/real_data/literature/09_stage4a2/documents/real"
                / BASELINE_DOC
                / "reviewed_reconciled_document_package.json"
            ),
        }
        return {key: _sha256_file(path) for key, path in paths.items() if path.is_file()}

    def run(
        self,
        *,
        document_id: str,
        resume: bool = False,
        allow_real_api: bool = False,
        skip_llm_review: bool = False,
        use_real_llm_review: bool = True,
        stop_after_stage3a: bool = False,
    ) -> Stage4B1Report:
        kind = self._kind(document_id)
        out = self.output_dir(document_id)
        out.mkdir(parents=True, exist_ok=True)
        run_id = f"stage4b1-{uuid.uuid4().hex[:16]}"
        with RunLock(out / "run.lock", run_id):
            return self._run_locked(
                document_id=document_id,
                kind=kind,
                out=out,
                resume=resume,
                allow_real_api=allow_real_api,
                skip_llm_review=skip_llm_review,
                use_real_llm_review=use_real_llm_review,
                stop_after_stage3a=stop_after_stage3a,
            )

    def _prior_usage(self, document_id: str, out: Path) -> dict[str, int]:
        """Cumulative billable usage; never reset below archived prior failures."""

        usage = {
            "provider_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_hits": 0,
        }
        floor = PRIOR_BILLABLE_FLOOR.get(document_id)
        if floor:
            for key, value in floor.items():
                usage[key] = max(usage[key], int(value))
        ledger = out / "billable_budget_ledger.json"
        if ledger.is_file():
            try:
                payload = json.loads(ledger.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                payload = {}
            if isinstance(payload, dict):
                for key in usage:
                    usage[key] = max(usage[key], int(payload.get(key) or 0))
        stage2_usage = (
            self.settings.literature_v2_stage2_root
            / "real"
            / document_id
            / "usage_report.json"
        )
        if stage2_usage.is_file():
            try:
                payload = json.loads(stage2_usage.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                payload = {}
            if isinstance(payload, dict):
                raw_calls = payload.get("real_provider_calls")
                if raw_calls is None:
                    raw_calls = payload.get("provider_calls") or 0
                calls = int(raw_calls)
                usage["provider_calls"] = max(usage["provider_calls"], calls)
                usage["input_tokens"] = max(
                    usage["input_tokens"], int(payload.get("input_tokens") or 0)
                )
                usage["output_tokens"] = max(
                    usage["output_tokens"], int(payload.get("output_tokens") or 0)
                )
                usage["cache_hits"] = max(
                    usage["cache_hits"], int(payload.get("cache_hits") or 0)
                )
        report_path = out / "stage4b1_report.json"
        if report_path.is_file():
            try:
                payload = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                payload = {}
            if isinstance(payload, dict):
                usage["provider_calls"] = max(
                    usage["provider_calls"], int(payload.get("provider_calls") or 0)
                )
                usage["input_tokens"] = max(
                    usage["input_tokens"], int(payload.get("input_tokens") or 0)
                )
                usage["output_tokens"] = max(
                    usage["output_tokens"], int(payload.get("output_tokens") or 0)
                )
                usage["cache_hits"] = max(
                    usage["cache_hits"], int(payload.get("cache_hits") or 0)
                )
        return usage

    def _persist_ledger(self, out: Path, usage_total: dict[str, int]) -> None:
        previous = {}
        ledger = out / "billable_budget_ledger.json"
        if ledger.is_file():
            try:
                previous = json.loads(ledger.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                previous = {}
        merged = {
            key: max(int(usage_total.get(key) or 0), int(previous.get(key) or 0))
            for key in ("provider_calls", "input_tokens", "output_tokens", "cache_hits")
        }
        _write_json(ledger, merged)

    def _run_locked(
        self,
        *,
        document_id: str,
        kind: Stage4B1DocKind,
        out: Path,
        resume: bool,
        allow_real_api: bool,
        skip_llm_review: bool,
        use_real_llm_review: bool,
        stop_after_stage3a: bool,
    ) -> Stage4B1Report:
        before_baseline = self.baseline_hashes()

        config = load_literature_v2_config(self.settings.literature_v2_config)
        preflight = run_native_text_preflight(
            document_id=document_id,
            pdf_path=self._pdf_path(document_id),
            quality_config=config.page_quality,
        )
        _write_json(out / "native_text_preflight.json", preflight)
        if preflight.status != PreflightStatus.READY:
            return Stage4B1Report(
                document_id=document_id,
                document_kind=kind,
                status="unsupported_for_current_pilot",
                source_hash=str(preflight.details.get("source_hash") or ""),
                page_count=preflight.page_count,
                total_native_characters=preflight.total_native_characters,
                provider_calls=0,
                ocr_calls=0,
                errors=list(preflight.issues),
                details={"preflight": preflight.model_dump(mode="json")},
            )

        if not allow_real_api:
            return Stage4B1Report(
                document_id=document_id,
                document_kind=kind,
                status="partial",
                source_hash=str(preflight.details.get("source_hash") or ""),
                page_count=preflight.page_count,
                total_native_characters=preflight.total_native_characters,
                provider_calls=0,
                ocr_calls=0,
                errors=["allow_real_api required for Stage 4B-1 end-to-end run"],
                details={"preflight": preflight.model_dump(mode="json")},
            )

        stage_counts: dict[str, Any] = {"preflight": "ready"}
        # Seed with archived prior billable usage so failed attempts stay in the ledger.
        prior = self._prior_usage(document_id, out)
        usage_total = dict(prior)
        self._persist_ledger(out, usage_total)
        stage_counts["prior_billable"] = dict(prior)
        stage_counts["artifact_dependency_status"] = self._dependency_status(
            document_id, out
        )
        stage3a_dir = (
            self.settings.literature_v2_stage3a_root / "real" / document_id
        )
        document_approval = _load_document_budget_approval(
            document_id=document_id,
            output_dir=out,
            stage3a_dir=stage3a_dir,
        )
        if document_approval is not None:
            stage_counts["document_budget_approval"] = document_approval
            if (
                document_approval.get("effective_scope")
                == "stage3a_completion_only"
            ):
                stop_after_stage3a = True
        # Patent Stage3A recovery/split may need the approved raised input ceiling.
        raise_input = kind == Stage4B1DocKind.PATENT_ZH and document_id in PRIOR_BILLABLE_FLOOR
        document_budget = self._budget(
            kind, document_id=document_id, raise_input_for_split=raise_input
        )
        if kind == Stage4B1DocKind.THESIS_ZH:
            estimate = self._estimate_remaining_usage(
                document_id,
                document_approval=document_approval,
            )
            approved_limits: dict[str, int] = (
                {
                    key: int(value)
                    for key, value in (
                        document_approval.get("approved_cumulative_cap") or {}
                    ).items()
                }
                if document_approval is not None
                else THESIS_HARD_LIMITS
            )
            if (
                document_approval is not None
                and document_approval.get("effective_scope")
                == "stage3a_completion_only"
            ):
                required = {
                    key: int(usage_total.get(key) or 0)
                    + int(estimate.get(key) or 0)
                    for key in (
                        "provider_calls",
                        "input_tokens",
                        "output_tokens",
                    )
                }
                exceeded = [
                    key
                    for key, value in required.items()
                    if value > int(approved_limits[key])
                ]
                budget_plan = {
                    "status": (
                        "budget_plan_exceeded"
                        if exceeded
                        else "approved"
                    ),
                    "current": dict(usage_total),
                    "estimated_remaining": dict(estimate),
                    "required_without_unused_reserve": required,
                    "remaining_call_reserve": max(
                        0,
                        int(approved_limits["provider_calls"])
                        - required["provider_calls"],
                    ),
                    "proposed_limits": dict(approved_limits),
                    "hard_limits": dict(approved_limits),
                    "exceeded_dimensions": exceeded,
                }
            else:
                budget_plan = build_dynamic_budget_plan(
                    usage_total,
                    estimate,
                    hard_limits=approved_limits,
                )
            stage_counts["budget_plan"] = budget_plan
            if budget_plan["status"] == "budget_plan_exceeded":
                return self._budget_plan_exceeded(
                    document_id=document_id,
                    kind=kind,
                    preflight=preflight,
                    usage_total=usage_total,
                    stage_counts=stage_counts,
                    plan=budget_plan,
                )
            proposed: dict[str, int] = approved_limits
            if document_approval is None:
                raw_proposed = budget_plan.get("proposed_limits")
                if not isinstance(raw_proposed, dict):
                    raise ValueError("budget plan proposed limits missing")
                proposed = {
                    key: int(value)
                    for key, value in raw_proposed.items()
                }
            document_budget = RealAPIBudget(
                max_billable_calls=int(proposed["provider_calls"]),
                max_input_tokens=int(proposed["input_tokens"]),
                max_output_tokens=int(proposed["output_tokens"]),
            )
        if kind == Stage4B1DocKind.PATENT_ZH:
            wasted = min(
                int(prior.get("output_tokens") or 0),
                PATENT_OUTPUT_BUDGET["original_budget"],
            )
            stage_counts["budget_approval"] = {
                **PATENT_OUTPUT_BUDGET,
                "wasted_output_exhausted_usage": wasted,
                "recovery_available_output": max(
                    0,
                    PATENT_OUTPUT_BUDGET["cumulative_limit"]
                    - int(prior.get("output_tokens") or 0),
                ),
                "max_billable_calls": document_budget.max_billable_calls,
                "max_input_tokens": document_budget.max_input_tokens,
            }

        def _accumulate(result: Any, stage: str) -> None:
            payload = result.json_payload(self.settings.project_root)
            calls = int(
                payload.get("real_provider_calls")
                if payload.get("real_provider_calls") is not None
                else (payload.get("provider_calls") or 0)
            )
            resumed = bool(getattr(result, "resumed", False))
            # Resume returns historical snapshots already covered by the ledger.
            if not resumed:
                usage_total["provider_calls"] += calls
                usage_total["input_tokens"] += int(payload.get("input_tokens") or 0)
                usage_total["output_tokens"] += int(payload.get("output_tokens") or 0)
                usage_total["cache_hits"] += int(payload.get("cache_hits") or 0)
                self._persist_ledger(out, usage_total)
            stage_counts[stage] = {
                "status": payload.get("status"),
                "provider_calls": payload.get("provider_calls"),
                "real_provider_calls": payload.get("real_provider_calls"),
                "resumed": resumed,
            }

        try:
            remaining = _remaining(document_budget, usage_total)
            if remaining is None:
                return self._budget_blocked(
                    document_id, kind, preflight, usage_total, stage_counts, document_budget
                )

            strict_local_v2 = bool(
                document_approval is not None
                and document_approval.get("budget_version")
                == DOCUMENT_BUDGET_APPROVAL_LOCAL_PROJECTION_V2_VERSION
            )
            if strict_local_v2:
                stage2_validation = validate_stage2_artifact_set(
                    self.settings.literature_v2_stage2_root
                    / "real"
                    / document_id
                )
                stage_counts["stage2"] = {
                    "status": (
                        "resumed"
                        if stage2_validation.get("valid")
                        else "failed"
                    ),
                    "provider_calls": 0,
                    "real_provider_calls": 0,
                    "resumed": True,
                    "artifact_validation": stage2_validation,
                }
                if not stage2_validation.get("valid"):
                    return self._fail(
                        document_id,
                        kind,
                        preflight,
                        usage_total,
                        stage_counts,
                        "stage2",
                    )
            else:
                stage2 = Stage2PipelineService(self.settings).run(
                    manifest_path=self.settings.literature_v2_manifest_path,
                    document_id=document_id,
                    mode="real",
                    stop_after="classification",
                    resume=resume,
                    allow_real_api=True,
                    budget=remaining,
                )
                _accumulate(stage2, "stage2")
                if stage2.report.status in {"blocked", "failed"}:
                    return self._fail(
                        document_id,
                        kind,
                        preflight,
                        usage_total,
                        stage_counts,
                        "stage2",
                    )

            remaining = _remaining(document_budget, usage_total)
            if remaining is None:
                return self._budget_blocked(
                    document_id, kind, preflight, usage_total, stage_counts, document_budget
                )
            if strict_local_v2:
                assert document_approval is not None
                stage_counts["stage3a_failed_archive"] = (
                    self._archive_failed_stage3a_before_local_v2(
                        document_id=document_id,
                        approval_sha256=str(
                            document_approval["artifact_sha256"]
                        ),
                    )
                )
                remaining = remaining.model_copy(
                    update={
                        "max_billable_calls": min(
                            remaining.max_billable_calls,
                            int(
                                document_approval.get(
                                    "remaining_provider_units"
                                )
                                or 0
                            ),
                        )
                    }
                )
            strict_approval = (
                document_approval if strict_local_v2 else None
            )
            stage3a = Stage3APipelineService(self.settings).run(
                document_id=document_id,
                mode="real",
                resume=resume,
                allow_real_api=True,
                budget=remaining,
                budget_approval_hash=(
                    str(document_approval["artifact_sha256"])
                    if document_approval is not None
                    else None
                ),
                allow_completeness_repair=False,
                approved_completeness_provider_units=(
                    int(document_approval["approved_semantic_audit_units"])
                    if document_approval is not None
                    else None
                ),
                approved_completeness_plan_sha256=(
                    str(document_approval["runtime_exact_plan_sha256"])
                    if document_approval is not None
                    and document_approval.get("runtime_exact_plan_sha256")
                    else None
                ),
                approved_remaining_provider_units=(
                    int(document_approval["remaining_provider_units"])
                    if document_approval is not None
                    and document_approval.get("remaining_provider_units")
                    is not None
                    else None
                ),
                approved_remaining_python_writes=(
                    int(document_approval["remaining_python_covered_units"])
                    if document_approval is not None
                    and document_approval.get("remaining_python_covered_units")
                    is not None
                    else None
                ),
                approved_completeness_plan_path=(
                    stage3a_dir
                    / str(strict_approval["runtime_plan_artifact"])
                    if strict_approval is not None
                    else None
                ),
                approved_provider_unit_ids=(
                    set(strict_approval["approved_provider_unit_ids"])
                    if strict_approval is not None
                    else None
                ),
                strict_completeness_provider_once=strict_local_v2,
            )
            _accumulate(stage3a, "stage3a")
            if kind == Stage4B1DocKind.PATENT_ZH and "budget_approval" in stage_counts:
                stage_counts["budget_approval"]["recovery_new_usage"] = {
                    "provider_calls": max(
                        0, usage_total["provider_calls"] - int(prior["provider_calls"])
                    ),
                    "input_tokens": max(
                        0, usage_total["input_tokens"] - int(prior["input_tokens"])
                    ),
                    "output_tokens": max(
                        0, usage_total["output_tokens"] - int(prior["output_tokens"])
                    ),
                    "stage3a_status": stage3a.report.status,
                    "stage3a_resumed_batches": bool(
                        (stage3a.output_dir / "stage3a_batch_progress.json").is_file()
                    ),
                }
            if stage3a.report.status == "budget_blocked":
                return self._budget_blocked(
                    document_id,
                    kind,
                    preflight,
                    usage_total,
                    stage_counts,
                    document_budget,
                    error="stage3a budget_blocked: remaining approved output exhausted",
                )
            if stage3a.report.status in {"blocked", "failed"}:
                return self._fail(
                    document_id, kind, preflight, usage_total, stage_counts, "stage3a"
                )

            stage3a_gate = self._stage3a_completion_gate(
                document_id=document_id,
                stage3a_result=stage3a,
                expected_python_units=(
                    int(
                        document_approval.get(
                            "expected_final_python_covered_units",
                            document_approval.get(
                                "remaining_python_covered_units", 61
                            ),
                        )
                    )
                    if document_approval is not None
                    and document_approval.get("effective_scope")
                    == "stage3a_completion_only"
                    else 99
                ),
                expected_provider_units=(
                    int(document_approval["approved_semantic_audit_units"])
                    if document_approval is not None
                    else 56
                ),
            )
            stage_counts["stage3a_completion_gate"] = stage3a_gate
            if not stage3a_gate["valid"]:
                return self._fail(
                    document_id,
                    kind,
                    preflight,
                    usage_total,
                    stage_counts,
                    "stage3a_completion_gate",
                )

            if kind == Stage4B1DocKind.THESIS_ZH:
                downstream_plan = self._downstream_budget_plan(
                    document_id=document_id,
                    usage_total=usage_total,
                    budget=document_budget,
                    approval_hash=(
                        str(document_approval["artifact_sha256"])
                        if document_approval is not None
                        else None
                    ),
                )
                stage_counts["downstream_budget_plan"] = downstream_plan
                _write_json(out / "downstream_budget_plan.json", downstream_plan)
                if stop_after_stage3a:
                    stage_counts["artifact_dependency_status_after_stage3a"] = (
                        self._dependency_status(document_id, out)
                    )
                    report = Stage4B1Report(
                        document_id=document_id,
                        document_kind=kind,
                        status="partial",
                        source_hash=str(
                            preflight.details.get("source_hash") or ""
                        ),
                        page_count=preflight.page_count,
                        total_native_characters=preflight.total_native_characters,
                        provider_calls=usage_total["provider_calls"],
                        input_tokens=usage_total["input_tokens"],
                        output_tokens=usage_total["output_tokens"],
                        cache_hits=usage_total["cache_hits"],
                        mock_calls=0,
                        fallback_calls=0,
                        ocr_calls=0,
                        resumed=bool(stage3a.resumed),
                        resume_new_billable_calls=(
                            0 if stage3a.resumed else None
                        ),
                        stage_counts=stage_counts,
                        errors=[],
                        details={
                            "stop_after": "stage3a",
                            "downstream_provider_calls_executed": 0,
                        },
                        baseline_lit_hashes_unchanged=(
                            before_baseline == self.baseline_hashes()
                        ),
                    )
                    _write_json(out / "stage4b1_report.json", report)
                    return report
                if downstream_plan["status"] != "approved":
                    return self._downstream_budget_plan_exceeded(
                        document_id=document_id,
                        kind=kind,
                        preflight=preflight,
                        usage_total=usage_total,
                        stage_counts=stage_counts,
                        plan=downstream_plan,
                    )
                stage_counts["stale_downstream_archive"] = (
                    self._archive_stale_downstream(
                        document_id=document_id,
                        output_dir=out,
                    )
                )

            remaining = _remaining(document_budget, usage_total)
            if remaining is None:
                return self._budget_blocked(
                    document_id, kind, preflight, usage_total, stage_counts, document_budget
                )
            stage3b = Stage3BPipelineService(self.settings).run(
                document_id=document_id,
                mode="real",
                resume=resume,
                allow_real_api=True,
                budget=remaining,
            )
            _accumulate(stage3b, "stage3b")
            if stage3b.report.status in {"blocked", "failed"}:
                return self._fail(
                    document_id, kind, preflight, usage_total, stage_counts, "stage3b"
                )

            remaining = _remaining(document_budget, usage_total)
            if remaining is None:
                return self._budget_blocked(
                    document_id, kind, preflight, usage_total, stage_counts, document_budget
                )
            stage3c = Stage3CPipelineService(self.settings).run(
                document_id=document_id,
                mode="real",
                resume=resume,
                allow_real_api=True,
                budget=remaining,
            )
            _accumulate(stage3c, "stage3c")
            if stage3c.report.status in {"blocked", "failed"}:
                return self._fail(
                    document_id, kind, preflight, usage_total, stage_counts, "stage3c"
                )
        except ProviderBudgetExceeded as exc:
            return self._budget_blocked(
                document_id,
                kind,
                preflight,
                usage_total,
                stage_counts,
                document_budget,
                error=str(exc),
            )

        stage4a = Stage4APipelineService(self.settings)
        export_report = stage4a.export(document_id=document_id, mode="real")
        workbook = Path(export_report.workbook_path or "")
        validate = stage4a.validate(
            document_id=document_id, workbook=workbook, mode="real"
        )
        stage_counts["stage4a_export"] = {
            "workbook": workbook.as_posix(),
            "valid": validate.get("valid"),
            "provider_calls": 0,
        }

        llm_report: dict[str, Any] = {}
        if not skip_llm_review and workbook.is_file():
            stage3c_pkg = (
                self.settings.literature_v2_stage3c_root
                / "real"
                / document_id
                / "normalized_document_package.json"
            )
            remaining = _remaining(document_budget, usage_total)
            allow_llm = bool(use_real_llm_review and remaining is not None)
            if use_real_llm_review and remaining is None:
                llm_report = {
                    "status": "budget_blocked",
                    "provider_calls": 0,
                    "suggestion_counts": {},
                    "note": "no remaining budget for evidence-bound review",
                }
            else:
                llm_report = generate_llm_review_artifacts(
                    document_id=document_id,
                    workbook_path=workbook,
                    stage3c_package_path=stage3c_pkg,
                    output_dir=out,
                    allow_real_llm=allow_llm,
                    settings=self.settings if allow_llm else None,
                    budget=remaining if allow_llm else None,
                )
                usage_total["provider_calls"] += int(
                    llm_report.get(
                        "current_run_provider_calls",
                        llm_report.get("provider_calls"),
                    )
                    or 0
                )
                usage_total["input_tokens"] += int(
                    llm_report.get(
                        "current_run_input_tokens",
                        llm_report.get("input_tokens"),
                    )
                    or 0
                )
                usage_total["output_tokens"] += int(
                    llm_report.get(
                        "current_run_output_tokens",
                        llm_report.get("output_tokens"),
                    )
                    or 0
                )
                usage_total["cache_hits"] += int(
                    llm_report.get(
                        "current_run_cache_hits",
                        llm_report.get("cache_hits"),
                    )
                    or 0
                )
                self._persist_ledger(out, usage_total)
            stage_counts["llm_review"] = llm_report

        after_baseline = self.baseline_hashes()
        unchanged = before_baseline == after_baseline

        patent_extras: dict[str, Any] = {}
        thesis_extras: dict[str, Any] = {}
        if kind == Stage4B1DocKind.PATENT_ZH:
            patent_extras = {
                "patent_inheritance_status": getattr(
                    stage3c.report, "patent_inheritance_status", None
                ),
                "note": "claims must remain secondary; inheritance edges from Stage 3B",
            }
        else:
            thesis_extras = {
                "experiment_series_count": getattr(
                    stage3b.report, "experiment_series_count", None
                ),
                "note": "multi ExperimentSeries / chapter namespace handled in Stage 3B",
            }

        self._persist_ledger(out, usage_total)
        report = Stage4B1Report(
            document_id=document_id,
            document_kind=kind,
            status="completed" if validate.get("valid") else "partial",
            source_hash=str(preflight.details.get("source_hash") or ""),
            page_count=preflight.page_count,
            total_native_characters=preflight.total_native_characters,
            provider_calls=usage_total["provider_calls"],
            input_tokens=usage_total["input_tokens"],
            output_tokens=usage_total["output_tokens"],
            cache_hits=usage_total["cache_hits"],
            mock_calls=0,
            fallback_calls=0,
            ocr_calls=0,
            resumed=resume,
            workbook_path=workbook.as_posix() if workbook else None,
            workbook_valid=bool(validate.get("valid")),
            llm_suggestion_counts=dict(llm_report.get("suggestion_counts") or {}),
            stage_counts=stage_counts,
            patent_extras=patent_extras,
            thesis_extras=thesis_extras,
            baseline_lit_hashes_unchanged=unchanged,
        )
        _write_json(out / "stage4b1_report.json", report)
        return report

    def resume_check(self, document_id: str) -> Stage4B1Report:
        """Second pass with resume=True; expect zero new billable calls."""

        first = self.output_dir(document_id) / "stage4b1_report.json"
        before_calls = 0
        if first.is_file():
            before_calls = int(
                json.loads(first.read_text(encoding="utf-8")).get("provider_calls") or 0
            )
        report = self.run(
            document_id=document_id,
            resume=True,
            allow_real_api=True,
            skip_llm_review=False,
            use_real_llm_review=True,
        )
        # On resume, stages should not add billable calls; report retained totals.
        report.resume_new_billable_calls = max(0, report.provider_calls - before_calls)
        report.resumed = True
        _write_json(self.output_dir(document_id) / "stage4b1_resume_report.json", report)
        return report

    def _budget_blocked(
        self,
        document_id: str,
        kind: Stage4B1DocKind,
        preflight: Any,
        usage_total: dict[str, int],
        stage_counts: dict[str, Any],
        budget: RealAPIBudget,
        error: str | None = None,
    ) -> Stage4B1Report:
        report = Stage4B1Report(
            document_id=document_id,
            document_kind=kind,
            status="budget_blocked",
            source_hash=str(preflight.details.get("source_hash") or ""),
            page_count=preflight.page_count,
            total_native_characters=preflight.total_native_characters,
            provider_calls=usage_total["provider_calls"],
            input_tokens=usage_total["input_tokens"],
            output_tokens=usage_total["output_tokens"],
            cache_hits=usage_total["cache_hits"],
            ocr_calls=0,
            stage_counts=stage_counts,
            errors=[
                error or "document budget exhausted",
                (
                    "budget="
                    f"calls:{budget.max_billable_calls}/"
                    f"in:{budget.max_input_tokens}/"
                    f"out:{budget.max_output_tokens}"
                ),
                f"used={usage_total}",
            ],
            baseline_lit_hashes_unchanged=True,
        )
        _write_json(self.output_dir(document_id) / "stage4b1_report.json", report)
        return report

    def _budget_plan_exceeded(
        self,
        *,
        document_id: str,
        kind: Stage4B1DocKind,
        preflight: Any,
        usage_total: dict[str, int],
        stage_counts: dict[str, Any],
        plan: dict[str, Any],
    ) -> Stage4B1Report:
        report = Stage4B1Report(
            document_id=document_id,
            document_kind=kind,
            status="budget_plan_exceeded",
            source_hash=str(preflight.details.get("source_hash") or ""),
            page_count=preflight.page_count,
            total_native_characters=preflight.total_native_characters,
            provider_calls=usage_total["provider_calls"],
            input_tokens=usage_total["input_tokens"],
            output_tokens=usage_total["output_tokens"],
            cache_hits=usage_total["cache_hits"],
            mock_calls=0,
            fallback_calls=0,
            ocr_calls=0,
            stage_counts=stage_counts,
            errors=[
                "dynamic cumulative budget plan exceeds absolute safety limit",
                f"exceeded={plan.get('exceeded_dimensions')}",
            ],
            details={"budget_plan": plan},
            baseline_lit_hashes_unchanged=True,
        )
        _write_json(self.output_dir(document_id) / "stage4b1_report.json", report)
        return report

    def _downstream_budget_plan_exceeded(
        self,
        *,
        document_id: str,
        kind: Stage4B1DocKind,
        preflight: Any,
        usage_total: dict[str, int],
        stage_counts: dict[str, Any],
        plan: dict[str, Any],
    ) -> Stage4B1Report:
        report = Stage4B1Report(
            document_id=document_id,
            document_kind=kind,
            status="downstream_budget_plan_exceeded",
            source_hash=str(preflight.details.get("source_hash") or ""),
            page_count=preflight.page_count,
            total_native_characters=preflight.total_native_characters,
            provider_calls=usage_total["provider_calls"],
            input_tokens=usage_total["input_tokens"],
            output_tokens=usage_total["output_tokens"],
            cache_hits=usage_total["cache_hits"],
            mock_calls=0,
            fallback_calls=0,
            ocr_calls=0,
            stage_counts=stage_counts,
            errors=[
                "zero-provider downstream plan exceeds the approved document cap",
                f"exceeded={plan.get('exceeded_dimensions')}",
            ],
            details={"downstream_budget_plan": plan},
            baseline_lit_hashes_unchanged=True,
        )
        _write_json(self.output_dir(document_id) / "stage4b1_report.json", report)
        return report

    def _fail(
        self,
        document_id: str,
        kind: Stage4B1DocKind,
        preflight: Any,
        usage_total: dict[str, int],
        stage_counts: dict[str, Any],
        stage: str,
    ) -> Stage4B1Report:
        self._persist_ledger(self.output_dir(document_id), usage_total)
        report = Stage4B1Report(
            document_id=document_id,
            document_kind=kind,
            status="failed",
            source_hash=str(preflight.details.get("source_hash") or ""),
            page_count=preflight.page_count,
            total_native_characters=preflight.total_native_characters,
            provider_calls=usage_total["provider_calls"],
            input_tokens=usage_total["input_tokens"],
            output_tokens=usage_total["output_tokens"],
            cache_hits=usage_total["cache_hits"],
            ocr_calls=0,
            stage_counts=stage_counts,
            errors=[f"{stage} failed or blocked"],
            baseline_lit_hashes_unchanged=True,
        )
        _write_json(self.output_dir(document_id) / "stage4b1_report.json", report)
        return report
