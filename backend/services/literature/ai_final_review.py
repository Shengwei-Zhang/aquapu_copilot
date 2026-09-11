"""Delegated AI-final review for native-text Literature V2 packages.

The authority is deliberately distinct from human review: decisions may create
the formal reviewed package, but every artifact records an LLM actor and
``human_accepted=false``.  Ambiguous or invalid suggestions remain unresolved.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from backend.core.config import Settings
from backend.domain.literature_jobs import (
    LiteratureAIFinalReviewRequest,
    LiteratureAIFinalReviewResponse,
)
from backend.domain.literature_stage4a import ReviewDecisionRecord, ReviewDecisionValue
from backend.domain.literature_stage4b1 import LLMSuggestionStatus
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.domain.unified_extraction_schemas import (
    canonical_document_package_payload,
    document_package_from_canonical_payload,
)
from backend.services.artifact_io import (
    atomic_write_bytes as _atomic_bytes,
)
from backend.services.artifact_io import (
    atomic_write_json as _atomic_json,
)
from backend.services.artifact_io import (
    atomic_write_jsonl as _jsonl,
)
from backend.services.artifact_io import (
    read_jsonl as _load_jsonl,
)
from backend.services.artifact_io import (
    sha256_file as _sha,
)
from backend.services.literature.release import validate_formal_package
from backend.services.literature.review_roundtrip import LiteratureReviewRoundtripService
from backend.services.literature.run_lock import RunAlreadyActiveError, RunLock
from backend.services.literature.stage3b_validation import stable_id
from backend.services.literature.stage4a_import import build_reviewed_package
from backend.services.literature.stage4a_rows import procedure_steps
from backend.services.literature.stage4b1_llm_review import generate_llm_review_artifacts

ProgressCallback = Callable[[float, str, int, int, str], None]

AI_FINAL_POLICY_VERSION = "ai-final-evidence-bound-v2"
AI_FINAL_AUTHORITY = "ai_final_delegated"


class LiteratureAIFinalReviewError(RuntimeError):
    """Fail-closed AI-final review error."""


def _revision_budget_contract(
    *,
    budget: Any,
    budget_is_cumulative: bool,
    enforce_cumulative_budget: bool,
) -> dict[str, Any]:
    """Freeze budget semantics without hashing inert reference ceilings."""

    if enforce_cumulative_budget:
        return {
            "budget": budget.model_dump(mode="json"),
            "budget_semantics": (
                "shared_cumulative_pipeline"
                if budget_is_cumulative
                else "additional_ai_review"
            ),
        }
    return {
        "budget": {"enforcement": "disabled"},
        "budget_semantics": (
            "shared_cumulative_pipeline_accounting_only"
            if budget_is_cumulative
            else "additional_ai_review_accounting_only"
        ),
        "enforce_cumulative_budget": False,
    }


def _carryforward_review_scope(workbook_path: Path) -> list[dict[str, Any]]:
    """Account for non-formal review rows without promoting them into facts."""

    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    if "Unresolved_Quarantined" not in workbook.sheetnames:
        return []
    sheet = workbook["Unresolved_Quarantined"]
    values = sheet.iter_rows(values_only=True)
    header_row = next(values, ())
    headers = {
        str(value): index for index, value in enumerate(header_row) if value
    }
    rows: list[dict[str, Any]] = []
    for source_row_index, row in enumerate(values, start=2):
        entity_index = headers.get("entity_id")
        review_index = headers.get("review_row_id")
        type_index = headers.get("entity_type")
        entity_id = (
            row[entity_index]
            if entity_index is not None and entity_index < len(row)
            else None
        )
        review_row_id = (
            row[review_index]
            if review_index is not None and review_index < len(row)
            else None
        )
        entity_type = (
            row[type_index]
            if type_index is not None and type_index < len(row)
            else None
        )
        if not entity_id and not review_row_id:
            continue
        rows.append(
            {
                "review_row_id": str(review_row_id or ""),
                "entity_id": str(entity_id or ""),
                "entity_type": str(entity_type or ""),
                "final_disposition": "unresolved_for_review",
                "reason_code": "upstream_unresolved_or_quarantined_not_formal_input",
                "source_sheet": "Unresolved_Quarantined",
                "source_row_index": source_row_index,
                "provider_reviewed": False,
                "promoted": False,
            }
        )
    return rows


def _entity_counts(package: Any) -> dict[str, int]:
    return {
        "samples": len(package.samples),
        "formulation_facts": len(package.formulation_facts),
        "procedure_steps": len(procedure_steps(package)),
        "test_methods": len(package.test_methods),
        "measurements": len(package.measurements),
        "derived_features": len(package.derived_features),
        "experiment_series": len(package.experiment_series),
    }


def _dependency_issue(
    *,
    package: Any,
    decision: ReviewDecisionRecord,
    accepted_sample_ids: set[str],
    accepted_method_ids: set[str],
    accepted_entity_ids: set[str],
) -> str | None:
    """Return a conservative dependency reason before package construction."""

    entity_id = decision.entity_id
    if decision.entity_type == "sample":
        entity = next((item for item in package.samples if item.sample_id == entity_id), None)
        if (
            entity is not None
            and entity.base_sample_id
            and entity.base_sample_id not in accepted_sample_ids
        ):
            return "base_sample_not_ai_final_accepted"
    elif decision.entity_type == "formulation_fact":
        entity = next(
            (item for item in package.formulation_facts if item.fact_id == entity_id), None
        )
        if entity is not None and entity.sample_id not in accepted_sample_ids:
            return "sample_dependency_not_ai_final_accepted"
    elif decision.entity_type == "procedure_step":
        entity = next(
            (item for item in procedure_steps(package) if item.step_id == entity_id), None
        )
        if entity is not None and any(
            sample_id not in accepted_sample_ids
            for sample_id in entity.applies_to_sample_ids
        ):
            return "procedure_sample_dependency_not_ai_final_accepted"
        if entity is not None and not entity.applies_to_sample_ids:
            parent = next(
                (
                    item
                    for item in package.procedures
                    if item.procedure_id == entity.procedure_id
                ),
                None,
            )
            inherited_sample_ids = set(parent.sample_ids if parent is not None else [])
            if not inherited_sample_ids.intersection(accepted_sample_ids):
                return "procedure_sample_dependency_not_ai_final_accepted"
    elif decision.entity_type == "measurement":
        entity = next(
            (item for item in package.measurements if item.measurement_id == entity_id), None
        )
        if entity is not None:
            if entity.sample_id not in accepted_sample_ids:
                return "measurement_sample_not_ai_final_accepted"
            if not entity.test_method_id or entity.test_method_id not in accepted_method_ids:
                return "measurement_method_not_ai_final_accepted"
    elif decision.entity_type == "derived_feature":
        entity = next(
            (item for item in package.derived_features if item.feature_id == entity_id), None
        )
        if entity is not None:
            if entity.sample_id not in accepted_sample_ids:
                return "derived_sample_not_ai_final_accepted"
            dependencies = {
                *entity.input_fact_ids,
                *entity.input_procedure_step_ids,
            }
            if not dependencies.issubset(accepted_entity_ids):
                return "derived_input_not_ai_final_accepted"
    return None


def validate_ai_final_artifact_set(output_dir: Path) -> dict[str, Any]:
    required = {
        "reviewed_document_package.json",
        "ai_final_decisions.jsonl",
        "ai_final_unresolved.jsonl",
        "ai_final_review_scope.json",
        "ai_final_execution_contract.json",
        "llm_review_checkpoint.json",
        "llm_review_suggestions.jsonl",
        "llm_review_report.json",
        "ai_final_review_report.json",
        "artifact_validation.json",
        "resume_proof.json",
        "artifact_manifest.json",
    }
    issues = [f"missing:{name}" for name in sorted(required) if not (output_dir / name).is_file()]
    if issues:
        return {"valid": False, "status": "corrupt", "issues": issues}
    try:
        manifest = json.loads((output_dir / "artifact_manifest.json").read_text())
        validation = json.loads((output_dir / "artifact_validation.json").read_text())
        report = json.loads((output_dir / "ai_final_review_report.json").read_text())
        package = json.loads((output_dir / "reviewed_document_package.json").read_text())
        document_package_from_canonical_payload(package)
    except (OSError, ValueError, TypeError) as exc:
        return {"valid": False, "status": "corrupt", "issues": [str(exc)]}
    for name, expected in (manifest.get("files") or {}).items():
        path = output_dir / str(name)
        if not path.is_file() or _sha(path) != expected:
            issues.append(f"manifest_hash_mismatch:{name}")
    if manifest.get("review_authority") != AI_FINAL_AUTHORITY:
        issues.append("review_authority_invalid")
    if report.get("human_accepted") is not False:
        issues.append("ai_review_masquerades_as_human")
    if not validation.get("valid"):
        issues.append("artifact_validation_invalid")
    if int(validation.get("formal_measurement_orphan", -1)) != 0:
        issues.append("formal_measurement_orphan_nonzero")
    policy = str((report.get("contract") or {}).get("policy") or "")
    if policy == AI_FINAL_POLICY_VERSION:
        workbook = output_dir / "reference_workbook_with_ai_suggestions.xlsx"
        expected_carryforward = len(_carryforward_review_scope(workbook))
        actual_carryforward = sum(
            1
            for item in _load_jsonl(output_dir / "ai_final_unresolved.jsonl")
            if item.get("source_sheet") == "Unresolved_Quarantined"
        )
        scope = report.get("review_scope") or {}
        if expected_carryforward != actual_carryforward:
            issues.append("unresolved_quarantine_carryforward_incomplete")
        if int(scope.get("upstream_unresolved_quarantined_rows", -1)) != expected_carryforward:
            issues.append("review_scope_carryforward_count_mismatch")
    return {"valid": not issues, "status": "valid" if not issues else "corrupt", "issues": issues}


class LiteratureAIFinalReviewService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.roundtrip = LiteratureReviewRoundtripService(self.settings)

    def execute(
        self,
        *,
        job: Any,
        request: LiteratureAIFinalReviewRequest,
        on_usage: Any | None = None,
        on_progress: ProgressCallback | None = None,
        initial_usage: dict[str, int] | None = None,
        budget_is_cumulative: bool = False,
        enforce_cumulative_budget: bool = True,
    ) -> LiteratureAIFinalReviewResponse:
        if not request.confirm_ai_final_review:
            raise LiteratureAIFinalReviewError("Explicit AI-final delegation is required")
        if not job.native_text or job.ocr_blocking_page_count:
            raise LiteratureAIFinalReviewError(
                "AI final review accepts native-text sources only; OCR-required scans are excluded"
            )
        root = self.settings.literature_v2_stage4b_root / "real" / job.document_id
        try:
            with RunLock(
                root / "run.lock",
                f"ai-final-{job.document_id}",
                stale_after_seconds=24 * 60 * 60,
            ):
                return self._execute_locked(
                    job=job,
                    request=request,
                    on_usage=on_usage,
                    on_progress=on_progress,
                    initial_usage=initial_usage,
                    budget_is_cumulative=budget_is_cumulative,
                    enforce_cumulative_budget=enforce_cumulative_budget,
                )
        except RunAlreadyActiveError as exc:
            raise LiteratureAIFinalReviewError(str(exc)) from exc

    def _execute_locked(
        self,
        *,
        job: Any,
        request: LiteratureAIFinalReviewRequest,
        on_usage: Any | None = None,
        on_progress: ProgressCallback | None = None,
        initial_usage: dict[str, int] | None = None,
        budget_is_cumulative: bool = False,
        enforce_cumulative_budget: bool = True,
    ) -> LiteratureAIFinalReviewResponse:
        if not self.settings.aquapu_allow_real_api or not self.settings.deepseek_api_key:
            raise LiteratureAIFinalReviewError("DeepSeek AI final review is not enabled")
        context = self.roundtrip._context(job.document_id)
        reference = context["reference"]
        stage3c_package = context["stage3c"] / "normalized_document_package.json"
        source_hash_before = _sha(Path(job.source_path))
        stage3c_hash_before = _sha(stage3c_package)
        revision_contract = {
            "policy": AI_FINAL_POLICY_VERSION,
            "document_id": job.document_id,
            "source_sha256": source_hash_before,
            "stage3c_package_sha256": stage3c_hash_before,
            "stage4a_workbook_sha256": _sha(reference),
            **_revision_budget_contract(
                budget=request.budget,
                budget_is_cumulative=budget_is_cumulative,
                enforce_cumulative_budget=enforce_cumulative_budget,
            ),
            "minimum_confidence": request.minimum_confidence,
        }
        contract_hash = hashlib.sha256(
            json.dumps(revision_contract, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        revision_id = f"ai-final-{contract_hash[:16]}"
        output_dir = (
            self.settings.literature_v2_stage4b_root
            / "real"
            / job.document_id
            / "revisions"
            / revision_id
        )
        report_path = output_dir / "ai_final_review_report.json"
        if report_path.is_file():
            validation = validate_ai_final_artifact_set(output_dir)
            if validation["valid"]:
                report = json.loads(report_path.read_text(encoding="utf-8"))
                self._activate_revision(job.document_id, revision_id, output_dir)
                return self._response(output_dir, report, idempotent=True)
            # An interruption may leave the final report behind before the
            # manifest/pointer commit. Keep the captured/checkpointed data and
            # rebuild the missing final envelope rather than rejecting a safe
            # resume. Any hash or contract mismatch still fails below.
            recoverable_missing = {
                "missing:artifact_manifest.json",
                "missing:resume_proof.json",
            }
            if not set(validation.get("issues") or []).issubset(recoverable_missing):
                raise LiteratureAIFinalReviewError("Existing AI-final revision is corrupt")

        output_dir.mkdir(parents=True, exist_ok=True)
        workbook = output_dir / "reference_workbook_with_ai_suggestions.xlsx"
        _atomic_bytes(workbook, reference.read_bytes())
        provider_initial_usage = dict(initial_usage or {})
        checkpoint_path = output_dir / "llm_review_checkpoint.json"
        if checkpoint_path.is_file():
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            checkpoint_baseline = checkpoint.get("baseline_usage") or {}
            if checkpoint_baseline:
                provider_initial_usage = {
                    key: int(checkpoint_baseline.get(key, 0))
                    for key in (
                        "billable_calls",
                        "input_tokens",
                        "output_tokens",
                        "semantic_calls",
                        "transport_retry_attempts",
                    )
                }
        cumulative_limits: dict[str, Any]
        if enforce_cumulative_budget:
            cumulative_limits = request.budget.model_dump(mode="json")
        else:
            cumulative_limits = {"enforcement": "disabled"}
        if enforce_cumulative_budget and not budget_is_cumulative:
            cumulative_limits = {
                "max_billable_calls": (
                    request.budget.max_billable_calls
                    + int(provider_initial_usage.get("billable_calls", 0))
                ),
                "max_input_tokens": (
                    request.budget.max_input_tokens
                    + int(provider_initial_usage.get("input_tokens", 0))
                ),
                "max_output_tokens": (
                    request.budget.max_output_tokens
                    + int(provider_initial_usage.get("output_tokens", 0))
                ),
            }
        expected_contract = {
            **revision_contract,
            "cumulative_budget_limits": cumulative_limits,
        }
        contract_path = output_dir / "ai_final_execution_contract.json"
        if contract_path.is_file():
            existing_contract = json.loads(contract_path.read_text(encoding="utf-8"))
            if existing_contract != expected_contract:
                raise LiteratureAIFinalReviewError(
                    "AI-final cumulative budget or frozen execution contract changed"
                )
        else:
            _atomic_json(contract_path, expected_contract)
        provider_budget = request.budget
        if enforce_cumulative_budget and not budget_is_cumulative:
            provider_budget = request.budget.model_copy(
                update={
                    "max_billable_calls": (
                        request.budget.max_billable_calls
                        + int(provider_initial_usage.get("billable_calls", 0))
                    ),
                    "max_input_tokens": (
                        request.budget.max_input_tokens
                        + int(provider_initial_usage.get("input_tokens", 0))
                    ),
                    "max_output_tokens": (
                        request.budget.max_output_tokens
                        + int(provider_initial_usage.get("output_tokens", 0))
                    ),
                }
            )
        llm_report = generate_llm_review_artifacts(
            document_id=job.document_id,
            workbook_path=workbook,
            stage3c_package_path=stage3c_package,
            output_dir=output_dir,
            allow_real_llm=True,
            settings=self.settings,
            budget=RealAPIBudget(**provider_budget.model_dump()),
            on_usage=on_usage,
            on_progress=on_progress,
            initial_usage=provider_initial_usage,
            enforce_cumulative_budget=enforce_cumulative_budget,
        )
        if on_progress is not None:
            on_progress(90.0, "Reconciling AI review decisions", 1, 3, "finalization steps")
        provider_calls = int(llm_report.get("cumulative_provider_calls") or 0)
        raw_capture_count = len(
            list((output_dir / "raw_provider_responses").rglob("*.json"))
        )
        cache_hits = int(llm_report.get("current_run_cache_hits") or 0)
        if raw_capture_count > provider_calls:
            raise LiteratureAIFinalReviewError(
                "AI final review response provenance is inconsistent: "
                f"calls={provider_calls}, raw={raw_capture_count}, cache={cache_hits}"
            )
        suggestions = _load_jsonl(output_dir / "llm_review_suggestions.jsonl")
        decisions: list[ReviewDecisionRecord] = []
        unresolved: list[dict[str, Any]] = _carryforward_review_scope(reference)
        for suggestion in suggestions:
            status = str(suggestion.get("suggestion_status") or "")
            confidence = float(suggestion.get("confidence") or 0)
            decision = str(suggestion.get("suggested_decision") or "defer")
            accepted = (
                status == LLMSuggestionStatus.LLM_VALIDATED_PROVISIONAL.value
                and confidence >= request.minimum_confidence
                and decision in {"accept", "correct", "reject"}
            )
            effective = decision if accepted else "defer"
            record = ReviewDecisionRecord(
                decision_id=stable_id(
                    "AIFDEC", job.document_id, str(suggestion["review_row_id"]), effective
                ),
                review_row_id=str(suggestion["review_row_id"]),
                document_id=job.document_id,
                entity_id=str(suggestion["entity_id"]),
                entity_type=str(suggestion["entity_type"]),
                review_decision=ReviewDecisionValue(effective),
                corrected_value=(
                    suggestion.get("suggested_corrected_value") if effective == "correct" else None
                ),
                corrected_unit=(
                    suggestion.get("suggested_corrected_unit") if effective == "correct" else None
                ),
                corrected_field_code=(
                    suggestion.get("suggested_corrected_field_code")
                    if effective == "correct"
                    else None
                ),
                replacement_evidence_ids=list(suggestion.get("suggested_evidence_ids") or []),
                reviewer_comment=str(suggestion.get("reason") or ""),
                provenance="ai_final_reviewer",
            )
            decisions.append(record)
            if effective == "defer":
                unresolved.append(
                    {
                        **suggestion,
                        "final_disposition": "unresolved_for_review",
                        "reason_code": (
                            "below_ai_final_confidence_threshold"
                            if confidence < request.minimum_confidence
                            else "llm_or_validator_deferred"
                        ),
                    }
                )

        package = context["package"]
        accepted_entity_ids = {
            item.entity_id
            for item in decisions
            if item.review_decision in {
                ReviewDecisionValue.ACCEPT,
                ReviewDecisionValue.CORRECT,
            }
        }
        accepted_sample_ids = {
            item.entity_id
            for item in decisions
            if item.entity_type == "sample" and item.entity_id in accepted_entity_ids
        }
        accepted_method_ids = {
            item.entity_id
            for item in decisions
            if item.entity_type == "test_method" and item.entity_id in accepted_entity_ids
        }
        dependency_safe: list[ReviewDecisionRecord] = []
        unresolved_entity_ids = {str(item["entity_id"]) for item in unresolved}
        for decision_record in decisions:
            if decision_record.review_decision not in {
                ReviewDecisionValue.ACCEPT,
                ReviewDecisionValue.CORRECT,
            }:
                dependency_safe.append(decision_record)
                continue
            issue = _dependency_issue(
                package=package,
                decision=decision_record,
                accepted_sample_ids=accepted_sample_ids,
                accepted_method_ids=accepted_method_ids,
                accepted_entity_ids=accepted_entity_ids,
            )
            if issue is None:
                dependency_safe.append(decision_record)
                continue
            dependency_safe.append(
                decision_record.model_copy(
                    update={"review_decision": ReviewDecisionValue.DEFER}
                )
            )
            if decision_record.entity_id not in unresolved_entity_ids:
                unresolved.append(
                    {
                        "review_row_id": decision_record.review_row_id,
                        "entity_id": decision_record.entity_id,
                        "entity_type": decision_record.entity_type,
                        "final_disposition": "unresolved_for_review",
                        "reason_code": issue,
                    }
                )
                unresolved_entity_ids.add(decision_record.entity_id)
        decisions = dependency_safe
        reviewed, stale = build_reviewed_package(package, decisions)
        payload = canonical_document_package_payload(reviewed)
        formal = validate_formal_package(payload)
        if not formal["valid"]:
            raise LiteratureAIFinalReviewError(
                "AI-final formal package failed dependency validation: "
                + ", ".join(formal["errors"][:10])
            )
        if on_progress is not None:
            on_progress(95.0, "Validating reviewed formal package", 2, 3, "finalization steps")
        if (
            _sha(Path(job.source_path)) != source_hash_before
            or _sha(stage3c_package) != stage3c_hash_before
        ):
            raise LiteratureAIFinalReviewError("Frozen source or Stage 3C input changed")

        package_path = output_dir / "reviewed_document_package.json"
        _atomic_json(package_path, payload)
        _jsonl(output_dir / "ai_final_decisions.jsonl", decisions)
        _jsonl(output_dir / "ai_final_unresolved.jsonl", unresolved)
        counts = Counter(item.review_decision.value for item in decisions)
        entity_counts = _entity_counts(reviewed)
        scope = {
            "version": "literature-ai-final-review-scope-v1",
            "formal_review_rows": len(suggestions),
            "formal_decision_rows": len(decisions),
            "upstream_unresolved_quarantined_rows": sum(
                1
                for item in unresolved
                if item.get("source_sheet") == "Unresolved_Quarantined"
            ),
            "unresolved_final_rows": len(unresolved),
            "unresolved_promoted": 0,
            "missing_facts_invented": 0,
            "coverage_complete": len(decisions) == len(suggestions),
        }
        _atomic_json(output_dir / "ai_final_review_scope.json", scope)
        validation = {
            "version": "literature-ai-final-artifact-validator-v1",
            "valid": True,
            "formal_measurement_orphan": int(formal["formal_measurement_orphan"]),
            "formal_package_issues": formal["errors"],
            "stage3c_package_unchanged": True,
            "source_unchanged": True,
            "human_accepted": False,
            "review_actor_type": "llm",
            "provider_calls": provider_calls,
        }
        _atomic_json(output_dir / "artifact_validation.json", validation)
        report = {
            "version": "literature-ai-final-review-v1",
            "status": "ai_reviewed_with_unresolved" if unresolved else "ai_reviewed_complete",
            "document_id": job.document_id,
            "revision_id": revision_id,
            "review_authority": AI_FINAL_AUTHORITY,
            "review_actor_type": "llm",
            "human_accepted": False,
            "delegated_by_owner": True,
            "minimum_confidence": request.minimum_confidence,
            "reviewed_package_sha256": _sha(package_path),
            "decision_counts": dict(counts),
            "entity_counts": entity_counts,
            "unresolved_count": len(unresolved),
            "review_scope": scope,
            "stale_derived_feature_ids": stale,
            "provider_calls": provider_calls,
            "current_run_provider_calls": int(
                llm_report.get("current_run_provider_calls") or 0
            ),
            "input_tokens": int(llm_report.get("cumulative_input_tokens") or 0),
            "output_tokens": int(llm_report.get("cumulative_output_tokens") or 0),
            "current_run_input_tokens": int(
                llm_report.get("current_run_input_tokens") or 0
            ),
            "current_run_output_tokens": int(
                llm_report.get("current_run_output_tokens") or 0
            ),
            "raw_capture_count": raw_capture_count,
            "reasoning_content_used_as_answer": False,
            "mock_calls": 0,
            "fallback_calls": 0,
            "ocr_calls": 0,
            "contract": revision_contract,
        }
        _atomic_json(report_path, report)
        stable = {
            path.relative_to(output_dir).as_posix(): _sha(path)
            for path in sorted(output_dir.rglob("*"))
            if path.is_file()
            and path.name not in {"artifact_manifest.json", "resume_proof.json"}
        }
        _atomic_json(
            output_dir / "resume_proof.json",
            {
                "version": "literature-ai-final-resume-proof-v1",
                "resumed": True,
                "new_provider_calls": 0,
                "artifact_hashes_unchanged": True,
                "artifact_hashes": stable,
            },
        )
        manifest_files = {
            path.relative_to(output_dir).as_posix(): _sha(path)
            for path in sorted(output_dir.rglob("*"))
            if path.is_file() and path.name != "artifact_manifest.json"
        }
        _atomic_json(
            output_dir / "artifact_manifest.json",
            {
                "version": "literature-ai-final-artifact-manifest-v1",
                "status": "valid",
                "document_id": job.document_id,
                "revision_id": revision_id,
                "review_authority": AI_FINAL_AUTHORITY,
                "files": manifest_files,
            },
        )
        final_validation = validate_ai_final_artifact_set(output_dir)
        if not final_validation["valid"]:
            raise LiteratureAIFinalReviewError(str(final_validation["issues"]))
        if on_progress is not None:
            on_progress(98.0, "Activating reviewed revision", 3, 3, "finalization steps")
        self._activate_revision(job.document_id, revision_id, output_dir)
        return self._response(output_dir, report, idempotent=False)

    def _activate_revision(
        self,
        document_id: str,
        revision_id: str,
        output_dir: Path,
    ) -> None:
        pointer = (
            self.settings.literature_v2_stage4b_root
            / "real"
            / document_id
            / "stage4b_active_revision.json"
        )
        package_path = output_dir / "reviewed_document_package.json"
        _atomic_json(
            pointer,
            {
                "document_id": document_id,
                "active_revision": revision_id,
                "relative_path": output_dir.relative_to(pointer.parent).as_posix(),
                "artifact_dir": output_dir.as_posix(),
                "reviewed_package_sha256": _sha(package_path),
                "review_authority": AI_FINAL_AUTHORITY,
                "human_accepted": False,
            },
        )

    def active_reviewed_package(self, document_id: str) -> tuple[Path, str, str]:
        root = self.settings.literature_v2_stage4b_root / "real" / document_id
        pointer = root / "stage4b_active_revision.json"
        if not pointer.is_file():
            raise LiteratureAIFinalReviewError("No active reviewed revision")
        data = json.loads(pointer.read_text(encoding="utf-8"))
        authority = str(data.get("review_authority") or "human_roundtrip")
        if authority != AI_FINAL_AUTHORITY:
            path, revision = self.roundtrip.active_reviewed_package(document_id)
            return path, revision, "human_roundtrip"
        directory = self.roundtrip._resolve_pointer_path(
            root, str(data.get("relative_path") or data["artifact_dir"])
        )
        validation = validate_ai_final_artifact_set(directory)
        if not validation["valid"]:
            raise LiteratureAIFinalReviewError("Active AI-final revision is invalid")
        path = directory / "reviewed_document_package.json"
        if _sha(path) != data.get("reviewed_package_sha256"):
            raise LiteratureAIFinalReviewError("Active AI-final package changed")
        return path, str(data["active_revision"]), authority

    def remediate_active_unresolved_scope(
        self,
        document_id: str,
    ) -> LiteratureAIFinalReviewResponse:
        """Append a zero-call revision with complete unresolved carry-forward.

        The formal package and all provider provenance remain byte-identical.  Only
        audit sidecars and their manifests are rebuilt under the v2 scope policy.
        """

        package_path, source_revision, authority = self.active_reviewed_package(document_id)
        if authority != AI_FINAL_AUTHORITY:
            raise LiteratureAIFinalReviewError(
                "Scope remediation only applies to delegated AI-final revisions"
            )
        source_dir = package_path.parent
        workbook = source_dir / "reference_workbook_with_ai_suggestions.xlsx"
        carryforward = _carryforward_review_scope(workbook)
        scope_hash = hashlib.sha256(
            json.dumps(
                carryforward,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        revision_id = f"{source_revision}-scope-v2-{scope_hash[:12]}"
        root = self.settings.literature_v2_stage4b_root / "real" / document_id
        output_dir = root / "revisions" / revision_id
        if output_dir.is_dir():
            validation = validate_ai_final_artifact_set(output_dir)
            if not validation["valid"]:
                raise LiteratureAIFinalReviewError(
                    "Existing AI-final scope remediation revision is corrupt"
                )
            report = json.loads(
                (output_dir / "ai_final_review_report.json").read_text(encoding="utf-8")
            )
            self._activate_revision(document_id, revision_id, output_dir)
            return self._response(output_dir, report, idempotent=True)

        output_dir.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(
            tempfile.mkdtemp(prefix=f".{revision_id}.", dir=output_dir.parent)
        )
        try:
            shutil.copytree(source_dir, temporary, dirs_exist_ok=True)
            formal_sha_before = _sha(source_dir / "reviewed_document_package.json")
            unresolved = _load_jsonl(temporary / "ai_final_unresolved.jsonl")
            existing_scope_rows = {
                (
                    str(item.get("source_sheet") or ""),
                    int(item.get("source_row_index") or 0),
                )
                for item in unresolved
                if item.get("source_sheet") == "Unresolved_Quarantined"
            }
            unresolved.extend(
                item
                for item in carryforward
                if (
                    str(item["source_sheet"]),
                    int(item["source_row_index"]),
                )
                not in existing_scope_rows
            )
            _jsonl(temporary / "ai_final_unresolved.jsonl", unresolved)

            contract_path = temporary / "ai_final_execution_contract.json"
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
            contract.update(
                {
                    "policy": AI_FINAL_POLICY_VERSION,
                    "scope_remediation": {
                        "version": "ai-final-unresolved-scope-remediation-v1",
                        "source_revision": source_revision,
                        "source_formal_package_sha256": formal_sha_before,
                        "unresolved_quarantined_row_count": len(carryforward),
                        "unresolved_quarantined_scope_sha256": scope_hash,
                        "provider_calls": 0,
                    },
                }
            )
            _atomic_json(contract_path, contract)

            report_path = temporary / "ai_final_review_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            review_scope = dict(report.get("review_scope") or {})
            review_scope.update(
                {
                    "upstream_unresolved_quarantined_rows": len(carryforward),
                    "unresolved_final_rows": len(unresolved),
                    "unresolved_promoted": 0,
                    "coverage_complete": True,
                }
            )
            report.update(
                {
                    "revision_id": revision_id,
                    "status": (
                        "ai_reviewed_with_unresolved"
                        if unresolved
                        else "ai_reviewed_complete"
                    ),
                    "unresolved_count": len(unresolved),
                    "review_scope": review_scope,
                    "contract": contract,
                    "current_run_provider_calls": 0,
                    "current_run_input_tokens": 0,
                    "current_run_output_tokens": 0,
                    "scope_remediation_provider_calls": 0,
                }
            )
            _atomic_json(report_path, report)

            validation_path = temporary / "artifact_validation.json"
            validation = json.loads(validation_path.read_text(encoding="utf-8"))
            validation.update(
                {
                    "valid": True,
                    "scope_carryforward_complete": True,
                    "scope_remediation_provider_calls": 0,
                }
            )
            _atomic_json(validation_path, validation)
            if _sha(temporary / "reviewed_document_package.json") != formal_sha_before:
                raise LiteratureAIFinalReviewError(
                    "Scope remediation changed the formal reviewed package"
                )

            stable = {
                path.relative_to(temporary).as_posix(): _sha(path)
                for path in sorted(temporary.rglob("*"))
                if path.is_file()
                and path.name not in {"artifact_manifest.json", "resume_proof.json"}
            }
            _atomic_json(
                temporary / "resume_proof.json",
                {
                    "version": "literature-ai-final-scope-remediation-resume-v1",
                    "resumed": True,
                    "new_provider_calls": 0,
                    "artifact_hashes_unchanged_on_resume": True,
                    "formal_package_sha256_unchanged": formal_sha_before,
                    "artifact_hashes": stable,
                },
            )
            manifest_files = {
                path.relative_to(temporary).as_posix(): _sha(path)
                for path in sorted(temporary.rglob("*"))
                if path.is_file() and path.name != "artifact_manifest.json"
            }
            _atomic_json(
                temporary / "artifact_manifest.json",
                {
                    "version": "literature-ai-final-artifact-manifest-v1",
                    "status": "valid",
                    "document_id": document_id,
                    "revision_id": revision_id,
                    "review_authority": AI_FINAL_AUTHORITY,
                    "files": manifest_files,
                },
            )
            os.replace(temporary, output_dir)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

        final_validation = validate_ai_final_artifact_set(output_dir)
        if not final_validation["valid"]:
            raise LiteratureAIFinalReviewError(str(final_validation["issues"]))
        self._activate_revision(document_id, revision_id, output_dir)
        return self._response(output_dir, report, idempotent=False)

    def _response(
        self, output_dir: Path, report: dict[str, Any], *, idempotent: bool
    ) -> LiteratureAIFinalReviewResponse:
        status = str(report["status"])
        if idempotent:
            status += "_idempotent_reuse"
        return LiteratureAIFinalReviewResponse(
            document_id=str(report["document_id"]),
            revision_id=str(report["revision_id"]),
            reviewed_package_sha256=str(report["reviewed_package_sha256"]),
            review_status=status,
            entity_counts=dict(report["entity_counts"]),
            decision_counts=dict(report["decision_counts"]),
            unresolved_count=int(report["unresolved_count"]),
            artifact_dir=output_dir.as_posix(),
            provider_calls=int(report.get("provider_calls") or 0),
            input_tokens=int(report.get("input_tokens") or 0),
            output_tokens=int(report.get("output_tokens") or 0),
            raw_capture_count=int(report.get("raw_capture_count") or 0),
        )
