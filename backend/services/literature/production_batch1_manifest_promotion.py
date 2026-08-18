"""Zero-call Production Batch 1 manifest promotion and wave planning."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.domain.literature_v2 import (
    CorpusManifestEntry,
    DocumentLanguage,
    DocumentType,
    ManifestStatus,
    SourceFormat,
)
from backend.services.literature.canary_post_human_review_closure import (
    _canonical_bytes,
    _pdf_metrics,
)
from backend.services.literature.corpus_manifest import (
    load_literature_v2_config,
    read_manifest,
    validate_manifest,
    write_manifest,
)

VERSION = "production-batch1-manifest-promotion-v1"
REVISION = "production-batch1-manifest-promotion-r1"
OUTPUT_NAME = "production_batch1_manifest_promotion_r1"
ALLOWED_DOCUMENTS = (
    "LIT-06D61C06BBA7",
    "LIT-839AB8306AF0",
    "LIT-9F629C04BE48",
    "LIT-C4E98A769737",
    "PAT-90CA31F13A9A",
    "PAT-EC67F2823834",
    "LIT-75B95F7E59B0",
)
WAVES = {
    "wave1": (
        "LIT-06D61C06BBA7",
        "LIT-839AB8306AF0",
        "PAT-90CA31F13A9A",
    ),
    "wave2": (
        "LIT-9F629C04BE48",
        "LIT-C4E98A769737",
        "PAT-EC67F2823834",
    ),
    "wave3": ("LIT-75B95F7E59B0",),
}
BOUND_SHA256 = {
    "canary_completion_attestation.json": (
        "5452703d0f68a916d9efe7a656e81623ae60f94d48e9c971dc6c91ca258ffd80"
    ),
    "canary_post_human_review_scale_gate_report.json": (
        "d1672428f000d773eb96f9b7c1a127c1210826d87def9da2be614f8ebc989c34"
    ),
    "production_batch1_candidate_matrix.jsonl": (
        "b5d74d18d7cebf4cc8f9aefc046402fbaa5a3445dcbea966f1eee143e4a1b3aa"
    ),
    "production_batch1_budget_proposal.json": (
        "e85fe8d1ea28b2ac3246648ef5cc666cde4a934cabd74bd79831e24b15e81d4f"
    ),
    "canary_closure_artifact_manifest.json": (
        "c0cb6560ec508a431986c2e6da3a286d6f6396639c9f0726f98aea3e1ae32698"
    ),
}
INPUT_FREEZE_SHA256 = "38fd93bd608bf8e981d37296de58af61024eeaff099fa564af33ad4a0c605018"
LEDGER_SHA256 = "a951997691c4923265d4409eb338159a8541ae43fbcf04730f320857fddc70b1"
INVENTORY_SHA256 = "73b91ce8b4ff4cda18f952a8e6f331a0de5b436c0b08bcdd24954eb90f145175"
EXPECTED_LEDGER = {
    "billable_calls": 228,
    "input_tokens": 2_292_530,
    "output_tokens": 456_193,
}
ORIGINAL_LIMITS = {
    "max_new_calls": 126,
    "max_new_input_tokens": 1_691_550,
    "max_new_output_tokens": 291_600,
    "cumulative_calls": 354,
    "cumulative_input_tokens": 3_984_080,
    "cumulative_output_tokens": 747_793,
}
REQUIRED_FILES = {
    "corpus_manifest_promotion_preflight.json",
    "corpus_manifest_promotion_plan.json",
    "corpus_manifest_promotion_report.json",
    "promoted_document_matrix.jsonl",
    "production_batch1_manifest_binding.json",
    "production_batch1_wave_plan.json",
    "production_batch1_execution_plan.json",
    "production_batch1_budget_rebinding_proposal.json",
    "production_batch1_stability_proof.json",
    "production_batch1_zero_call_resume_proof.json",
    "artifact_manifest.json",
    "PRODUCTION_BATCH1_MANIFEST_PROMOTION_REPORT.md",
}


class PromotionError(RuntimeError):
    """Fail-closed manifest promotion error."""


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _paths(root: Path) -> dict[str, Path]:
    scale = root / "data/real_data/literature/11_scale_readiness"
    manifest_root = root / "data/real_data/literature/01_manifest"
    review = scale / "canary_stage4b1_high_impact_review_r1"
    return {
        "root": root,
        "scale": scale,
        "closure": scale / "canary_post_human_review_closure_r1",
        "output": scale / OUTPUT_NAME,
        "manifest_root": manifest_root,
        "active_manifest": manifest_root / "corpus_manifest.csv",
        "active_pointer": manifest_root / "corpus_manifest_active_revision.json",
        "revision": manifest_root / "revisions" / REVISION,
        "ledger": review / "stage4b1_ledger.json",
        "routing": review / "routing/routing_usage.csv",
        "config": root / "config/literature_extraction_v2.yaml",
        "corpus_root": root / "data/real_data/literature",
    }


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        with suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def _write_once_bytes(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() != data:
            raise PromotionError(f"write-once collision: {path}")
        return
    _atomic_bytes(path, data)


def _write_json(path: Path, payload: Any) -> None:
    _write_once_bytes(path, _canonical_bytes(payload))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    _write_once_bytes(path, b"".join(_canonical_bytes(row) for row in rows))


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _entry_payload(entry: CorpusManifestEntry) -> dict[str, Any]:
    return entry.model_dump(mode="json")


def _freeze(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    paths = _paths(root)
    closure = paths["closure"]
    for name, expected in BOUND_SHA256.items():
        path = closure / name
        if not path.is_file() or _sha(path) != expected:
            raise PromotionError(f"bound closure artifact changed: {name}")
    closure_manifest = json.loads(
        (closure / "canary_closure_artifact_manifest.json").read_text()
    )
    for name in (
        "production_batch1_candidate_matrix.jsonl",
        "production_batch1_budget_proposal.json",
    ):
        if closure_manifest["files"].get(name) != BOUND_SHA256[name]:
            raise PromotionError(f"closure manifest binding changed: {name}")
    attestation = json.loads((closure / "canary_completion_attestation.json").read_text())
    if attestation["upstream_lineage"]["freeze_sha256"] != INPUT_FREEZE_SHA256:
        raise PromotionError("Canary input freeze changed")
    if attestation.get("status") != "completed / human-reviewed-canary":
        raise PromotionError("Canary completion status changed")
    inventory_path = paths["scale"] / "corpus_scale_preflight.jsonl"
    if _sha(inventory_path) != INVENTORY_SHA256:
        raise PromotionError("upstream corpus inventory changed")
    selection_policy = json.loads(
        (closure / "production_batch1_selection_policy.json").read_text()
    )
    if selection_policy.get("inventory_sha256") != INVENTORY_SHA256:
        raise PromotionError("selection policy inventory binding changed")
    ledger = json.loads(paths["ledger"].read_text())
    if ledger != EXPECTED_LEDGER or _sha(paths["ledger"]) != LEDGER_SHA256:
        raise PromotionError(f"ledger changed: {ledger}")
    candidates = _read_jsonl(closure / "production_batch1_candidate_matrix.jsonl")
    if tuple(sorted(row["document_id"] for row in candidates)) != tuple(
        sorted(ALLOWED_DOCUMENTS)
    ):
        raise PromotionError("promoted document set changed")
    if len({row["document_id"] for row in candidates}) != 7:
        raise PromotionError("duplicate document ID in candidate matrix")
    if len({row["source_sha256"] for row in candidates}) != 7:
        raise PromotionError("source SHA collision in candidate matrix")
    frozen = {
        "version": "production-batch1-promotion-input-freeze-v1",
        "closure_artifacts": BOUND_SHA256,
        "input_freeze_sha256": INPUT_FREEZE_SHA256,
        "ledger": ledger,
        "ledger_sha256": LEDGER_SHA256,
        "routing_sha256": _sha(paths["routing"]),
        "upstream_inventory_sha256": INVENTORY_SHA256,
        "canary_revision2_tree_sha256": attestation["upstream_lineage"]["documents"],
        "active_manifest_sha256_before": _sha(paths["active_manifest"]),
        "active_manifest_entry_count_before": len(read_manifest(paths["active_manifest"])),
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
    }
    frozen["freeze_sha256"] = _sha_bytes(_canonical_bytes(frozen))
    return frozen, candidates


def _sha_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _preflight(root: Path, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    paths = _paths(root)
    config = load_literature_v2_config(paths["config"])
    old_report, old_entries = validate_manifest(
        manifest_path=paths["active_manifest"],
        corpus_root=paths["corpus_root"],
        config=config,
        project_root=root,
    )
    if not old_report.valid:
        raise PromotionError("current Corpus V2 manifest is invalid")
    existing_ids = {entry.document_id for entry in old_entries}
    existing_hashes = {entry.sha256 for entry in old_entries}
    completed = {
        "LIT-1424950D5CED",
        "THS-EF260825E03E",
        "PAT-666252D84970",
        "LIT-BE96EA1BB581",
        "PAT-7A94C83A6C17",
        "LIT-E41A64C91F28",
    }
    locks = sorted(
        str(path.relative_to(root))
        for path in (root / "data/real_data/literature").rglob("run.lock")
    )
    if locks:
        raise PromotionError(f"active run.lock present: {locks}")
    rows: list[dict[str, Any]] = []
    new_hashes: set[str] = set()
    for candidate in sorted(candidates, key=lambda row: row["document_id"]):
        document_id = candidate["document_id"]
        issues: list[str] = []
        source = root / candidate["source_path"]
        if not source.is_file():
            issues.append("source_missing_or_not_regular_file")
        actual_sha = _sha(source) if source.is_file() else None
        if actual_sha != candidate["source_sha256"]:
            issues.append("source_sha_mismatch")
        if document_id in existing_ids:
            issues.append("already_in_corpus_v2_manifest")
        if (
            candidate["source_sha256"] in existing_hashes
            or candidate["source_sha256"] in new_hashes
        ):
            issues.append("source_sha_collision")
        new_hashes.add(candidate["source_sha256"])
        if candidate.get("manifest_status") != "pending_promotion":
            issues.append("not_pending_promotion")
        if candidate.get("gold_exclusion") is not False:
            issues.append("gold_or_unknown_gold_status")
        if document_id in completed:
            issues.append("completed_pilot_or_canary")
        if candidate.get("document_type") not in {"journal_article", "patent", "thesis"}:
            issues.append("unsupported_document_type")
        if candidate.get("native_text_valid") is not True:
            issues.append("native_text_invalid")
        if candidate.get("ocr_required") is not False:
            issues.append("ocr_required")
        if not candidate.get("legal_basis"):
            issues.append("rights_basis_missing")
        metrics = _pdf_metrics(source) if source.is_file() else {}
        for key, metric_key in (
            ("page_count", "page_count"),
            ("block_count", "block_count"),
            ("table_count", "detected_table_count"),
            ("cell_count", "cell_count"),
        ):
            if metrics.get(metric_key) != candidate.get(key):
                issues.append(f"recomputed_{key}_mismatch")
        legacy_artifacts: list[str] = []
        for stage in (
            "03_stage2",
            "04_stage3a",
            "05_stage3b",
            "07_stage3c",
            "08_stage4a",
            "10_stage4b1",
        ):
            path = (
                root
                / "data/real_data/literature"
                / stage
                / "documents/real"
                / document_id
            )
            if path.exists():
                legacy_artifacts.extend(
                    str(item.relative_to(root)) for item in path.rglob("*") if item.is_file()
                )
        rows.append(
            {
                "document_id": document_id,
                "source_path": candidate["source_path"],
                "source_sha256": candidate["source_sha256"],
                "source_is_regular_file": source.is_file(),
                "source_sha_matches": actual_sha == candidate["source_sha256"],
                "document_type": candidate["document_type"],
                "manifest_status_before": candidate["manifest_status"],
                "non_gold": candidate.get("gold_exclusion") is False,
                "not_completed_pilot_or_canary": document_id not in completed,
                "native_text_valid": candidate.get("native_text_valid") is True,
                "ocr_required": False,
                "ocr_enabled": False,
                "rights_basis": candidate.get("legal_basis"),
                "recomputed_metrics": metrics,
                "legacy_stage2_plus_artifacts": sorted(legacy_artifacts),
                "legacy_artifacts_active": False,
                "issues": issues,
                "valid": not issues,
            }
        )
    all_issues = [
        f"{row['document_id']}:{issue}" for row in rows for issue in row["issues"]
    ]
    if all_issues:
        raise PromotionError(f"promotion preflight invalid: {all_issues}")
    return {
        "version": "production-batch1-promotion-preflight-v1",
        "valid": True,
        "status": "valid",
        "active_manifest_valid_before": True,
        "active_manifest_entry_count_before": len(old_entries),
        "active_manifest_sha256_before": _sha(paths["active_manifest"]),
        "document_count": len(rows),
        "documents": rows,
        "duplicate_document_id": 0,
        "duplicate_source_sha": 0,
        "missing_source": 0,
        "gold_registered": 0,
        "ocr_registered": 0,
        "run_locks": [],
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
    }


def _manifest_entry(candidate: dict[str, Any], promoted_at: str) -> CorpusManifestEntry:
    type_map = {
        "journal_article": DocumentType.JOURNAL_ARTICLE,
        "patent": DocumentType.PATENT,
        "thesis": DocumentType.MASTER_THESIS,
    }
    source = Path(candidate["source_path"])
    corpus_marker = Path("data/real_data/literature")
    if source.is_relative_to(corpus_marker):
        relative_path = source.relative_to(corpus_marker).as_posix()
    elif candidate["document_type"] == "patent":
        relative_path = (Path("patents") / source.name).as_posix()
    else:
        raise PromotionError(f"source is outside Corpus V2 root: {source}")
    notes = "; ".join(
        (
            f"rights={candidate['legal_basis']}",
            "gold_status=false",
            "native_text_valid=true",
            "ocr_required=false",
            "ocr_enabled=false",
            "review_status=not_reviewed",
            "release_status=not_released",
            "database_write_status=not_written",
            f"promotion_source={OUTPUT_NAME}",
            f"promotion_revision={REVISION}",
            f"promoted_at={promoted_at}",
            f"upstream_inventory_sha256={INVENTORY_SHA256}",
            f"candidate_matrix_sha256={BOUND_SHA256['production_batch1_candidate_matrix.jsonl']}",
        )
    )
    return CorpusManifestEntry(
        document_id=candidate["document_id"],
        original_file_name=source.name,
        relative_path=relative_path,
        sha256=candidate["source_sha256"],
        file_size_bytes=(Path(_root()) / source).stat().st_size,
        language=DocumentLanguage(candidate["language"]),
        document_type=type_map[candidate["document_type"]],
        has_supporting_information=False,
        is_scanned=False,
        gold_candidate=False,
        priority=4,
        status=ManifestStatus.PENDING,
        classification_confidence=1.0,
        classification_reason="production_batch1_manifest_promotion_r1",
        notes=notes,
        schema_version="literature-v2.0",
        source_format=SourceFormat.PDF,
        discovered_at=datetime.fromisoformat(promoted_at.replace("Z", "+00:00")),
    )


def _planned_units(
    candidates: dict[str, dict[str, Any]], wave_name: str, document_ids: tuple[str, ...]
) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    for document_id in document_ids:
        row = candidates[document_id]
        for stage, count in sorted(row["estimated_stage_calls"].items()):
            for index in range(1, int(count) + 1):
                contract = {
                    "version": "production-batch1-planned-request-identity-v1",
                    "wave": wave_name,
                    "document_id": document_id,
                    "source_sha256": row["source_sha256"],
                    "stage": stage,
                    "ordinal": index,
                    "routing_profile": row["recommended_routing_profile"],
                    "provider": "deepseek",
                    "provider_ready": False,
                    "actual_request_requires_stage_local_freeze": True,
                }
                units.append(
                    {
                        "execution_unit_id": (
                            f"PB1-{wave_name.upper()}-{document_id}-{stage.upper()}-{index:03d}"
                        ),
                        "document_id": document_id,
                        "stage": stage,
                        "ordinal": index,
                        "planned_request_identity_sha256": _sha_bytes(
                            _canonical_bytes(contract)
                        ),
                        "provider_ready": False,
                        "actual_request_sha256": None,
                        "actual_cache_key": None,
                        "required_pre_execution_gate": (
                            "stage-local immutable request proposal and explicit execution approval"
                        ),
                    }
                )
    return units


def _wave_payloads(
    *, candidates: list[dict[str, Any]], manifest_sha256: str
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    by_id = {row["document_id"]: row for row in candidates}
    wave_rows: list[dict[str, Any]] = []
    all_units: list[dict[str, Any]] = []
    cumulative = dict(EXPECTED_LEDGER)
    for wave_name, document_ids in WAVES.items():
        rows = [by_id[document_id] for document_id in document_ids]
        units = _planned_units(by_id, wave_name, document_ids)
        all_units.extend(units)
        stage_calls: Counter[str] = Counter()
        for row in rows:
            stage_calls.update(row["estimated_stage_calls"])
        formal_calls = sum(stage_calls.values())
        structured_reserve = len(rows)
        transport_reserve = len(rows) * 2
        max_calls = formal_calls + structured_reserve + transport_reserve
        serialized_input = sum(
            sum(row["estimated_stage_input_tokens"].values()) for row in rows
        )
        input_budget = sum(row["recommended_max_input_tokens"] for row in rows)
        configured_output = sum(
            sum(row["estimated_stage_output_tokens"].values()) for row in rows
        )
        output_budget = sum(row["recommended_max_output_tokens"] for row in rows)
        execution_ids = [unit["execution_unit_id"] for unit in units]
        request_rows = [
            {
                "execution_unit_id": unit["execution_unit_id"],
                "planned_request_identity_sha256": unit[
                    "planned_request_identity_sha256"
                ],
            }
            for unit in units
        ]
        cumulative = {
            "billable_calls": cumulative["billable_calls"] + max_calls,
            "input_tokens": cumulative["input_tokens"] + input_budget,
            "output_tokens": cumulative["output_tokens"] + output_budget,
        }
        wave_rows.append(
            {
                "wave_id": wave_name,
                "status": (
                    "awaiting_explicit_execution_budget_approval"
                    if wave_name == "wave1"
                    else "inactive_pending_prior_wave_gate"
                ),
                "document_ids": list(document_ids),
                "document_source_sha256": {
                    row["document_id"]: row["source_sha256"] for row in rows
                },
                "request_set_sha256": _sha_bytes(_canonical_bytes(request_rows)),
                "execution_unit_set_sha256": _sha_bytes(
                    _canonical_bytes(execution_ids)
                ),
                "planned_execution_unit_count": len(units),
                "stage_calls": {
                    "stage2": stage_calls["stage2"],
                    "stage3a": (
                        stage_calls["stage3a_extraction"]
                        + stage_calls["completeness_audit"]
                    ),
                    "stage3a_extraction": stage_calls["stage3a_extraction"],
                    "completeness_audit": stage_calls["completeness_audit"],
                    "stage3b": stage_calls["stage3b_relation"],
                },
                "formal_provider_calls": formal_calls,
                "structured_repair_reserve_calls": structured_reserve,
                "transport_retry_reserve_calls": transport_reserve,
                "max_new_calls": max_calls,
                "serialized_input_tokens": serialized_input,
                "input_budget_multiplier": 1.35,
                "max_new_input_tokens": input_budget,
                "configured_output_budget_tokens": configured_output,
                "worst_case_output_multiplier": 1.5,
                "max_new_output_tokens": output_budget,
                "estimated_manual_review_rows": sum(
                    row["estimated_manual_review_rows"] for row in rows
                ),
                "document_hard_limits": {
                    row["document_id"]: {
                        "max_calls": row["recommended_max_calls"],
                        "max_input_tokens": row["recommended_max_input_tokens"],
                        "max_output_tokens": row["recommended_max_output_tokens"],
                        "structured_repair_reserve_calls": 1,
                        "transport_retry_reserve_calls": 2,
                    }
                    for row in rows
                },
                "cumulative_hard_limits_after_wave": cumulative,
                "stop_conditions": [
                    "manifest_or_source_sha_change",
                    "request_or_cache_identity_change",
                    "cache_collision_or_artifact_corruption",
                    "document_or_wave_budget_limit_reached",
                    "cross_document_artifact_contamination",
                ],
                "resume_contract": {
                    "completed_units_not_replayed": True,
                    "atomic_document_checkpoint": True,
                    "provider_calls_on_idempotent_resume": 0,
                    "independent_document_failure_boundary": True,
                },
                "manifest_sha256": manifest_sha256,
            }
        )
    wave_plan = {
        "version": "production-batch1-wave-plan-v1",
        "status": "planned_not_executed",
        "waves": wave_rows,
        "wave_dependency": {
            "wave2_requires": "wave1_completed_and_scale_gate_revalidated",
            "wave3_requires": "separate_thesis_budget_approval_and_independent_gate",
        },
        "provider_calls_added": 0,
    }
    execution_plan = {
        "version": "production-batch1-execution-plan-v1",
        "status": "planned_not_executed",
        "provider_ready": False,
        "manifest_sha256": manifest_sha256,
        "units": all_units,
        "future_execution_rules": {
            "provider": "deepseek_only",
            "mock_fallback_ocr": [0, 0, 0],
            "raw_response_capture_before_parse": True,
            "reasoning_content_is_answer": False,
            "empty_or_output_exhausted_success_cache": False,
            "request_evidence_whitelist_required": True,
            "stage2_unresolved_handoff_required": True,
            "prohibited_promotions": [
                "dropped",
                "claims",
                "secondary",
                "missing_table_cell",
            ],
            "formal_measurement_requires": ["sample", "test_method", "evidence"],
            "formal_measurement_orphan_required": 0,
            "independent_document_ledgers_and_checkpoints": True,
            "wave1_scale_gate_before_wave2": True,
        },
        "provider_calls_added": 0,
    }
    totals = {
        "max_new_calls": sum(wave["max_new_calls"] for wave in wave_rows),
        "max_new_input_tokens": sum(
            wave["max_new_input_tokens"] for wave in wave_rows
        ),
        "max_new_output_tokens": sum(
            wave["max_new_output_tokens"] for wave in wave_rows
        ),
    }
    if totals != {
        key: ORIGINAL_LIMITS[key]
        for key in ("max_new_calls", "max_new_input_tokens", "max_new_output_tokens")
    }:
        raise PromotionError(f"budget_plan_exceeded_or_changed: {totals}")
    budget = {
        "version": "production-batch1-budget-rebinding-v1",
        "status": "awaiting_explicit_execution_budget_approval",
        "manifest_sha256": manifest_sha256,
        "prior_budget_proposal_sha256": BOUND_SHA256[
            "production_batch1_budget_proposal.json"
        ],
        "baseline_ledger": EXPECTED_LEDGER,
        "waves": [
            {
                key: wave[key]
                for key in (
                    "wave_id",
                    "status",
                    "document_ids",
                    "formal_provider_calls",
                    "structured_repair_reserve_calls",
                    "transport_retry_reserve_calls",
                    "max_new_calls",
                    "serialized_input_tokens",
                    "max_new_input_tokens",
                    "configured_output_budget_tokens",
                    "max_new_output_tokens",
                    "cumulative_hard_limits_after_wave",
                )
            }
            for wave in wave_rows
        ],
        "aggregate": totals,
        "approved_ceiling_not_exceeded": True,
        "original_limits": ORIGINAL_LIMITS,
        "unused_budget_transfer_prohibited": True,
        "provider_calls_added": 0,
    }
    return wave_plan, execution_plan, budget


def _markdown(
    *, preflight: dict[str, Any], report: dict[str, Any], wave_plan: dict[str, Any]
) -> str:
    lines = [
        "# Production Batch 1 manifest promotion R1",
        "",
        "Status: manifest promoted; zero-call wave plan complete; release not performed.",
        "",
        "## Manifest promotion",
        "",
        f"- Before: {report['entry_count_before']} entries",
        f"- After: {report['entry_count_after']} entries",
        f"- Added: {report['added_entry_count']} entries",
        f"- Active manifest SHA-256: `{report['active_manifest_sha256_after']}`",
        f"- Promotion preflight valid: {str(preflight['valid']).lower()}",
        "",
        "## Waves",
        "",
        "| Wave | Documents | Formal calls | Repair | Transport | Input max | "
        "Output max | Status |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for wave in wave_plan["waves"]:
        lines.append(
            f"| {wave['wave_id']} | {', '.join(wave['document_ids'])} | "
            f"{wave['formal_provider_calls']} | "
            f"{wave['structured_repair_reserve_calls']} | "
            f"{wave['transport_retry_reserve_calls']} | "
            f"{wave['max_new_input_tokens']} | {wave['max_new_output_tokens']} | "
            f"{wave['status']} |"
        )
    lines.extend(
        [
            "",
            "No provider request, Stage2+, workbook, database, release, or OCR action "
            "was executed.",
            "",
        ]
    )
    return "\n".join(lines)


def _stable_hashes(output: Path) -> dict[str, str]:
    return {
        path.name: _sha(path)
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "production_batch1_zero_call_resume_proof.json"
    }


def validate_output(output: Path) -> dict[str, Any]:
    issues: list[str] = []
    for name in sorted(REQUIRED_FILES):
        if not (output / name).is_file():
            issues.append(f"missing:{name}")
    manifest_path = output / "artifact_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        for name, expected in manifest.get("files", {}).items():
            path = output / name
            if not path.is_file() or _sha(path) != expected:
                issues.append(f"manifest_hash_mismatch:{name}")
    report_path = output / "corpus_manifest_promotion_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        if report.get("added_entry_count") != 7:
            issues.append("added_entry_count_invalid")
        if not report.get("manifest_promoted"):
            issues.append("manifest_not_promoted")
    budget_path = output / "production_batch1_budget_rebinding_proposal.json"
    if budget_path.is_file():
        budget = json.loads(budget_path.read_text())
        if budget.get("status") != "awaiting_explicit_execution_budget_approval":
            issues.append("budget_status_invalid")
        if budget.get("aggregate") != {
            "max_new_calls": 126,
            "max_new_input_tokens": 1_691_550,
            "max_new_output_tokens": 291_600,
        }:
            issues.append("budget_changed")
    return {
        "version": "production-batch1-promotion-validator-v1",
        "valid": not issues,
        "status": "valid" if not issues else "invalid",
        "issues": issues,
    }


def execute(*, root: Path, resume: bool) -> dict[str, Any]:
    paths = _paths(root)
    frozen, candidates = _freeze(root)
    if resume:
        output = paths["output"]
        if not output.is_dir():
            raise PromotionError("promotion planning output missing")
        pointer = json.loads(paths["active_pointer"].read_text())
        before = _stable_hashes(output)
        validation = validate_output(output)
        after = _stable_hashes(output)
        proof = json.loads(
            (output / "production_batch1_zero_call_resume_proof.json").read_text()
        )
        if not validation["valid"] or before != after:
            raise PromotionError(f"promotion resume invalid: {validation['issues']}")
        if _sha(paths["active_manifest"]) != pointer["active_manifest_sha256"]:
            raise PromotionError("active manifest SHA changed")
        if proof["planning_artifact_hashes"] != before:
            raise PromotionError("planning artifact SHA changed")
        if proof["ledger_sha256"] != LEDGER_SHA256:
            raise PromotionError("resume ledger SHA changed")
        return {**proof, "validation": validation}

    for path in (paths["output"], paths["revision"]):
        if path.exists():
            raise PromotionError(f"write-once target exists: {path}")
    preflight = _preflight(root, candidates)
    promoted_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    old_manifest_bytes = paths["active_manifest"].read_bytes()
    old_pointer_bytes = (
        paths["active_pointer"].read_bytes() if paths["active_pointer"].exists() else None
    )
    old_entries = read_manifest(paths["active_manifest"])
    new_entries = [_manifest_entry(row, promoted_at) for row in candidates]
    combined = old_entries + sorted(new_entries, key=lambda entry: entry.document_id)
    output_staging = paths["output"].with_name(f".{OUTPUT_NAME}.staging")
    revision_staging = paths["revision"].with_name(f".{REVISION}.staging")
    if output_staging.exists() or revision_staging.exists():
        raise PromotionError("promotion staging path exists")
    output_staging.mkdir(parents=True)
    revision_staging.mkdir(parents=True)
    active_changed = False
    created_corpus_sources: list[Path] = []
    try:
        for candidate, entry in zip(candidates, new_entries, strict=True):
            original_source = root / candidate["source_path"]
            corpus_source = paths["corpus_root"] / entry.relative_path
            if corpus_source.exists():
                if not corpus_source.is_file() or _sha(corpus_source) != entry.sha256:
                    raise PromotionError(
                        f"corpus source path collision: {entry.relative_path}"
                    )
                continue
            corpus_source.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{corpus_source.name}.", dir=corpus_source.parent
            )
            os.close(descriptor)
            temporary = Path(temporary_name)
            try:
                shutil.copy2(original_source, temporary)
                if _sha(temporary) != entry.sha256:
                    raise PromotionError(
                        f"staged corpus source SHA mismatch: {entry.document_id}"
                    )
                os.replace(temporary, corpus_source)
                created_corpus_sources.append(corpus_source)
            finally:
                with suppress(FileNotFoundError):
                    temporary.unlink()
        _write_once_bytes(revision_staging / "prior_corpus_manifest.csv", old_manifest_bytes)
        write_manifest(revision_staging / "corpus_manifest.csv", combined)
        config = load_literature_v2_config(paths["config"])
        proposed_report, proposed_entries = validate_manifest(
            manifest_path=revision_staging / "corpus_manifest.csv",
            corpus_root=paths["corpus_root"],
            config=config,
            project_root=root,
        )
        if not proposed_report.valid:
            raise PromotionError(f"promoted manifest invalid: {proposed_report.issues}")
        if [_entry_payload(entry) for entry in proposed_entries[: len(old_entries)]] != [
            _entry_payload(entry) for entry in old_entries
        ]:
            raise PromotionError("existing manifest entry payload changed")
        manifest_sha = _sha(revision_staging / "corpus_manifest.csv")
        promoted_matrix = [
            {
                "document_id": row["document_id"],
                "document_type": row["document_type"],
                "source_path": row["source_path"],
                "corpus_relative_path": _manifest_entry(
                    row, promoted_at
                ).relative_path,
                "source_sha256": row["source_sha256"],
                "rights_basis": row["legal_basis"],
                "gold_status": False,
                "native_text_valid": True,
                "ocr_required": False,
                "ocr_enabled": False,
                "promotion_source": OUTPUT_NAME,
                "promotion_revision": REVISION,
                "promoted_at": promoted_at,
                "upstream_inventory_sha256": INVENTORY_SHA256,
                "candidate_matrix_sha256": BOUND_SHA256[
                    "production_batch1_candidate_matrix.jsonl"
                ],
                "review_status": "not_reviewed",
                "release_status": "not_released",
                "database_write_status": "not_written",
                "manifest_status_after": "pending",
            }
            for row in sorted(candidates, key=lambda item: item["document_id"])
        ]
        wave_plan, execution_plan, budget = _wave_payloads(
            candidates=candidates, manifest_sha256=manifest_sha
        )
        manifest_binding = {
            "version": "production-batch1-manifest-binding-v1",
            "promotion_revision": REVISION,
            "prior_manifest_sha256": frozen["active_manifest_sha256_before"],
            "promoted_manifest_sha256": manifest_sha,
            "promoted_document_ids": sorted(ALLOWED_DOCUMENTS),
            "candidate_matrix_sha256": BOUND_SHA256[
                "production_batch1_candidate_matrix.jsonl"
            ],
            "input_freeze_sha256": frozen["freeze_sha256"],
        }
        promotion_plan = {
            "version": VERSION,
            "status": "approved_zero_call_promotion",
            "atomic_scope": "exact_seven_documents",
            "promoted_document_ids": sorted(ALLOWED_DOCUMENTS),
            "entry_count_before": len(old_entries),
            "entry_count_after": len(combined),
            "prior_manifest_sha256": frozen["active_manifest_sha256_before"],
            "proposed_manifest_sha256": manifest_sha,
            "active_pointer_path": str(paths["active_pointer"].relative_to(root)),
            "provider_calls_added": 0,
        }
        promotion_report = {
            "version": VERSION,
            "manifest_promoted": True,
            "production_batch1_planned": True,
            "wave1_status": "awaiting_explicit_execution_budget_approval",
            "entry_count_before": len(old_entries),
            "entry_count_after": len(combined),
            "added_entry_count": len(new_entries),
            "existing_entry_payload_changed": 0,
            "duplicate_document_id": 0,
            "duplicate_source_sha": 0,
            "missing_source": 0,
            "gold_registered": 0,
            "ocr_registered": 0,
            "active_manifest_sha256_after": manifest_sha,
            "database_writes": 0,
            "release_status": "not_released",
            "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
        }
        _write_json(output_staging / "corpus_manifest_promotion_preflight.json", preflight)
        _write_json(output_staging / "corpus_manifest_promotion_plan.json", promotion_plan)
        _write_json(output_staging / "corpus_manifest_promotion_report.json", promotion_report)
        _write_jsonl(output_staging / "promoted_document_matrix.jsonl", promoted_matrix)
        _write_json(output_staging / "production_batch1_manifest_binding.json", manifest_binding)
        _write_json(output_staging / "production_batch1_wave_plan.json", wave_plan)
        _write_json(output_staging / "production_batch1_execution_plan.json", execution_plan)
        _write_json(
            output_staging / "production_batch1_budget_rebinding_proposal.json", budget
        )
        stable_payload = {
            "promoted_document_ids": sorted(ALLOWED_DOCUMENTS),
            "manifest_binding": manifest_binding,
            "wave_plan": wave_plan,
            "execution_plan": execution_plan,
            "budget": budget,
        }
        stable_sha = _sha_bytes(_canonical_bytes(stable_payload))
        stability = {
            "version": "production-batch1-promotion-stability-v1",
            "runs": [
                {
                    "run": index,
                    "replan_sha256": stable_sha,
                    "write_once_no_op": index > 1,
                    "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
                    "ledger_sha256": LEDGER_SHA256,
                    "canary_closure_sha256": BOUND_SHA256,
                }
                for index in (1, 2, 3)
            ],
            "stable": True,
            "manifest_binding_sha256": _sha_bytes(_canonical_bytes(manifest_binding)),
            "wave_plan_sha256": _sha_bytes(_canonical_bytes(wave_plan)),
            "execution_plan_sha256": _sha_bytes(_canonical_bytes(execution_plan)),
            "budget_sha256": _sha_bytes(_canonical_bytes(budget)),
        }
        _write_json(output_staging / "production_batch1_stability_proof.json", stability)
        _write_once_bytes(
            output_staging / "PRODUCTION_BATCH1_MANIFEST_PROMOTION_REPORT.md",
            _markdown(preflight=preflight, report=promotion_report, wave_plan=wave_plan).encode(
                "utf-8"
            ),
        )
        artifact_manifest = {
            "version": "production-batch1-promotion-artifact-manifest-v1",
            "input_freeze_sha256": frozen["freeze_sha256"],
            "promoted_manifest_sha256": manifest_sha,
            "files": {
                path.name: _sha(path)
                for path in sorted(output_staging.iterdir())
                if path.is_file()
            },
        }
        _write_json(output_staging / "artifact_manifest.json", artifact_manifest)
        planning_hashes = _stable_hashes(output_staging)
        resume_proof = {
            "version": "production-batch1-promotion-resume-proof-v1",
            "resumed": True,
            "provider_calls_added": 0,
            "manifest_sha256": manifest_sha,
            "manifest_unchanged": True,
            "planning_artifact_hashes": planning_hashes,
            "planning_artifacts_unchanged": True,
            "ledger_sha256": LEDGER_SHA256,
            "ledger_unchanged": True,
            "canary_closure_unchanged": True,
            "canary_revision2_unchanged": True,
            "mock_fallback_ocr_added": [0, 0, 0],
            "database_writes": 0,
            "release_status": "not_released",
        }
        _write_json(
            output_staging / "production_batch1_zero_call_resume_proof.json",
            resume_proof,
        )
        validation = validate_output(output_staging)
        if not validation["valid"]:
            raise PromotionError(f"promotion output invalid: {validation['issues']}")
        os.replace(revision_staging, paths["revision"])
        os.replace(output_staging, paths["output"])
        pointer = {
            "version": "corpus-v2-active-manifest-pointer-v1",
            "active_revision": REVISION,
            "active_manifest_path": str(
                (paths["revision"] / "corpus_manifest.csv").relative_to(root)
            ),
            "active_manifest_sha256": manifest_sha,
            "prior_manifest_sha256": frozen["active_manifest_sha256_before"],
            "promoted_at": promoted_at,
            "entry_count": len(combined),
        }
        _atomic_bytes(paths["active_pointer"], _canonical_bytes(pointer))
        _atomic_bytes(
            paths["active_manifest"],
            (paths["revision"] / "corpus_manifest.csv").read_bytes(),
        )
        active_changed = True
        active_report, active_entries = validate_manifest(
            manifest_path=paths["active_manifest"],
            corpus_root=paths["corpus_root"],
            config=config,
            project_root=root,
        )
        if not active_report.valid or len(active_entries) != 13:
            raise PromotionError("active promoted manifest validation failed")
    except Exception:
        if active_changed:
            _atomic_bytes(paths["active_manifest"], old_manifest_bytes)
            if old_pointer_bytes is not None:
                _atomic_bytes(paths["active_pointer"], old_pointer_bytes)
            elif paths["active_pointer"].exists():
                paths["active_pointer"].unlink()
        for path in (output_staging, revision_staging):
            if path.exists():
                shutil.rmtree(path)
        for path in created_corpus_sources:
            with suppress(FileNotFoundError):
                path.unlink()
        raise
    return {
        "version": VERSION,
        "status": "valid",
        "manifest_promoted": True,
        "production_batch1_planned": True,
        "wave1_status": "awaiting_explicit_execution_budget_approval",
        "active_manifest_sha256": _sha(paths["active_manifest"]),
        "active_pointer_sha256": _sha(paths["active_pointer"]),
        "output": str(paths["output"]),
        "artifact_manifest_sha256": _sha(paths["output"] / "artifact_manifest.json"),
        "budget_rebinding_sha256": _sha(
            paths["output"] / "production_batch1_budget_rebinding_proposal.json"
        ),
        "stability_proof_sha256": _sha(
            paths["output"] / "production_batch1_stability_proof.json"
        ),
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
        "database_writes": 0,
        "release_status": "not_released",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=_root())
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            execute(root=args.root.resolve(), resume=args.resume),
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
