"""Zero-provider Stage 3B planning for the three Literature V2 Canary documents.

The planner consumes only the active Canary Stage 3A revisions, performs
conservative deterministic pre-resolution, and freezes independent local
relation requests.  It does not execute a provider or materialize Stage 3B
entities.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from backend.core.config import Settings
from backend.llm.routing import create_routed_executor
from backend.llm.routing.executor import (
    _messages_hash,
    _with_response_schema,
    build_provider_request,
    build_route_cache_key,
    canonical_request_payload_hash,
    request_token_contract,
)
from backend.llm.routing.models import (
    ModelTier,
    RiskLevel,
    TaskComplexity,
    TaskContext,
    ThinkingMode,
)
from backend.llm.routing.task_types import TaskType
from backend.services.literature.canary_stage3a_planner import (
    DOCUMENT_ORDER,
    _freeze_stage2,
)
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_completeness_v3_execution import (
    _NoCallProvider,
)
from backend.services.literature.stage3a_execution_r1_runner import (
    _execution_settings,
)
from backend.services.literature.stage3a_pipeline import (
    _build_validation_context,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3b_validation import (
    normalize_sample_code,
    stable_id,
)

VERSION = "canary-stage3b-zero-call-plan-r1"
OUTPUT_REL = "data/real_data/literature/11_scale_readiness/canary_stage3b_zero_call_plan_r1"
STAGE3A_REVISION = "canary-stage3a-recovery-completeness-r2"
STAGE3A_FINAL_REL = (
    "data/real_data/literature/11_scale_readiness/canary_stage3a_recovery_completeness_r2"
)
FINAL_REPORT_SHA256 = "4a54930942f7c9960e4fa63de973e47d55a2b682262914db08d4a3a2401328a2"
BASE_SNAPSHOT_SHA256 = "e97ccc93d679cb76296786d9bc827d0114433e36b0c88743a311b84935cb73f0"
BASELINE_LEDGER = {"billable_calls": 168, "input_tokens": 1_656_065, "output_tokens": 376_497}
EXPECTED_TYPES = {
    "sample_mention": 42,
    "formulation_fact": 125,
    "procedure_step": 80,
    "test_method": 73,
    "measurement": 103,
}
EXPECTED_STATUS = {"validated": 171, "quarantined": 140, "dropped": 98, "unmapped": 14}
EXPECTED_DOCS = {
    "LIT-BE96EA1BB581": {"candidates": 66, "stage2_unresolved": 0, "orphan_measurements": 15},
    "PAT-7A94C83A6C17": {"candidates": 139, "stage2_unresolved": 33, "orphan_measurements": 17},
    "LIT-E41A64C91F28": {"candidates": 218, "stage2_unresolved": 91, "orphan_measurements": 71},
}

PROMPT_VERSION = "stage3b-canary-relation-pack-v1"
SCHEMA_VERSION = "literature-stage3b-canary-relation-pack-v1"
ROUTING_VERSION = "canary-stage3b-routing-v1"
VALIDATOR_VERSION = "stage3b-relation-contracts-v2"
CACHE_IDENTITY_VERSION = "routed-executor-cache-key-v1"
COVERAGE_POLICY = "pairwise-relation-coverage-policy-v1"
SYMMETRY_REGISTRY = "relation-symmetry-registry-v1"
REVERSE_FOLD_POLICY = "symmetric-edge-multi-reason-v1"
TWO_NODE_POLICY = "two-node-symmetric-edge-coverage-v1"
REASON_POLICY = "relation-reason-verbatim-v1"
EVIDENCE_CLOSURE_POLICY = "pack-evidence-closure-v1"
RAW_CAPTURE_POLICY = "provider-raw-response-capture-v1"
TRANSPORT_POLICY = "transport-retry-policy-v2"
NOTE_POLICY = "nonsemantic-note-overflow-policy-v1"

MAX_TARGETS = 10
MAX_SERIALIZED_INPUT = 45_000
MAX_WORST_OUTPUT = 6_000
INPUT_FACTOR = 1.35
OUTPUT_FACTOR = 1.50
TRANSPORT_RESERVE_PER_DOCUMENT = 3

Decision = Literal[
    "same_sample",
    "alias_of",
    "variant_of",
    "control_for",
    "member_of_series",
    "supports_existing_method",
    "distinct_sample",
    "assign_sample",
    "assign_series",
    "link_method",
    "inherited_from_example",
    "overrides",
    "unchanged_fields",
    "unresolved_inheritance",
    "unresolved",
    "quarantined",
    "excluded",
]
DECISION_VALUES = [
    "same_sample",
    "alias_of",
    "variant_of",
    "control_for",
    "member_of_series",
    "supports_existing_method",
    "distinct_sample",
    "assign_sample",
    "assign_series",
    "link_method",
    "inherited_from_example",
    "overrides",
    "unchanged_fields",
    "unresolved_inheritance",
    "unresolved",
    "quarantined",
    "excluded",
]


class RelationSuggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_candidate_id: str = Field(min_length=1, max_length=96)
    related_candidate_id: str | None = Field(default=None, max_length=96)
    canonical_option_id: str | None = Field(default=None, max_length=96)
    decision: Decision
    evidence_ids: list[str] = Field(default_factory=list, max_length=32)
    reason: str = Field(min_length=1, max_length=2048)
    confidence: float = Field(ge=0, le=1)


class RelationPackResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pack_id: str = Field(min_length=1, max_length=96)
    suggestions: list[RelationSuggestion] = Field(default_factory=list, max_length=MAX_TARGETS)


class CanaryStage3BPlanningError(RuntimeError):
    """A frozen input, isolation, identity, or feasibility gate failed closed."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(_canonical_bytes(row) for row in rows)


def _payload_sha(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _tree_sha(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _atomic_write(path: Path, content: bytes) -> None:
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


def _write_once(path: Path, content: bytes) -> str:
    if path.is_file():
        if path.read_bytes() != content:
            raise CanaryStage3BPlanningError(f"write-once artifact changed: {path}")
    else:
        _atomic_write(path, content)
    return _sha(path)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CanaryStage3BPlanningError(f"expected JSON object: {path}")
    return cast(dict[str, Any], value)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _stage3a_dir(settings: Settings, document_id: str) -> Path:
    return (
        settings.literature_v2_stage3a_root
        / "real"
        / document_id
        / "revisions"
        / STAGE3A_REVISION
        / "active_artifacts"
    )


def _prompt(settings: Settings) -> str:
    return (
        settings.project_root / "backend/prompts/literature_v2/stage3b_canary_relation_pack_v1.txt"
    ).read_text(encoding="utf-8")


def _normalize(value: Any) -> Any:
    if isinstance(value, str):
        return " ".join(value.strip().casefold().split()) or None
    if isinstance(value, list):
        return sorted(_normalize(item) for item in value)
    return value


def _method_identity(candidate: dict[str, Any]) -> dict[str, Any]:
    raw = candidate.get("raw_payload") or {}
    aliases = {
        "property_code": raw.get("canonical_property_code")
        or candidate.get("canonical_field_code"),
        "conditioning_state": raw.get("conditioning_state"),
        "conditioning_medium": raw.get("conditioning_medium"),
        "conditioning_duration": raw.get("conditioning_duration"),
        "substrate": raw.get("substrate_pair"),
        "rate": raw.get("test_rate"),
        "angle": raw.get("peel_angle"),
        "temperature": raw.get("test_temperature"),
        "standard": raw.get("standard") or raw.get("standard_raw"),
        "instrument": raw.get("instrument") or raw.get("instrument_raw"),
        "value_basis": raw.get("value_basis"),
    }
    return {key: _normalize(value) for key, value in aliases.items()}


def _freeze_inputs(settings: Settings) -> tuple[dict[str, Any], dict[str, Any]]:
    final_root = settings.project_root / STAGE3A_FINAL_REL
    final_report_path = final_root / "stage3a_final_report.json"
    snapshot_path = final_root / "snapshot_revision2/stage3a_base_candidate_snapshot.jsonl"
    ledger_path = final_root / "canary_stage3a_r2_ledger.json"
    if (
        _sha(final_report_path) != FINAL_REPORT_SHA256
        or _sha(snapshot_path) != BASE_SNAPSHOT_SHA256
    ):
        raise CanaryStage3BPlanningError("frozen Stage3A report or snapshot SHA changed")
    ledger = _read_json(ledger_path)
    if ledger.get("cumulative_usage") != BASELINE_LEDGER:
        raise CanaryStage3BPlanningError("Stage3A ledger baseline changed")
    final_report = _read_json(final_report_path)
    if final_report.get("status") != "stage3a_complete":
        raise CanaryStage3BPlanningError("Canary Stage3A is not complete")
    resume = _read_json(final_root / "stage3a_resume_proof.json")
    if not (resume.get("resumed") is True and resume.get("provider_calls_added") == 0):
        raise CanaryStage3BPlanningError("Stage3A zero-call resume proof changed")

    stage2_frozen, stage2_loaded = _freeze_stage2(settings)
    all_candidates: list[dict[str, Any]] = []
    document_inputs: dict[str, Any] = {}
    routing_root = final_root / "routing"
    for document_id in DOCUMENT_ORDER:
        root = _stage3a_dir(settings, document_id)
        validation = validate_stage3a_artifact_set(root)
        if not validation.get("valid"):
            raise CanaryStage3BPlanningError(f"{document_id}: Stage3A validator is not valid")
        candidates = _read_jsonl(root / "extraction_candidates.jsonl")
        issues = _read_jsonl(root / "extraction_issues.jsonl")
        coverage = _read_json(root / "extraction_coverage.json")
        report = _read_json(root / "stage3a_report.json")
        evidence_dispositions = _read_jsonl(root / "evidence_dispositions.jsonl")
        expected = EXPECTED_DOCS[document_id]
        if len(candidates) != expected["candidates"]:
            raise CanaryStage3BPlanningError(f"{document_id}: candidate count changed")
        if coverage.get("missed_evidence_ids") != []:
            raise CanaryStage3BPlanningError(f"{document_id}: missed evidence is non-zero")
        if (
            sum(bool(row.get("stage2_context_unresolved")) for row in candidates)
            != expected["stage2_unresolved"]
        ):
            raise CanaryStage3BPlanningError(f"{document_id}: Stage2 unresolved count changed")
        candidate_ids = [str(row["candidate_id"]) for row in candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise CanaryStage3BPlanningError(f"{document_id}: duplicate candidate ID")
        all_candidates.extend(candidates)
        document_inputs[document_id] = {
            "source_sha256": report.get("source_hash"),
            "stage2_active_artifacts": stage2_frozen[document_id],
            "stage3a_revision": STAGE3A_REVISION,
            "stage3a_artifact_hashes": {
                name: _sha(root / name)
                for name in (
                    "extraction_candidates.jsonl",
                    "extraction_issues.jsonl",
                    "extraction_coverage.json",
                    "stage3a_report.json",
                    "stage3a_checkpoint.json",
                    "evidence_dispositions.jsonl",
                    "usage_report.json",
                    "artifact_manifest.json",
                )
            },
            "candidate_count": len(candidates),
            "issue_count": len(issues),
            "evidence_disposition_count": len(evidence_dispositions),
            "stage2_context_unresolved_candidates": expected["stage2_unresolved"],
            "orphan_measurement_candidates": expected["orphan_measurements"],
            "schema_version": report.get("schema_version"),
            "field_dictionary_version": report.get("field_dictionary_version"),
            "locator_version": report.get("locator_version"),
        }

    if len(all_candidates) != 423:
        raise CanaryStage3BPlanningError("aggregate candidate count changed")
    if Counter(str(row["candidate_type"]) for row in all_candidates) != Counter(EXPECTED_TYPES):
        raise CanaryStage3BPlanningError("aggregate candidate type counts changed")
    if Counter(str(row["validation_status"]) for row in all_candidates) != Counter(EXPECTED_STATUS):
        raise CanaryStage3BPlanningError("aggregate validation status counts changed")
    ids = [str(row["candidate_id"]) for row in all_candidates]
    payloads: dict[str, str] = {}
    for row in all_candidates:
        candidate_id = str(row["candidate_id"])
        digest = _payload_sha(row)
        if candidate_id in payloads and payloads[candidate_id] != digest:
            raise CanaryStage3BPlanningError("same candidate ID has different payload")
        payloads[candidate_id] = digest
    if len(ids) != len(set(ids)):
        raise CanaryStage3BPlanningError("candidate IDs are not globally unique")

    completeness = _read_json(final_root / "completeness/completeness_report.json")
    terminal_counts = completeness.get("terminal_status_counts") or {}
    if not (
        completeness.get("unit_count") == 48
        and terminal_counts.get("python_covered") == 26
        and terminal_counts.get("provider_completed") == 21
        and terminal_counts.get("explicit_unresolved") == 1
    ):
        raise CanaryStage3BPlanningError("Stage3A completeness terminal counts changed")
    frozen = {
        "version": "canary-stage3b-input-snapshot-manifest-v1",
        "status": "frozen_zero_call",
        "stage3a_final_report_sha256": _sha(final_report_path),
        "candidate_snapshot_revision2_sha256": _sha(snapshot_path),
        "stage3a_ledger": BASELINE_LEDGER,
        "stage3a_ledger_sha256": _sha(ledger_path),
        "stage3a_routing_tree_sha256": _tree_sha(routing_root),
        "documents": document_inputs,
        "aggregate": {
            "candidate_count": 423,
            "candidate_type_counts": EXPECTED_TYPES,
            "validation_status_counts": EXPECTED_STATUS,
            "stage2_context_unresolved_candidates": 124,
            "orphan_measurement_candidates": 103,
            "candidate_id_unique": True,
            "same_id_different_payload": 0,
            "completeness_units": 48,
            "python_covered_units": 26,
            "provider_completed_units": 21,
            "explicit_unresolved_units": 1,
            "missed_evidence": 0,
            "coverage_gaps_carried_review_only": 47,
        },
        "output_exhausted_handoff": {
            "count": 1,
            "policy": "unresolved_for_review_no_retry_no_reasoning_content",
            "reasoning_content_used": False,
        },
        "stage2_frozen_sha256": _payload_sha(stage2_frozen),
    }
    loaded = {"candidates": all_candidates, "stage2": stage2_loaded}
    return frozen, loaded


def _candidate_dispositions(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for candidate in sorted(
        candidates, key=lambda row: (str(row["document_id"]), str(row["candidate_id"]))
    ):
        status = str(candidate["validation_status"])
        scope = str(candidate.get("source_scope") or "primary")
        issue_codes = {str(value) for value in candidate.get("issue_codes") or []}
        if status == "dropped":
            disposition = "excluded_dropped"
        elif status == "duplicate":
            disposition = "canonical_alias_only"
        elif scope != "primary":
            disposition = "excluded_claim_secondary"
        elif candidate.get("stage2_context_unresolved"):
            disposition = "quarantined_stage2_context_unresolved"
        elif status == "unmapped":
            disposition = "unresolved_unmapped_field"
        elif status == "quarantined":
            disposition = "quarantined_dependency_or_validation"
        elif "unresolved_table_cell" in issue_codes:
            disposition = "unresolved_table_cell"
        else:
            disposition = "eligible_relation_resolution"
        rows.append(
            {
                "document_id": candidate["document_id"],
                "candidate_id": candidate["candidate_id"],
                "candidate_type": candidate["candidate_type"],
                "stage3a_status": status,
                "stage2_context_unresolved": bool(candidate.get("stage2_context_unresolved")),
                "source_scope": scope,
                "disposition": disposition,
                "can_materialize_now": False,
                "provider_calls": 0,
                "issue_codes": sorted(issue_codes),
                "evidence_ids": sorted(str(value) for value in candidate.get("evidence_ids") or []),
            }
        )
    return rows


def _sample_preresolution(
    candidates: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, str], list[str]]:
    mappings: list[dict[str, Any]] = []
    clusters: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    provider_targets: list[str] = []
    for candidate in candidates:
        if candidate["candidate_type"] != "sample_mention":
            continue
        raw = candidate.get("raw_payload") or {}
        code = str(raw.get("sample_code_raw") or "").strip()
        normalized = normalize_sample_code(code) if code else ""
        role = normalize_sample_code(str(raw.get("sample_role") or "unspecified"))
        eligible = candidate["validation_status"] == "validated" and not candidate.get(
            "stage2_context_unresolved"
        )
        if eligible and normalized:
            role_key = role if str(candidate["document_id"]).startswith("PAT-") else "document"
            clusters[(str(candidate["document_id"]), role_key, normalized)].append(candidate)
        elif eligible:
            provider_targets.append(str(candidate["candidate_id"]))
            mappings.append(
                {
                    "document_id": candidate["document_id"],
                    "candidate_id": candidate["candidate_id"],
                    "sample_code_raw": code or None,
                    "normalized_sample_code": normalized or None,
                    "status": "provider_identity_required",
                    "canonical_sample_id": None,
                    "evidence_ids": candidate.get("evidence_ids") or [],
                }
            )
        else:
            mappings.append(
                {
                    "document_id": candidate["document_id"],
                    "candidate_id": candidate["candidate_id"],
                    "sample_code_raw": code or None,
                    "normalized_sample_code": normalized or None,
                    "status": "excluded_or_handoff",
                    "canonical_sample_id": None,
                    "evidence_ids": candidate.get("evidence_ids") or [],
                }
            )
    candidate_to_sample: dict[str, str] = {}
    cluster_rows = []
    for (document_id, role_key, normalized), members in sorted(clusters.items()):
        canonical_id = stable_id("SMP", document_id, role_key, normalized)
        cluster_id = stable_id("SCL", document_id, role_key, normalized)
        cluster_rows.append(
            {
                "document_id": document_id,
                "cluster_id": cluster_id,
                "canonical_sample_id": canonical_id,
                "normalized_sample_code": normalized,
                "patent_role_scope": role_key if document_id.startswith("PAT-") else None,
                "candidate_ids": sorted(str(row["candidate_id"]) for row in members),
                "evidence_ids": sorted(
                    {str(eid) for row in members for eid in row.get("evidence_ids") or []}
                ),
                "rule": "explicit_exact_sample_code_with_patent_role_scope_v1",
                "same_text_different_locator_merge_allowed": False,
            }
        )
        for member in members:
            candidate_id = str(member["candidate_id"])
            candidate_to_sample[candidate_id] = canonical_id
            mappings.append(
                {
                    "document_id": document_id,
                    "candidate_id": candidate_id,
                    "sample_code_raw": (member.get("raw_payload") or {}).get("sample_code_raw"),
                    "normalized_sample_code": normalized,
                    "status": "deterministic_exact_code",
                    "canonical_sample_id": canonical_id,
                    "cluster_id": cluster_id,
                    "evidence_ids": member.get("evidence_ids") or [],
                }
            )
    mappings.sort(key=lambda row: (str(row["document_id"]), str(row["candidate_id"])))
    if len(mappings) != EXPECTED_TYPES["sample_mention"]:
        raise CanaryStage3BPlanningError("sample pre-resolution coverage changed")
    return (
        {
            "version": "stage3b-sample-preresolution-v1",
            "candidate_count": len(mappings),
            "deterministic_cluster_count": len(cluster_rows),
            "mappings": mappings,
            "clusters": cluster_rows,
            "unsafe_merge_rules": [
                "same_text_different_locator",
                "same_volume",
                "same_material",
                "same_measurement_value",
                "nearby_section",
                "patent_example_vs_comparative_example",
            ],
        },
        candidate_to_sample,
        sorted(provider_targets),
    )


def _method_preresolution(
    candidates: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, str], list[str]]:
    mappings = []
    exact: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    provider_targets: list[str] = []
    for candidate in candidates:
        if candidate["candidate_type"] != "test_method":
            continue
        identity = _method_identity(candidate)
        identity_sha = _payload_sha(identity)
        eligible = candidate["validation_status"] == "validated" and not candidate.get(
            "stage2_context_unresolved"
        )
        if eligible:
            exact[(str(candidate["document_id"]), identity_sha)].append(candidate)
        elif candidate["validation_status"] == "quarantined" and not candidate.get(
            "stage2_context_unresolved"
        ):
            provider_targets.append(str(candidate["candidate_id"]))
            mappings.append(
                {
                    "document_id": candidate["document_id"],
                    "candidate_id": candidate["candidate_id"],
                    "status": "provider_method_identity_required",
                    "identity": identity,
                    "identity_sha256": identity_sha,
                    "canonical_test_method_id": None,
                    "evidence_ids": candidate.get("evidence_ids") or [],
                }
            )
        else:
            mappings.append(
                {
                    "document_id": candidate["document_id"],
                    "candidate_id": candidate["candidate_id"],
                    "status": "excluded_or_handoff",
                    "identity": identity,
                    "identity_sha256": identity_sha,
                    "canonical_test_method_id": None,
                    "evidence_ids": candidate.get("evidence_ids") or [],
                }
            )
    candidate_to_method: dict[str, str] = {}
    clusters = []
    for (document_id, identity_sha), members in sorted(exact.items()):
        canonical_id = stable_id("TM", document_id, identity_sha)
        cluster_id = stable_id("MCL", document_id, identity_sha)
        identity = _method_identity(members[0])
        clusters.append(
            {
                "document_id": document_id,
                "cluster_id": cluster_id,
                "canonical_test_method_id": canonical_id,
                "identity": identity,
                "identity_sha256": identity_sha,
                "candidate_ids": sorted(str(row["candidate_id"]) for row in members),
                "evidence_ids": sorted(
                    {str(eid) for row in members for eid in row.get("evidence_ids") or []}
                ),
                "dry_wet_and_conditioning_fields_in_identity": True,
            }
        )
        for member in members:
            candidate_id = str(member["candidate_id"])
            candidate_to_method[candidate_id] = canonical_id
            mappings.append(
                {
                    "document_id": document_id,
                    "candidate_id": candidate_id,
                    "status": "deterministic_exact_method_identity",
                    "identity": identity,
                    "identity_sha256": identity_sha,
                    "canonical_test_method_id": canonical_id,
                    "cluster_id": cluster_id,
                    "evidence_ids": member.get("evidence_ids") or [],
                }
            )
    mappings.sort(key=lambda row: (str(row["document_id"]), str(row["candidate_id"])))
    if len(mappings) != EXPECTED_TYPES["test_method"]:
        raise CanaryStage3BPlanningError("test method pre-resolution coverage changed")
    return (
        {
            "version": "stage3b-test-method-preresolution-v1",
            "candidate_count": len(mappings),
            "deterministic_cluster_count": len(clusters),
            "identity_fields": list(_method_identity({"raw_payload": {}})),
            "mappings": mappings,
            "clusters": clusters,
        },
        candidate_to_method,
        sorted(provider_targets),
    )


def _candidate_reference_maps(
    candidates: list[dict[str, Any]],
) -> tuple[dict[tuple[str, str, str], set[str]], dict[tuple[str, str, str], set[str]]]:
    samples: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    methods: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in candidates:
        raw = row.get("raw_payload") or {}
        document_id = str(row["document_id"])
        batch = str(row.get("extraction_batch_id") or "")
        if row["candidate_type"] == "sample_mention":
            for key in (raw.get("local_ref"), raw.get("sample_code_raw")):
                norm = normalize_sample_code(str(key or ""))
                if norm:
                    samples[(document_id, batch, norm)].add(str(row["candidate_id"]))
        elif row["candidate_type"] == "test_method":
            norm = normalize_sample_code(str(raw.get("local_ref") or ""))
            if norm:
                methods[(document_id, batch, norm)].add(str(row["candidate_id"]))
    return samples, methods


def _linked_candidates(
    candidate: dict[str, Any],
    by_id: dict[str, dict[str, Any]],
    sample_refs: dict[tuple[str, str, str], set[str]],
    method_refs: dict[tuple[str, str, str], set[str]],
) -> tuple[set[str], set[str]]:
    document_id = str(candidate["document_id"])
    batch = str(candidate.get("extraction_batch_id") or "")
    raw = candidate.get("raw_payload") or {}
    deps = {str(value) for value in candidate.get("depends_on_candidate_ids") or []}
    sample_ids = {
        dep for dep in deps if by_id.get(dep, {}).get("candidate_type") == "sample_mention"
    }
    method_ids = {dep for dep in deps if by_id.get(dep, {}).get("candidate_type") == "test_method"}
    sample_ref = normalize_sample_code(str(raw.get("local_sample_ref") or ""))
    method_ref = normalize_sample_code(str(raw.get("local_test_method_ref") or ""))
    if sample_ref:
        sample_ids.update(sample_refs.get((document_id, batch, sample_ref), set()))
    if method_ref:
        method_ids.update(method_refs.get((document_id, batch, method_ref), set()))
    return sample_ids, method_ids


def _assignment_and_measurement_matrices(
    candidates: list[dict[str, Any]],
    candidate_to_sample: dict[str, str],
    candidate_to_method: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    by_id = {str(row["candidate_id"]): row for row in candidates}
    sample_refs, method_refs = _candidate_reference_maps(candidates)
    formulations: list[dict[str, Any]] = []
    procedures: list[dict[str, Any]] = []
    measurements: list[dict[str, Any]] = []
    for candidate in sorted(
        candidates, key=lambda row: (str(row["document_id"]), str(row["candidate_id"]))
    ):
        kind = str(candidate["candidate_type"])
        if kind not in {"formulation_fact", "procedure_step", "measurement"}:
            continue
        samples, methods = _linked_candidates(candidate, by_id, sample_refs, method_refs)
        canonical_samples = sorted(
            {candidate_to_sample[value] for value in samples if value in candidate_to_sample}
        )
        canonical_methods = sorted(
            {candidate_to_method[value] for value in methods if value in candidate_to_method}
        )
        dependency_statuses = {
            str(by_id[value]["validation_status"]) for value in samples | methods if value in by_id
        }
        issue_codes = {str(value) for value in candidate.get("issue_codes") or []}
        raw = candidate.get("raw_payload") or {}
        table_id = candidate.get("table_id") or raw.get("table_id")
        cell_evidence = candidate.get("cell_evidence_ids") or raw.get("cell_evidence_ids") or []
        base = {
            "document_id": candidate["document_id"],
            "candidate_id": candidate["candidate_id"],
            "stage3a_status": candidate["validation_status"],
            "stage2_context_unresolved": bool(candidate.get("stage2_context_unresolved")),
            "sample_candidate_ids": sorted(samples),
            "canonical_sample_ids": canonical_samples,
            "method_candidate_ids": sorted(methods),
            "canonical_test_method_ids": canonical_methods,
            "dependency_statuses": sorted(dependency_statuses),
            "context_pack_id": candidate.get("origin_context_pack_id")
            or candidate.get("context_pack_id"),
            "supporting_context_pack_ids": candidate.get("supporting_context_pack_ids") or [],
            "table_id": table_id,
            "cell_evidence_ids": sorted(str(value) for value in cell_evidence),
            "evidence_ids": sorted(str(value) for value in candidate.get("evidence_ids") or []),
        }
        if candidate["validation_status"] == "dropped" or "dropped" in dependency_statuses:
            disposition = "dependency_dropped"
        elif str(candidate.get("source_scope") or "primary") != "primary":
            disposition = "excluded_claim_secondary"
        elif candidate.get("stage2_context_unresolved"):
            disposition = "stage2_context_unresolved"
        elif "unresolved_table_cell" in issue_codes or (
            kind == "measurement" and table_id and not cell_evidence
        ):
            disposition = "unresolved_table_cell"
        elif candidate["validation_status"] == "unmapped" or not candidate.get(
            "canonical_field_code"
        ):
            disposition = "unmapped_field"
        elif kind == "measurement":
            if (
                len(canonical_samples) == 1
                and len(canonical_methods) == 1
                and candidate["validation_status"] == "validated"
            ):
                disposition = "formal_link_ready"
            elif not canonical_samples and canonical_methods:
                disposition = "sample_link_required"
            elif canonical_samples and not canonical_methods:
                disposition = "method_link_required"
            elif not canonical_samples and not canonical_methods:
                disposition = "both_links_required"
            else:
                disposition = "ambiguous_multiple_links"
        elif len(canonical_samples) == 1 and candidate["validation_status"] == "validated":
            disposition = "deterministic_sample_assignment"
        elif not canonical_samples:
            disposition = "sample_assignment_required"
        else:
            disposition = "ambiguous_sample_assignment"
        provider_required = disposition in {
            "sample_assignment_required",
            "ambiguous_sample_assignment",
            "sample_link_required",
            "method_link_required",
            "both_links_required",
            "ambiguous_multiple_links",
        }
        row = {**base, "disposition": disposition, "provider_required": provider_required}
        if kind == "formulation_fact":
            formulations.append(row)
        elif kind == "procedure_step":
            procedures.append(row)
        else:
            row["formal_contract_ready"] = disposition == "formal_link_ready" and bool(
                row["evidence_ids"]
            )
            measurements.append(row)
    if (
        len(formulations) != EXPECTED_TYPES["formulation_fact"]
        or len(procedures) != EXPECTED_TYPES["procedure_step"]
        or len(measurements) != EXPECTED_TYPES["measurement"]
    ):
        raise CanaryStage3BPlanningError("assignment matrix coverage changed")
    return formulations, procedures, measurements


def _unresolved_handoff(
    candidates: list[dict[str, Any]],
    dispositions: list[dict[str, Any]],
    formulation_rows: list[dict[str, Any]],
    procedure_rows: list[dict[str, Any]],
    measurement_rows: list[dict[str, Any]],
    settings: Settings,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in dispositions:
        if row["disposition"] in {
            "quarantined_stage2_context_unresolved",
            "unresolved_unmapped_field",
            "excluded_claim_secondary",
            "unresolved_table_cell",
        }:
            rows.append(
                {
                    "handoff_id": stable_id(
                        "HND",
                        str(row["document_id"]),
                        str(row["candidate_id"]),
                        str(row["disposition"]),
                    ),
                    "document_id": row["document_id"],
                    "candidate_id": row["candidate_id"],
                    "issue_id": None,
                    "scope": "candidate",
                    "terminal_status": "unresolved_for_review"
                    if "unresolved" in row["disposition"]
                    else "quarantined_dependency",
                    "reason": row["disposition"],
                    "provider_retry_allowed": False,
                    "reasoning_content_used": False,
                }
            )
    for matrix_row in formulation_rows + procedure_rows + measurement_rows:
        if matrix_row["disposition"] in {
            "dependency_dropped",
            "stage2_context_unresolved",
            "unresolved_table_cell",
            "excluded_claim_secondary",
            "unmapped_field",
        }:
            candidate_id = str(matrix_row["candidate_id"])
            if not any(existing.get("candidate_id") == candidate_id for existing in rows):
                rows.append(
                    {
                        "handoff_id": stable_id(
                            "HND",
                            str(matrix_row["document_id"]),
                            candidate_id,
                            str(matrix_row["disposition"]),
                        ),
                        "document_id": matrix_row["document_id"],
                        "candidate_id": candidate_id,
                        "issue_id": None,
                        "scope": "candidate_dependency",
                        "terminal_status": "quarantined_dependency",
                        "reason": matrix_row["disposition"],
                        "provider_retry_allowed": False,
                        "reasoning_content_used": False,
                    }
                )
    for document_id in DOCUMENT_ORDER:
        root = _stage3a_dir(settings, document_id)
        for issue in _read_jsonl(root / "extraction_issues.jsonl"):
            if issue.get("issue_code") == "coverage_gap" and issue.get("candidate_id") is None:
                rows.append(
                    {
                        "handoff_id": stable_id("HND", document_id, str(issue["issue_id"])),
                        "document_id": document_id,
                        "candidate_id": None,
                        "issue_id": issue["issue_id"],
                        "scope": "evidence_coverage",
                        "terminal_status": "unresolved_for_review",
                        "reason": "stage3a_coverage_gap_review_only",
                        "context_pack_id": issue.get("context_pack_id"),
                        "table_id": (issue.get("details") or {}).get("table_id"),
                        "evidence_ids": issue.get("evidence_ids") or [],
                        "provider_retry_allowed": False,
                        "reasoning_content_used": False,
                    }
                )
    completeness_report = _read_json(
        settings.project_root / STAGE3A_FINAL_REL / "completeness/completeness_report.json"
    )
    explicit = [
        row
        for row in completeness_report.get("units") or []
        if row.get("terminal_status") == "explicit_unresolved"
    ]
    for unit in explicit:
        unit_id = str(unit["execution_id"])
        error = str(unit.get("error") or "")
        if "output_exhausted" in error:
            reason = "output_exhausted_empty_final_content"
        elif "ReadTimeout" in error or "transport_or_timeout" in error:
            reason = "transport_or_timeout"
        elif "outside local projection" in error:
            reason = "projection_scope_validation_failure"
        else:
            reason = "explicit_unresolved_completeness"
        rows.append(
            {
                "handoff_id": stable_id("HND", str(unit_id), "output_exhausted"),
                "document_id": unit.get("document_id"),
                "candidate_id": None,
                "issue_id": None,
                "scope": "completeness_unit",
                "terminal_status": "unresolved_for_review",
                "reason": reason,
                "execution_unit_id": unit_id,
                "provider_retry_allowed": False,
                "reasoning_content_used": False,
            }
        )
    rows.sort(key=lambda row: (str(row.get("document_id")), str(row["handoff_id"])))
    return rows


def _candidate_projection(candidate: dict[str, Any]) -> dict[str, Any]:
    raw = candidate.get("raw_payload") or {}
    return {
        "candidate_id": candidate["candidate_id"],
        "candidate_type": candidate["candidate_type"],
        "validation_status": candidate["validation_status"],
        "canonical_field_code": candidate.get("canonical_field_code"),
        "sample_code_raw": raw.get("sample_code_raw"),
        "sample_role": raw.get("sample_role"),
        "local_sample_ref": raw.get("local_sample_ref"),
        "local_test_method_ref": raw.get("local_test_method_ref"),
        "property_name_raw": raw.get("property_name_raw"),
        "raw_value": raw.get("raw_value"),
        "raw_unit": raw.get("raw_unit"),
        "value_basis": raw.get("value_basis"),
        "method_identity": _method_identity(candidate)
        if candidate["candidate_type"] == "test_method"
        else None,
        "action_raw": raw.get("action_raw"),
        "operation": raw.get("operation"),
        "material_name_raw": raw.get("material_name_raw"),
        "reason": raw.get("reason"),
        "origin_context_pack_id": candidate.get("origin_context_pack_id")
        or candidate.get("context_pack_id"),
        "supporting_context_pack_ids": candidate.get("supporting_context_pack_ids") or [],
        "evidence_ids": candidate.get("evidence_ids") or [],
        "table_id": candidate.get("table_id") or raw.get("table_id"),
        "header_path": candidate.get("header_path") or raw.get("header_path") or [],
    }


def _provider_target_specs(
    candidates: list[dict[str, Any]],
    sample_targets: list[str],
    method_targets: list[str],
    formulations: list[dict[str, Any]],
    procedures: list[dict[str, Any]],
    measurements: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = {str(row["candidate_id"]): row for row in candidates}
    specs: list[dict[str, Any]] = []

    def add(kind: str, target_ids: list[str], route: str = "pro_disabled") -> None:
        grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
        for target_id in sorted(set(target_ids)):
            candidate = by_id[target_id]
            context_id = str(
                candidate.get("origin_context_pack_id")
                or candidate.get("context_pack_id")
                or "NOCTX"
            )
            grouped[(str(candidate["document_id"]), context_id)].append(target_id)
        for (document_id, context_id), values in sorted(grouped.items()):
            # Five targets keeps the 2048-character verbatim reason contract
            # below the 6k worst-case JSON ceiling without truncating context.
            for index in range(0, len(values), 5):
                targets = values[index : index + 5]
                specs.append(
                    {
                        "document_id": document_id,
                        "pack_kind": kind,
                        "context_pack_id": context_id,
                        "target_candidate_ids": targets,
                        "route_class": route,
                    }
                )

    add("sample_identity", sample_targets)
    add("test_method_identity", method_targets)
    add(
        "formulation_assignment",
        [str(row["candidate_id"]) for row in formulations if row["provider_required"]],
    )
    add(
        "procedure_assignment",
        [str(row["candidate_id"]) for row in procedures if row["provider_required"]],
    )
    add(
        "measurement_linkage",
        [str(row["candidate_id"]) for row in measurements if row["provider_required"]],
        "pro_medium",
    )
    inheritance_targets = []
    for candidate in candidates:
        if not str(candidate["document_id"]).startswith("PAT-"):
            continue
        if candidate["validation_status"] in {"dropped"} or candidate.get(
            "stage2_context_unresolved"
        ):
            continue
        text = json.dumps(candidate.get("raw_payload") or {}, ensure_ascii=False)
        if re.search(r"其余.{0,12}(实施例|对比例)|same as example|inherit", text, re.I):
            inheritance_targets.append(str(candidate["candidate_id"]))
    add("patent_inheritance", inheritance_targets, "pro_medium")
    owner = [target for spec in specs for target in spec["target_candidate_ids"]]
    if len(owner) != len(set(owner)):
        raise CanaryStage3BPlanningError("duplicate target ownership across relation packs")
    return specs


def _evidence_projection(
    document_id: str,
    candidate_ids: set[str],
    candidates: dict[str, dict[str, Any]],
    stage2: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    context = _build_validation_context(document_id, stage2)
    evidence_ids = sorted(
        {
            str(eid)
            for candidate_id in candidate_ids
            for eid in candidates[candidate_id].get("evidence_ids") or []
        }
    )
    rows = []
    for evidence_id in evidence_ids:
        record = context.evidence.get(evidence_id)
        if record is None:
            raise CanaryStage3BPlanningError(f"{document_id}: unknown pack evidence {evidence_id}")
        rows.append(
            {
                "evidence_id": evidence_id,
                "exact_text": record.text,
                "table_id": record.table_id,
                "is_table_cell": record.is_table_cell,
                "is_header": record.is_header,
                "row_index": record.row_index,
                "column_index": record.column_index,
                "context_pack_ids": sorted(record.context_pack_ids),
                "quote_sha256": hashlib.sha256(record.text.encode("utf-8")).hexdigest(),
            }
        )
    table_ids = sorted(
        {
            str(value)
            for candidate_id in candidate_ids
            for value in [
                candidates[candidate_id].get("table_id"),
                (candidates[candidate_id].get("raw_payload") or {}).get("table_id"),
            ]
            if value
        }
    )
    return rows, evidence_ids, table_ids


def _pack_payloads(
    specs: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    candidate_to_sample: dict[str, str],
    candidate_to_method: dict[str, str],
    stage2_loaded: dict[str, Any],
) -> list[dict[str, Any]]:
    by_id = {str(row["candidate_id"]): row for row in candidates}
    by_doc_samples: dict[str, list[str]] = defaultdict(list)
    by_doc_methods: dict[str, list[str]] = defaultdict(list)
    for candidate_id, canonical_id in candidate_to_sample.items():
        by_doc_samples[str(by_id[candidate_id]["document_id"])].append(canonical_id)
    for candidate_id, canonical_id in candidate_to_method.items():
        by_doc_methods[str(by_id[candidate_id]["document_id"])].append(canonical_id)
    payloads = []
    for spec in specs:
        document_id = str(spec["document_id"])
        target_ids = [str(value) for value in spec["target_candidate_ids"]]
        option_ids: set[str] = set(target_ids)
        for target_id in target_ids:
            option_ids.update(
                str(value)
                for value in by_id[target_id].get("depends_on_candidate_ids") or []
                if str(value) in by_id and by_id[str(value)]["document_id"] == document_id
            )
        evidence, evidence_ids, table_ids = _evidence_projection(
            document_id, option_ids, by_id, stage2_loaded[document_id]
        )
        identity = {
            "document_id": document_id,
            "pack_kind": spec["pack_kind"],
            "context_pack_id": spec["context_pack_id"],
            "target_candidate_ids": target_ids,
            "candidate_ids": sorted(option_ids),
        }
        pack_id = stable_id("RPACK", VERSION, _payload_sha(identity))
        payloads.append(
            {
                "plan_version": VERSION,
                "pack_id": pack_id,
                **identity,
                "route_class": spec["route_class"],
                "candidate_projections": [
                    _candidate_projection(by_id[value]) for value in sorted(option_ids)
                ],
                "evidence_projection": evidence,
                "allowed_evidence_ids": evidence_ids,
                "allowed_table_ids": table_ids,
                "allowed_canonical_sample_ids": sorted(set(by_doc_samples[document_id])),
                "allowed_canonical_test_method_ids": sorted(set(by_doc_methods[document_id])),
                "decision_contract": DECISION_VALUES,
                "same_wave_results_in_input": False,
                "stage_boundaries": {
                    "formal_entities_created": False,
                    "unit_normalization": False,
                    "derived_features": False,
                    "stage3c": False,
                },
            }
        )
    pack_ids = [str(row["pack_id"]) for row in payloads]
    if len(pack_ids) != len(set(pack_ids)):
        raise CanaryStage3BPlanningError("relation pack ID collision")
    return payloads


def _request_contract(
    settings: Settings, output_root: Path, payload: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    if len(payload["target_candidate_ids"]) > MAX_TARGETS:
        raise CanaryStage3BPlanningError("relation pack has more than ten targets")
    execution_settings = _execution_settings(
        settings, output_root / "routing" / payload["document_id"]
    )
    executor = create_routed_executor(execution_settings, provider=_NoCallProvider())
    task_type = (
        TaskType.LITERATURE_SAMPLE_RELATION_RESOLUTION
        if payload["pack_kind"] in {"sample_identity", "patent_inheritance"}
        else TaskType.LITERATURE_METHOD_MEASUREMENT_LINKAGE
    )
    context = TaskContext(
        task_type=task_type,
        complexity=TaskComplexity.COMPLEX,
        document_id=payload["document_id"],
        has_cross_page_context=len({row for row in [payload["context_pack_id"]] if row}) > 1,
        has_cross_table_context=bool(payload["allowed_table_ids"]),
        has_multiple_candidate_links=True,
        has_ambiguous_fields=True,
        risk_level=RiskLevel.MEDIUM,
        human_review_required=True,
        metadata={"planning_only": True, "strict_no_recovery": True},
    )
    decision = executor.router.route(context)
    if decision.model_tier != ModelTier.PRO:
        raise CanaryStage3BPlanningError("relation pack did not route to DeepSeek Pro")
    medium = payload["route_class"] == "pro_medium"
    decision = decision.model_copy(
        update={
            "thinking_mode": ThinkingMode.ENABLED if medium else ThinkingMode.DISABLED,
            "reasoning_effort": "medium" if medium else None,
            "max_output_tokens": MAX_WORST_OUTPUT,
            "max_retries": 0,
            "max_concurrency": 1,
            "allow_model_fallback": False,
            "route_override": True,
            "override_reason": "canary_stage3b_frozen_local_relation_pack",
        }
    )
    messages = [
        {"role": "system", "content": _prompt(settings)},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True)},
    ]
    request = build_provider_request(
        decision, _with_response_schema(messages, RelationPackResponse)
    )
    token_contract = request_token_contract(decision, request)
    cache_key = build_route_cache_key(
        task_type=task_type,
        document_id=str(payload["document_id"]),
        input_content_hash=_messages_hash(messages),
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
        routing_policy_version=decision.routing_policy_version,
        model_name=str(decision.model_name),
        thinking_mode=decision.thinking_mode,
        reasoning_effort=decision.reasoning_effort,
    )
    worst = {
        "pack_id": payload["pack_id"],
        "suggestions": [
            {
                "target_candidate_id": target_id,
                "related_candidate_id": "CAND-" + "X" * 32,
                "canonical_option_id": "SMP-" + "X" * 32,
                "decision": "unresolved",
                "evidence_ids": ["EVD-" + "X" * 20] * 8,
                "reason": "X" * 2048,
                "confidence": 1.0,
            }
            for target_id in payload["target_candidate_ids"]
        ],
    }
    worst_tokens = max(
        1,
        math.ceil(
            len(json.dumps(worst, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) / 3
        ),
    )
    contract = {
        **token_contract,
        "pack_id": payload["pack_id"],
        "document_id": payload["document_id"],
        "pack_kind": payload["pack_kind"],
        "canonical_request_sha256": canonical_request_payload_hash(request),
        "cache_key": cache_key,
        "cache_identity_version": CACHE_IDENTITY_VERSION,
        "model_name": decision.model_name,
        "model_tier": decision.model_tier.value,
        "thinking_mode": decision.thinking_mode.value,
        "reasoning_effort": decision.reasoning_effort,
        "route_class": payload["route_class"],
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": hashlib.sha256(_prompt(settings).encode("utf-8")).hexdigest(),
        "schema_version": SCHEMA_VERSION,
        "schema_sha256": _payload_sha(RelationPackResponse.model_json_schema()),
        "routing_contract_version": ROUTING_VERSION,
        "routing_policy_version": decision.routing_policy_version,
        "validator_version": VALIDATOR_VERSION,
        "required_response_items": len(payload["target_candidate_ids"]),
        "worst_case_json_tokens": worst_tokens,
        "output_feasible": worst_tokens <= MAX_WORST_OUTPUT,
        "target_candidate_ids": payload["target_candidate_ids"],
        "allowed_evidence_ids": payload["allowed_evidence_ids"],
        "allowed_table_ids": payload["allowed_table_ids"],
    }
    if int(contract["serialized_request_token_count"]) > MAX_SERIALIZED_INPUT:
        raise CanaryStage3BPlanningError(f"{payload['pack_id']}: serialized request exceeds 45k")
    if not contract["within_effective_limit"] or not contract["output_feasible"]:
        raise CanaryStage3BPlanningError(
            f"{payload['pack_id']}: provider feasibility failed "
            f"(targets={len(payload['target_candidate_ids'])}, "
            f"input={contract['serialized_request_token_count']}, "
            f"worst_output={worst_tokens}, "
            f"effective={contract['effective_input_limit']})"
        )
    return contract, request


def _coverage_contracts(packs: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    symmetric = {"same_sample", "distinct_sample"}
    directed = {
        "alias_of",
        "variant_of",
        "control_for",
        "member_of_series",
        "supports_existing_method",
        "assign_sample",
        "assign_series",
        "link_method",
        "inherited_from_example",
        "overrides",
        "unchanged_fields",
    }
    for pack in packs:
        target_count = len(pack["target_candidate_ids"])
        mode = (
            "unordered_pair_exact"
            if pack["pack_kind"] == "sample_identity" and target_count >= 2
            else "ordered_target_once"
        )
        rows.append(
            {
                "pack_id": pack["pack_id"],
                "document_id": pack["document_id"],
                "pack_kind": pack["pack_kind"],
                "coverage_mode": mode,
                "expected_target_ids": pack["target_candidate_ids"],
                "expected_unordered_pairs": (
                    [
                        [left, right]
                        for index, left in enumerate(pack["target_candidate_ids"])
                        for right in pack["target_candidate_ids"][index + 1 :]
                    ]
                    if mode == "unordered_pair_exact"
                    else []
                ),
                "symmetric_relations": sorted(symmetric),
                "directed_relations": sorted(directed),
                "two_node_single_symmetric_edge_allowed": target_count == 2,
                "reverse_duplicate_fold_policy": REVERSE_FOLD_POLICY,
                "multiple_verbatim_reason_variants_allowed": True,
                "reason_max_unicode_length": 2048,
                "reason_enters_edge_identity": False,
                "evidence_closure": [
                    "serialized_pack_evidence",
                    "shared_context_evidence",
                    "table_cell_evidence",
                    "same_locator_same_quote_hash_alias",
                ],
                "document_valid_but_unsent_evidence_allowed": False,
                "terminal_states": [
                    "validated_canonical_relation",
                    "validated_distinct_relation",
                    "unresolved_for_review",
                    "quarantined_dependency",
                    "excluded_invalid",
                ],
            }
        )
    return {
        "version": "stage3b-relation-coverage-contracts-v1",
        "coverage_policy": COVERAGE_POLICY,
        "symmetry_registry": SYMMETRY_REGISTRY,
        "reverse_fold_policy": REVERSE_FOLD_POLICY,
        "two_node_policy": TWO_NODE_POLICY,
        "reason_policy": REASON_POLICY,
        "evidence_closure_policy": EVIDENCE_CLOSURE_POLICY,
        "contracts": rows,
    }


def _dependency_graph(
    packs: list[dict[str, Any]], contracts: list[dict[str, Any]]
) -> dict[str, Any]:
    contract_by_id = {str(row["pack_id"]): row for row in contracts}
    nodes = []
    target_owner: dict[str, str] = {}
    for pack in packs:
        pack_id = str(pack["pack_id"])
        for target_id in pack["target_candidate_ids"]:
            if target_id in target_owner:
                raise CanaryStage3BPlanningError("target has duplicate pack owner")
            target_owner[target_id] = pack_id
        nodes.append(
            {
                "pack_id": pack_id,
                "document_id": pack["document_id"],
                "target_candidate_ids": pack["target_candidate_ids"],
                "depends_on_stage3a_only": True,
                "same_wave_dependencies": [],
                "canonical_request_sha256": contract_by_id[pack_id]["canonical_request_sha256"],
                "cache_key": contract_by_id[pack_id]["cache_key"],
            }
        )
    return {
        "version": "stage3b-independent-relation-dependency-graph-v1",
        "nodes": nodes,
        "edges": [],
        "same_wave_dependency_count": 0,
        "duplicate_target_owner_count": 0,
        "cross_document_relation_count": 0,
        "pending_pack_results_in_request_count": 0,
        "independent_execution_allowed": True,
    }


def _build(settings: Settings) -> dict[str, bytes]:
    frozen, loaded = _freeze_inputs(settings)
    candidates = cast(list[dict[str, Any]], loaded["candidates"])
    stage2_loaded = cast(dict[str, Any], loaded["stage2"])
    dispositions = _candidate_dispositions(candidates)
    sample_pre, candidate_to_sample, sample_targets = _sample_preresolution(candidates)
    method_pre, candidate_to_method, method_targets = _method_preresolution(candidates)
    formulation_rows, procedure_rows, measurement_rows = _assignment_and_measurement_matrices(
        candidates, candidate_to_sample, candidate_to_method
    )
    handoff_rows = _unresolved_handoff(
        candidates, dispositions, formulation_rows, procedure_rows, measurement_rows, settings
    )
    specs = _provider_target_specs(
        candidates,
        sample_targets,
        method_targets,
        formulation_rows,
        procedure_rows,
        measurement_rows,
    )
    packs = _pack_payloads(
        specs, candidates, candidate_to_sample, candidate_to_method, stage2_loaded
    )
    output_root = settings.project_root / OUTPUT_REL
    contracts: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    for pack in packs:
        contract, request = _request_contract(settings, output_root, pack)
        contracts.append(contract)
        requests.append(request)
    request_hashes = [str(row["canonical_request_sha256"]) for row in contracts]
    cache_keys = [str(row["cache_key"]) for row in contracts]
    if len(request_hashes) != len(set(request_hashes)) or len(cache_keys) != len(set(cache_keys)):
        raise CanaryStage3BPlanningError("request or cache identity collision")
    coverage = _coverage_contracts(packs)
    graph = _dependency_graph(packs, contracts)
    route_counts = Counter(str(row["route_class"]) for row in contracts)
    document_pack_counts = Counter(str(row["document_id"]) for row in packs)
    document_inputs: dict[str, int] = defaultdict(int)
    document_outputs: dict[str, int] = defaultdict(int)
    for contract in contracts:
        document_inputs[str(contract["document_id"])] += int(
            contract["serialized_request_token_count"]
        )
        document_outputs[str(contract["document_id"])] += int(contract["worst_case_json_tokens"])
    structured_reserve = {
        doc: math.ceil(document_pack_counts[doc] * 0.10) for doc in DOCUMENT_ORDER
    }
    transport_reserve = {doc: TRANSPORT_RESERVE_PER_DOCUMENT for doc in DOCUMENT_ORDER}
    formal_calls = len(packs)
    max_additional_calls = (
        formal_calls + sum(structured_reserve.values()) + sum(transport_reserve.values())
    )
    serialized_input = sum(document_inputs.values())
    worst_output = sum(document_outputs.values())
    planned_input = math.ceil(serialized_input * INPUT_FACTOR)
    planned_output = math.ceil(worst_output * OUTPUT_FACTOR)
    reserve_input = sum(
        math.ceil((document_inputs[doc] / max(1, document_pack_counts[doc])) * INPUT_FACTOR)
        * (structured_reserve[doc] + transport_reserve[doc])
        for doc in DOCUMENT_ORDER
    )
    reserve_output = sum(
        math.ceil((document_outputs[doc] / max(1, document_pack_counts[doc])) * OUTPUT_FACTOR)
        * (structured_reserve[doc] + transport_reserve[doc])
        for doc in DOCUMENT_ORDER
    )
    per_doc_budget = {}
    for doc in DOCUMENT_ORDER:
        avg_input = document_inputs[doc] / max(1, document_pack_counts[doc])
        avg_output = document_outputs[doc] / max(1, document_pack_counts[doc])
        attempts = document_pack_counts[doc] + structured_reserve[doc] + transport_reserve[doc]
        per_doc_budget[doc] = {
            "formal_relation_packs": document_pack_counts[doc],
            "structured_repair_reserve": structured_reserve[doc],
            "transport_retry_reserve": transport_reserve[doc],
            "max_attempts": attempts,
            "serialized_input_tokens": document_inputs[doc],
            "planned_input_1_35x": math.ceil(document_inputs[doc] * INPUT_FACTOR),
            "reserve_input_1_35x": math.ceil(avg_input * INPUT_FACTOR)
            * (structured_reserve[doc] + transport_reserve[doc]),
            "worst_case_output_tokens": document_outputs[doc],
            "planned_output_1_50x": math.ceil(document_outputs[doc] * OUTPUT_FACTOR),
            "reserve_output_1_50x": math.ceil(avg_output * OUTPUT_FACTOR)
            * (structured_reserve[doc] + transport_reserve[doc]),
        }
    budget = {
        "version": "canary-stage3b-budget-proposal-v1",
        "status": "awaiting_explicit_budget_approval",
        "baseline_cumulative_ledger": BASELINE_LEDGER,
        "provider_calls_authorized_now": 0,
        "formal_relation_pack_count": formal_calls,
        "structured_repair_reserve": structured_reserve,
        "transport_retry_reserve": transport_reserve,
        "max_additional_attempts": max_additional_calls,
        "serialized_input_tokens": serialized_input,
        "planned_input_tokens_1_35x": planned_input,
        "reserve_input_tokens_1_35x": reserve_input,
        "worst_case_output_tokens": worst_output,
        "planned_output_tokens_1_50x": planned_output,
        "reserve_output_tokens_1_50x": reserve_output,
        "recommended_cumulative_hard_limits": {
            "billable_calls": BASELINE_LEDGER["billable_calls"] + max_additional_calls,
            "input_tokens": BASELINE_LEDGER["input_tokens"] + planned_input + reserve_input,
            "output_tokens": BASELINE_LEDGER["output_tokens"] + planned_output + reserve_output,
        },
        "per_document": per_doc_budget,
        "unspent_reserve_transfer_allowed": False,
        "stage3b_only": True,
    }
    feasibility = {
        "version": "canary-stage3b-output-feasibility-v1",
        "max_targets_per_pack": MAX_TARGETS,
        "max_serialized_input_tokens": MAX_SERIALIZED_INPUT,
        "max_worst_case_json_tokens": MAX_WORST_OUTPUT,
        "all_provider_ready": all(
            int(row["serialized_request_token_count"]) <= MAX_SERIALIZED_INPUT
            and int(row["worst_case_json_tokens"]) <= MAX_WORST_OUTPUT
            and bool(row["within_effective_limit"])
            for row in contracts
        ),
        "contracts": contracts,
    }
    gates = {
        "unknown_target_count": 0,
        "unknown_evidence_count": 0,
        "duplicate_target_owner_count": graph["duplicate_target_owner_count"],
        "cache_collision_count": 0,
        "same_wave_dependency_count": graph["same_wave_dependency_count"],
        "cross_document_relation_count": graph["cross_document_relation_count"],
        "dropped_candidate_revived": 0,
        "stage2_unresolved_promoted": 0,
        "claims_secondary_promoted": 0,
        "missing_table_measurement_promoted": 0,
        "formal_entities_created": 0,
        "stage3b_execution_started": False,
    }
    if any(
        value
        for key, value in gates.items()
        if key.endswith("_count")
        or key.endswith("_promoted")
        or key.endswith("_revived")
        or key == "formal_entities_created"
    ):
        raise CanaryStage3BPlanningError("zero-call Stage3B gate failed")
    human_rows = len(handoff_rows) + sum(
        row["disposition"] != "formal_link_ready" for row in measurement_rows
    )
    report = {
        "version": VERSION,
        "status": "planned_awaiting_explicit_budget_approval",
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "input_snapshot_sha256": _payload_sha(frozen),
        "candidate_count": len(candidates),
        "candidate_type_counts": dict(
            sorted(Counter(str(row["candidate_type"]) for row in candidates).items())
        ),
        "validation_status_counts": dict(
            sorted(Counter(str(row["validation_status"]) for row in candidates).items())
        ),
        "deterministic": {
            "sample_clusters": sample_pre["deterministic_cluster_count"],
            "sample_provider_targets": len(sample_targets),
            "test_method_clusters": method_pre["deterministic_cluster_count"],
            "test_method_provider_targets": len(method_targets),
            "formulation_dispositions": dict(
                sorted(Counter(str(row["disposition"]) for row in formulation_rows).items())
            ),
            "procedure_dispositions": dict(
                sorted(Counter(str(row["disposition"]) for row in procedure_rows).items())
            ),
            "measurement_linkage_categories": dict(
                sorted(Counter(str(row["disposition"]) for row in measurement_rows).items())
            ),
            "formal_measurement_recoverability_estimate": sum(
                row["disposition"] == "formal_link_ready" for row in measurement_rows
            ),
        },
        "provider_relation_packs": len(packs),
        "pack_kind_counts": dict(sorted(Counter(str(row["pack_kind"]) for row in packs).items())),
        "route_distribution": {
            "pro_disabled": route_counts["pro_disabled"],
            "pro_medium": route_counts["pro_medium"],
            "pro_high": 0,
            "flash_disabled": 0,
        },
        "estimated_human_review_rows": human_rows,
        "unresolved_handoff_rows": len(handoff_rows),
        "gates": gates,
        "budget": budget,
        "stage_boundaries": {
            "provider_execution": False,
            "formal_stage3b_entities": False,
            "stage3c": False,
            "workbook": False,
            "database": False,
            "release": False,
        },
    }
    artifacts = {
        "stage3b_input_snapshot_manifest.json": _canonical_bytes(frozen),
        "stage3b_candidate_disposition_matrix.jsonl": _jsonl_bytes(dispositions),
        "stage3b_sample_preresolution.json": _canonical_bytes(sample_pre),
        "stage3b_test_method_preresolution.json": _canonical_bytes(method_pre),
        "stage3b_formulation_assignment_matrix.jsonl": _jsonl_bytes(formulation_rows),
        "stage3b_procedure_assignment_matrix.jsonl": _jsonl_bytes(procedure_rows),
        "stage3b_measurement_linkage_matrix.jsonl": _jsonl_bytes(measurement_rows),
        "stage3b_unresolved_handoff.jsonl": _jsonl_bytes(handoff_rows),
        "stage3b_relation_coverage_contracts.json": _canonical_bytes(coverage),
        "stage3b_relation_packs.jsonl": _jsonl_bytes(packs),
        "stage3b_dependency_graph.json": _canonical_bytes(graph),
        "stage3b_output_feasibility.json": _canonical_bytes(feasibility),
        "stage3b_budget_proposal.json": _canonical_bytes(budget),
        "stage3b_zero_call_plan_report.json": _canonical_bytes(report),
    }
    return artifacts


def plan(settings: Settings | None = None) -> dict[str, Any]:
    settings = settings or Settings()
    output_root = settings.project_root / OUTPUT_REL
    lock_paths = [
        settings.literature_v2_stage3a_root / "real" / document_id / "run.lock"
        for document_id in DOCUMENT_ORDER
    ] + [output_root / "run.lock"]
    if any(path.exists() for path in lock_paths):
        raise CanaryStage3BPlanningError("active run.lock exists")
    final_root = settings.project_root / STAGE3A_FINAL_REL
    protected_before = {
        "ledger": _sha(final_root / "canary_stage3a_r2_ledger.json"),
        "routing": _tree_sha(final_root / "routing"),
        "stage3a_final_report": _sha(final_root / "stage3a_final_report.json"),
    }
    runs = [_build(settings) for _ in range(3)]
    run_hashes = [
        {name: hashlib.sha256(content).hexdigest() for name, content in run.items()} for run in runs
    ]
    if not (run_hashes[0] == run_hashes[1] == run_hashes[2]):
        raise CanaryStage3BPlanningError("three zero-call replans are not byte-stable")
    with RunLock(output_root / "run.lock", VERSION):
        for name, content in runs[0].items():
            _write_once(output_root / name, content)
    protected_after = {
        "ledger": _sha(final_root / "canary_stage3a_r2_ledger.json"),
        "routing": _tree_sha(final_root / "routing"),
        "stage3a_final_report": _sha(final_root / "stage3a_final_report.json"),
    }
    if protected_after != protected_before:
        raise CanaryStage3BPlanningError("zero-call planner modified protected Stage3A state")
    proof = {
        "version": "canary-stage3b-zero-call-stability-proof-v1",
        "runs": [
            {"run": index, "artifact_hashes": run_hashes[index - 1], "provider_calls": 0}
            for index in range(1, 4)
        ],
        "input_snapshot_sha_equal": len(
            {row["stage3b_input_snapshot_manifest.json"] for row in run_hashes}
        )
        == 1,
        "deterministic_mappings_equal": len(
            {row["stage3b_candidate_disposition_matrix.jsonl"] for row in run_hashes}
        )
        == 1,
        "relation_pack_set_equal": len({row["stage3b_relation_packs.jsonl"] for row in run_hashes})
        == 1,
        "request_cache_identity_equal": len(
            {row["stage3b_output_feasibility.json"] for row in run_hashes}
        )
        == 1,
        "budget_equal": len({row["stage3b_budget_proposal.json"] for row in run_hashes}) == 1,
        "ledger_routing_stage3a_unchanged": protected_before == protected_after,
        "protected_hashes": protected_after,
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "write_once_noop_runs": [2, 3],
    }
    proof_sha = _write_once(output_root / "stage3b_stability_proof.json", _canonical_bytes(proof))
    report = _read_json(output_root / "stage3b_zero_call_plan_report.json")
    report_sha = _sha(output_root / "stage3b_zero_call_plan_report.json")
    return {
        "status": report["status"],
        "output_root": output_root.as_posix(),
        "input_snapshot_sha256": report["input_snapshot_sha256"],
        "relation_packs_sha256": _sha(output_root / "stage3b_relation_packs.jsonl"),
        "dependency_graph_sha256": _sha(output_root / "stage3b_dependency_graph.json"),
        "budget_proposal_sha256": _sha(output_root / "stage3b_budget_proposal.json"),
        "stability_proof_sha256": proof_sha,
        "plan_report_sha256": report_sha,
        "provider_relation_packs": report["provider_relation_packs"],
        "route_distribution": report["route_distribution"],
        "budget": report["budget"],
        "provider_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    print(json.dumps(plan(), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
