"""Zero-provider Stage 3B planning for the approved THS thesis.

The planner reuses the existing Stage 3B normalization, stable-ID, routing,
cache-key, and validation contracts.  It writes a new revision only; existing
Stage 3B/3C/review artifacts remain untouched and are recorded as stale
lineage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from backend.core.config import Settings
from backend.llm.routing import create_routed_executor
from backend.llm.routing.executor import (
    _messages_hash,
    _payload_hash,
    _with_response_schema,
    build_provider_request,
    build_route_cache_key,
    request_token_contract,
)
from backend.llm.routing.models import (
    RiskLevel,
    TaskComplexity,
    TaskContext,
    ThinkingMode,
)
from backend.llm.routing.task_types import TaskType
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_completeness_v3_execution import (
    _ledger_usage,
    _NoCallProvider,
    _sha256_file,
)
from backend.services.literature.stage3a_execution_r1_runner import (
    _execution_settings,
)
from backend.services.literature.stage3a_pipeline import (
    _build_validation_context,
    _canonical_json_hash,
    _load_stage2_artifacts,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3b_validation import (
    normalize_sample_code,
    stable_id,
)

DOCUMENT_ID = "THS-EF260825E03E"
PLAN_VERSION = "stage3b-local-relation-planning-v1"
PROMPT_VERSION = "stage3b-relation-pack-v1"
SCHEMA_VERSION = "literature-stage3b-relation-pack-v1"
VALIDATOR_VERSION = "stage3b-relation-pack-validator-v1"
CACHE_IDENTITY_VERSION = "routed-executor-cache-key-v1"
RAW_CAPTURE_POLICY = "provider-raw-response-capture-v1"
TRANSPORT_RETRY_POLICY = "transport-retry-policy-v1"
NOTE_OVERFLOW_POLICY = "nonsemantic-note-overflow-policy-v1"
INPUT_BILLING_FACTOR = 1.35
OUTPUT_BILLING_FACTOR = 1.50
TRANSPORT_RETRY_RESERVE = 3
MAX_TARGETS_PER_PACK = 10
MAX_WORST_CASE_OUTPUT_TOKENS = 6_000
BASELINE_LEDGER = {
    "provider_calls": 447,
    "input_tokens": 7_162_928,
    "output_tokens": 1_805_694,
    "cache_hits": 170,
}
EXPECTED_STAGE3A: dict[str, Any] = {
    "candidate_count": 629,
    "candidate_type_counts": {
        "sample_mention": 60,
        "formulation_fact": 147,
        "procedure_step": 43,
        "test_method": 100,
        "measurement": 279,
    },
    "status_counts": {
        "validated": 278,
        "unmapped": 19,
        "dropped": 87,
        "quarantined": 245,
    },
}
STAGE3A_FILENAMES = {
    "candidates": "extraction_candidates.jsonl",
    "issues": "extraction_issues.jsonl",
    "evidence_dispositions": "stage3a_evidence_dispositions.jsonl",
    "coverage": "extraction_coverage.json",
    "report": "stage3a_report.json",
    "checkpoint": "stage3a_checkpoint.json",
    "immutable_source_snapshot": "stage3a_audit_input_snapshot.jsonl",
}
REVISION_NAME = "stage3b-plan-r4"

RelationDecision = Literal[
    "same_sample",
    "alias_of",
    "variant_of",
    "control_for",
    "member_of_series",
    "supports_existing_method",
    "distinct_sample",
    "unresolved",
]


class RelationSuggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_candidate_id: str = Field(min_length=1, max_length=96)
    target_candidate_id: str | None = Field(default=None, max_length=96)
    target_canonical_id: str | None = Field(default=None, max_length=96)
    decision: RelationDecision
    evidence_ids: list[str] = Field(default_factory=list, max_length=24)
    reason: str = Field(min_length=1, max_length=160)
    confidence: float = Field(ge=0, le=1)


class RelationPackResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pack_id: str = Field(min_length=1, max_length=96)
    suggestions: list[RelationSuggestion] = Field(
        default_factory=list,
        max_length=10,
    )


class Stage3BPlanningError(RuntimeError):
    """A Stage 3B zero-call planning gate failed closed."""


def validate_relation_pack_response(
    *,
    response: RelationPackResponse,
    payload: dict[str, Any],
) -> None:
    """Validate an LLM relation suggestion against its frozen local pack."""

    if response.pack_id != payload["pack_id"]:
        raise Stage3BPlanningError("relation response pack ID changed")
    target_ids = {str(value) for value in payload["target_candidate_ids"]}
    source_ids = [row.source_candidate_id for row in response.suggestions]
    if len(source_ids) != len(set(source_ids)) or set(source_ids) != target_ids:
        raise Stage3BPlanningError("relation response target coverage changed")
    candidate_ids = {str(value) for value in payload["candidate_ids"]}
    evidence_ids = {str(value) for value in payload["allowed_evidence_ids"]}
    canonical_ids = {
        str(value)
        for value in (
            list(payload["allowed_canonical_sample_ids"])
            + list(payload["allowed_canonical_test_method_ids"])
        )
    }
    for suggestion in response.suggestions:
        if suggestion.target_candidate_id not in {None, ""} and (
            suggestion.target_candidate_id not in candidate_ids
        ):
            raise Stage3BPlanningError("relation response used candidate outside pack")
        if suggestion.target_canonical_id not in {None, ""} and (
            suggestion.target_canonical_id not in canonical_ids
        ):
            raise Stage3BPlanningError("relation response used canonical ID outside pack")
        if not suggestion.evidence_ids or not set(suggestion.evidence_ids).issubset(
            evidence_ids
        ):
            raise Stage3BPlanningError("relation response lacks pack-bound evidence")


def _canonical_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _canonical_jsonl(rows: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")


def _write_once(path: Path, data: bytes) -> None:
    if path.is_file():
        if path.read_bytes() != data:
            raise Stage3BPlanningError(f"write-once artifact changed: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _prompt(settings: Settings) -> str:
    return (
        settings.project_root / "backend/prompts/literature_v2/stage3b_relation_pack_v1.txt"
    ).read_text(encoding="utf-8")


def _stage3a_gate(
    *,
    stage3a_dir: Path,
    stage4_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    validation = validate_stage3a_artifact_set(stage3a_dir)
    if not validation.get("valid"):
        raise Stage3BPlanningError("Stage 3A artifact set is not valid")
    candidates = _read_jsonl(stage3a_dir / STAGE3A_FILENAMES["candidates"])
    report = _read_json(stage3a_dir / STAGE3A_FILENAMES["report"])
    coverage = _read_json(stage3a_dir / STAGE3A_FILENAMES["coverage"])
    type_counts = Counter(str(row["candidate_type"]) for row in candidates)
    status_counts = Counter(str(row["validation_status"]) for row in candidates)
    if (
        len(candidates) != EXPECTED_STAGE3A["candidate_count"]
        or dict(type_counts) != EXPECTED_STAGE3A["candidate_type_counts"]
        or any(
            status_counts[key] != value for key, value in EXPECTED_STAGE3A["status_counts"].items()
        )
        or report.get("status") != "extracted"
        or coverage.get("missed_evidence_ids") != []
    ):
        raise Stage3BPlanningError("Stage 3A frozen counts changed")
    dispositions = _read_jsonl(stage3a_dir / STAGE3A_FILENAMES["evidence_dispositions"])
    aa = [row for row in dispositions if row.get("evidence_id") == "EVD-AA96A1980BA5D60E4148"]
    if len(aa) != 1 or aa[0].get("disposition") != "unresolved_for_review":
        raise Stage3BPlanningError("EVD-AA96 review disposition changed")
    appearance = [
        row
        for row in candidates
        if row.get("extraction_batch_id") == "BATCH-REPAIR-8AAD-APPEARANCE"
    ]
    if (
        len(appearance) != 3
        or any(row.get("validation_status") != "quarantined" for row in appearance)
        or any(row.get("canonical_field_code") is not None for row in appearance)
    ):
        raise Stage3BPlanningError("appearance quarantine contract changed")
    formal_orphans = [
        row
        for row in candidates
        if row.get("candidate_type") == "measurement"
        and row.get("validation_status") == "validated"
        and len(row.get("depends_on_candidate_ids") or []) < 2
    ]
    if formal_orphans:
        raise Stage3BPlanningError("formal Measurement orphan baseline changed")
    final_report = _read_json(
        stage4_dir / "stage3a_completeness_repair_wave_8aad_final_report.json"
    )
    if (
        final_report.get("formal_measurement_orphan_count") != 0
        or (final_report.get("resume_proof") or {}).get("new_billable_calls") != 0
        or not (final_report.get("resume_proof") or {}).get("hashes_unchanged")
    ):
        raise Stage3BPlanningError("Stage3A-only resume proof changed")
    if _ledger_usage(stage4_dir / "billable_budget_ledger.json") != BASELINE_LEDGER:
        raise Stage3BPlanningError("cumulative ledger baseline changed")
    hashes = {
        key: _sha256_file(stage3a_dir / filename) for key, filename in STAGE3A_FILENAMES.items()
    }
    return candidates, report, hashes


def _input_snapshot_rows(
    *,
    candidates: list[dict[str, Any]],
    stage3a_dir: Path,
    stage3a_hashes: dict[str, str],
    report: dict[str, Any],
) -> list[dict[str, Any]]:
    dispositions = _read_jsonl(stage3a_dir / STAGE3A_FILENAMES["evidence_dispositions"])
    rows = [
        {
            "record_type": "snapshot_metadata",
            "document_id": DOCUMENT_ID,
            "stage3a_artifact_status": "valid",
            "stage3a_hashes": stage3a_hashes,
            "schema_version": report["schema_version"],
            "field_dictionary_version": report["field_dictionary_version"],
            "locator_version": report["locator_version"],
            "artifact_version": report["artifact_version"],
            "candidate_count": len(candidates),
        }
    ]
    rows.extend(
        {
            "record_type": "candidate",
            "candidate_id": row["candidate_id"],
            "payload": row,
        }
        for row in sorted(candidates, key=lambda item: str(item["candidate_id"]))
    )
    rows.extend(
        {
            "record_type": "evidence_disposition",
            "evidence_id": row["evidence_id"],
            "payload": row,
        }
        for row in sorted(dispositions, key=lambda item: str(item["evidence_id"]))
    )
    return rows


def _evidence_review_issues() -> list[dict[str, Any]]:
    return [
        {
            "issue_id": stable_id("EISSUE", DOCUMENT_ID, "EVD-AA96A1980BA5D60E4148"),
            "document_id": DOCUMENT_ID,
            "issue_scope": "evidence",
            "evidence_id": "EVD-AA96A1980BA5D60E4148",
            "status": "unresolved_for_review",
            "candidate_id": None,
            "candidate_unresolved": False,
            "reason": "Distinct-locator 250 mL evidence has ambiguous sample identity.",
            "source": "stage3a_evidence_disposition",
        }
    ]


def _sample_preparse(
    candidates: list[dict[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, str],
    dict[str, dict[str, Any]],
]:
    samples = [row for row in candidates if row["candidate_type"] == "sample_mention"]
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    mappings: list[dict[str, Any]] = []
    candidate_to_sample: dict[str, str] = {}
    canonical_samples: dict[str, dict[str, Any]] = {}
    for row in samples:
        raw = row.get("raw_payload") or {}
        code = str(raw.get("sample_code_raw") or "").strip()
        normalized = normalize_sample_code(code) if code else ""
        if row["validation_status"] != "validated":
            mappings.append(
                {
                    "candidate_id": row["candidate_id"],
                    "sample_code_raw": code or None,
                    "normalized_sample_code": normalized or None,
                    "status": "excluded_stage3a_status",
                    "stage3a_status": row["validation_status"],
                    "canonical_sample_id": None,
                    "evidence_ids": row.get("evidence_ids") or [],
                }
            )
            continue
        if not normalized:
            mappings.append(
                {
                    "candidate_id": row["candidate_id"],
                    "sample_code_raw": None,
                    "normalized_sample_code": None,
                    "local_ref": raw.get("local_ref"),
                    "status": "provider_relation_required",
                    "stage3a_status": row["validation_status"],
                    "canonical_sample_id": None,
                    "context_pack_id": row["context_pack_id"],
                    "evidence_ids": row.get("evidence_ids") or [],
                    "merge_prohibitions": [
                        "same_250_ml",
                        "same_raw_material",
                        "same_measurement_value",
                        "similar_natural_language",
                        "same_quote_different_locator",
                        "nearby_section",
                    ],
                }
            )
            continue
        clusters[normalized].append(row)
    cluster_rows: list[dict[str, Any]] = []
    for normalized, members in sorted(clusters.items()):
        sample_id = stable_id("SMP", DOCUMENT_ID, normalized)
        evidence_ids = sorted(
            {
                str(evidence_id)
                for member in members
                for evidence_id in member.get("evidence_ids") or []
            }
        )
        codes = sorted(
            {str((member.get("raw_payload") or {}).get("sample_code_raw")) for member in members}
        )
        cluster = {
            "cluster_id": stable_id("SCL", DOCUMENT_ID, normalized),
            "normalized_sample_code": normalized,
            "canonical_sample_id": sample_id,
            "sample_codes": codes,
            "candidate_ids": sorted(str(row["candidate_id"]) for row in members),
            "evidence_ids": evidence_ids,
            "status": "deterministic_exact_code",
            "rule": "normalize_sample_code_exact_v1",
        }
        cluster_rows.append(cluster)
        canonical_samples[sample_id] = cluster
        for member in members:
            candidate_to_sample[str(member["candidate_id"])] = sample_id
            mappings.append(
                {
                    "candidate_id": member["candidate_id"],
                    "sample_code_raw": (member.get("raw_payload") or {}).get("sample_code_raw"),
                    "normalized_sample_code": normalized,
                    "status": "deterministic_exact_code",
                    "stage3a_status": member["validation_status"],
                    "canonical_sample_id": sample_id,
                    "cluster_id": cluster["cluster_id"],
                    "evidence_ids": member.get("evidence_ids") or [],
                }
            )
    mappings.sort(key=lambda row: str(row["candidate_id"]))
    if len(mappings) != 60:
        raise Stage3BPlanningError("sample preparse did not cover 60 candidates")
    return mappings, cluster_rows, candidate_to_sample, canonical_samples


_METHOD_IDENTITY_FIELDS = (
    "property_name_raw",
    "canonical_property_code",
    "conditioning_state",
    "conditioning_medium",
    "conditioning_duration",
    "test_temperature",
    "test_humidity",
    "peel_angle",
    "specimen_width",
    "specimen_width_unit",
    "substrate_pair",
    "test_rate",
    "missing_conditions",
)


def _method_identity(raw: dict[str, Any]) -> dict[str, Any]:
    identity: dict[str, Any] = {}
    for key in _METHOD_IDENTITY_FIELDS:
        value = raw.get(key)
        if isinstance(value, str):
            value = " ".join(value.strip().casefold().split())
        elif isinstance(value, list):
            value = sorted(" ".join(str(item).strip().casefold().split()) for item in value)
        identity[key] = value
    return identity


def _method_preparse(
    candidates: list[dict[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, str],
    dict[str, dict[str, Any]],
]:
    methods = [row for row in candidates if row["candidate_type"] == "test_method"]
    exact: dict[str, list[dict[str, Any]]] = defaultdict(list)
    mappings: list[dict[str, Any]] = []
    candidate_to_method: dict[str, str] = {}
    canonical_methods: dict[str, dict[str, Any]] = {}
    for row in methods:
        raw = row.get("raw_payload") or {}
        identity = _method_identity(raw)
        identity_sha = _canonical_json_hash(identity)
        if row["validation_status"] == "validated":
            exact[identity_sha].append(row)
            continue
        status = (
            "excluded_stage3a_status"
            if row["validation_status"] == "dropped"
            else "provider_relation_required"
        )
        if (
            str(raw.get("property_name_raw") or "") == "外观"
            or row.get("unmapped_concept") == "appearance"
        ):
            status = "quarantine_appearance_no_promotion"
        mappings.append(
            {
                "candidate_id": row["candidate_id"],
                "status": status,
                "stage3a_status": row["validation_status"],
                "canonical_test_method_id": None,
                "identity": identity,
                "identity_sha256": identity_sha,
                "evidence_ids": row.get("evidence_ids") or [],
            }
        )
    cluster_rows: list[dict[str, Any]] = []
    for identity_sha, members in sorted(exact.items()):
        identity = _method_identity(members[0].get("raw_payload") or {})
        method_id = stable_id("TM", DOCUMENT_ID, identity_sha)
        cluster = {
            "cluster_id": stable_id("MCL", DOCUMENT_ID, identity_sha),
            "canonical_test_method_id": method_id,
            "identity": identity,
            "identity_sha256": identity_sha,
            "candidate_ids": sorted(str(row["candidate_id"]) for row in members),
            "evidence_ids": sorted(
                {
                    str(evidence_id)
                    for member in members
                    for evidence_id in member.get("evidence_ids") or []
                }
            ),
            "status": "deterministic_exact_method_identity",
            "dry_wet_identity_fields_included": True,
        }
        cluster_rows.append(cluster)
        canonical_methods[method_id] = cluster
        for member in members:
            candidate_to_method[str(member["candidate_id"])] = method_id
            mappings.append(
                {
                    "candidate_id": member["candidate_id"],
                    "status": "deterministic_exact_method_identity",
                    "stage3a_status": member["validation_status"],
                    "canonical_test_method_id": method_id,
                    "cluster_id": cluster["cluster_id"],
                    "identity": identity,
                    "identity_sha256": identity_sha,
                    "evidence_ids": member.get("evidence_ids") or [],
                }
            )
    mappings.sort(key=lambda row: str(row["candidate_id"]))
    if len(mappings) != 100:
        raise Stage3BPlanningError("method preparse did not cover 100 candidates")
    return mappings, cluster_rows, candidate_to_method, canonical_methods


def _measurement_precheck(
    *,
    candidates: list[dict[str, Any]],
    candidate_to_sample: dict[str, str],
    candidate_to_method: dict[str, str],
) -> list[dict[str, Any]]:
    by_id = {str(row["candidate_id"]): row for row in candidates}
    sample_code_to_candidates: dict[str, set[str]] = defaultdict(set)
    local_sample_refs: dict[tuple[str, str], set[str]] = defaultdict(set)
    local_method_refs: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in candidates:
        raw = row.get("raw_payload") or {}
        batch_id = str(row.get("extraction_batch_id") or "")
        candidate_id = str(row["candidate_id"])
        if row["candidate_type"] == "sample_mention":
            code = normalize_sample_code(str(raw.get("sample_code_raw") or ""))
            local_ref = normalize_sample_code(str(raw.get("local_ref") or ""))
            if code:
                sample_code_to_candidates[code].add(candidate_id)
            if batch_id and local_ref:
                local_sample_refs[(batch_id, local_ref)].add(candidate_id)
        elif row["candidate_type"] == "test_method":
            local_ref = normalize_sample_code(str(raw.get("local_ref") or ""))
            if batch_id and local_ref:
                local_method_refs[(batch_id, local_ref)].add(candidate_id)

    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        if candidate["candidate_type"] != "measurement":
            continue
        deps = [str(value) for value in candidate.get("depends_on_candidate_ids") or []]
        raw = candidate.get("raw_payload") or {}
        batch_id = str(candidate.get("extraction_batch_id") or "")
        sample_ref = normalize_sample_code(str(raw.get("local_sample_ref") or ""))
        method_ref = normalize_sample_code(str(raw.get("local_test_method_ref") or ""))
        sample_candidate_ids = {
            dep for dep in deps if by_id.get(dep, {}).get("candidate_type") == "sample_mention"
        }
        method_candidate_ids = {
            dep for dep in deps if by_id.get(dep, {}).get("candidate_type") == "test_method"
        }
        if sample_ref:
            sample_candidate_ids.update(sample_code_to_candidates.get(sample_ref, set()))
            sample_candidate_ids.update(
                local_sample_refs.get((batch_id, sample_ref), set())
            )
        if batch_id and method_ref:
            method_candidate_ids.update(
                local_method_refs.get((batch_id, method_ref), set())
            )
        sample_ids = sorted(
            {
                candidate_to_sample[dep]
                for dep in sample_candidate_ids
                if dep in candidate_to_sample
            }
        )
        method_ids = sorted(
            {
                candidate_to_method[dep]
                for dep in method_candidate_ids
                if dep in candidate_to_method
            }
        )
        appearance = (
            candidate.get("extraction_batch_id") == "BATCH-REPAIR-8AAD-APPEARANCE"
            or candidate.get("unmapped_concept") == "appearance"
        )
        linked_statuses = {
            str(by_id[dep]["validation_status"])
            for dep in sample_candidate_ids | method_candidate_ids
            if dep in by_id
        }
        base_issue_codes = {
            str(value) for value in candidate.get("issue_codes") or []
        }
        if candidate["validation_status"] == "dropped":
            disposition = "excluded_stage3a_dropped"
            provider_required = False
        elif appearance:
            disposition = "quarantine_appearance_no_promotion"
            provider_required = False
        elif (
            candidate["validation_status"] == "validated"
            and len(sample_ids) == 1
            and len(method_ids) == 1
        ):
            disposition = "formal_link_ready"
            provider_required = False
        elif len(sample_ids) == 1 and len(method_ids) == 1:
            disposition = "quarantine_preserved_with_deterministic_links"
            provider_required = False
        elif (
            len(sample_candidate_ids) == 1
            and len(method_candidate_ids) == 1
            and "dropped" not in linked_statuses
        ):
            disposition = "awaiting_related_identity_pack"
            provider_required = False
        elif (
            "dependency_sample_dropped" in base_issue_codes
            or "dependency_method_dropped" in base_issue_codes
            or "dropped" in linked_statuses
        ):
            disposition = "quarantine_dependency_dropped"
            provider_required = False
        else:
            disposition = "provider_linkage_required"
            provider_required = True
        rows.append(
            {
                "candidate_id": candidate["candidate_id"],
                "stage3a_status": candidate["validation_status"],
                "disposition": disposition,
                "provider_required": provider_required,
                "canonical_sample_ids": sample_ids,
                "canonical_test_method_ids": method_ids,
                "sample_candidate_ids": sorted(sample_candidate_ids),
                "test_method_candidate_ids": sorted(method_candidate_ids),
                "dependency_candidate_ids": deps,
                "dependency_candidate_types": {
                    dep: by_id.get(dep, {}).get("candidate_type") for dep in deps
                },
                "local_sample_ref": raw.get("local_sample_ref"),
                "local_test_method_ref": raw.get("local_test_method_ref"),
                "context_pack_id": candidate["context_pack_id"],
                "table_id": candidate.get("table_id"),
                "evidence_ids": candidate.get("evidence_ids") or [],
                "formal_contract_valid": (
                    disposition == "formal_link_ready" and bool(candidate.get("evidence_ids"))
                ),
            }
        )
    rows.sort(key=lambda row: str(row["candidate_id"]))
    if len(rows) != 279:
        raise Stage3BPlanningError("measurement precheck did not cover 279 candidates")
    return rows


def _procedure_precheck(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for candidate in candidates:
        if candidate["candidate_type"] != "procedure_step":
            continue
        provider_required = candidate["validation_status"] in {"validated", "unmapped"}
        rows.append(
            {
                "candidate_id": candidate["candidate_id"],
                "stage3a_status": candidate["validation_status"],
                "disposition": (
                    "provider_series_sample_linkage_required"
                    if provider_required
                    else "excluded_stage3a_dropped"
                ),
                "provider_required": provider_required,
                "context_pack_id": candidate["context_pack_id"],
                "evidence_ids": candidate.get("evidence_ids") or [],
            }
        )
    rows.sort(key=lambda row: str(row["candidate_id"]))
    return rows


def _deterministic_series(
    canonical_samples: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in canonical_samples.values():
        code = str(sample["normalized_sample_code"])
        if code.startswith("ewpu-") and code[5:].isdigit():
            by_family["ewpu"].append(sample)
        elif code.startswith("cwpu-") and code[5:].isdigit():
            by_family["cwpu"].append(sample)
    rows = []
    for family, samples in sorted(by_family.items()):
        rows.append(
            {
                "series_id": stable_id("SER", DOCUMENT_ID, family),
                "name": f"{family.upper()} numbered series",
                "normalized_family": family,
                "canonical_sample_ids": sorted(str(row["canonical_sample_id"]) for row in samples),
                "source_candidate_ids": sorted(
                    {str(candidate_id) for row in samples for candidate_id in row["candidate_ids"]}
                ),
                "evidence_ids": sorted(
                    {str(evidence_id) for row in samples for evidence_id in row["evidence_ids"]}
                ),
                "rule": "explicit_numeric_sample_code_family_v1",
                "status": "deterministic",
            }
        )
    return rows


def _candidate_projection(candidate: dict[str, Any]) -> dict[str, Any]:
    raw = candidate.get("raw_payload") or {}
    keys_by_type = {
        "sample_mention": (
            "local_ref",
            "sample_code_raw",
            "sample_name_raw",
            "sample_role",
            "creation_basis",
            "source_quote",
            "reason",
        ),
        "test_method": _METHOD_IDENTITY_FIELDS,
        "measurement": (
            "local_ref",
            "local_sample_ref",
            "local_test_method_ref",
            "property_name_raw",
            "canonical_property_code",
            "unmapped_concept",
            "raw_value",
            "raw_unit",
            "table_id",
        ),
        "procedure_step": (
            "local_ref",
            "action_raw",
            "operation",
            "materials",
            "temperature",
            "duration",
        ),
    }
    return {
        "candidate_id": candidate["candidate_id"],
        "candidate_type": candidate["candidate_type"],
        "validation_status": candidate["validation_status"],
        "context_pack_id": candidate["context_pack_id"],
        "supporting_context_pack_ids": candidate.get("supporting_context_pack_ids") or [],
        "evidence_ids": candidate.get("evidence_ids") or [],
        "depends_on_candidate_ids": candidate.get("depends_on_candidate_ids") or [],
        "table_id": candidate.get("table_id"),
        "cell_evidence_ids": candidate.get("cell_evidence_ids") or [],
        "raw": {
            key: raw.get(key) for key in keys_by_type.get(str(candidate["candidate_type"]), ())
        },
    }


def _evidence_index(
    *,
    artifacts: dict[str, Any],
    document_id: str,
) -> dict[str, dict[str, Any]]:
    ctx = _build_validation_context(document_id, artifacts)
    locators: dict[str, dict[str, Any]] = {}
    for chunk in artifacts["chunks"]:
        for span in chunk.get("source_spans") or []:
            locators[str(span["evidence_id"])] = {
                "locator_type": "text_span",
                **span,
            }
        for cell in chunk.get("table_cells") or []:
            locators[str(cell["evidence_id"])] = cell.get("locator") or {
                "locator_type": "table_cell",
                "source_table_id": cell.get("source_table_id"),
                "source_cell_id": cell.get("source_cell_id"),
                "row_index": cell.get("row_index"),
                "column_index": cell.get("column_index"),
            }
    return {
        evidence_id: {
            "evidence_id": evidence_id,
            "exact_source_quote": evidence.text,
            "canonical_locator": locators.get(evidence_id),
            "context_pack_ids": sorted(evidence.context_pack_ids),
            "table_id": evidence.table_id,
            "is_table_cell": evidence.is_table_cell,
            "is_header": evidence.is_header,
            "row_index": evidence.row_index,
            "column_index": evidence.column_index,
        }
        for evidence_id, evidence in ctx.evidence.items()
    }


def _chunked(values: list[str], size: int = MAX_TARGETS_PER_PACK) -> list[list[str]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def _relation_pack_specs(
    *,
    candidates: list[dict[str, Any]],
    sample_mappings: list[dict[str, Any]],
    method_mappings: list[dict[str, Any]],
    measurement_rows: list[dict[str, Any]],
    procedure_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    by_id = {str(row["candidate_id"]): row for row in candidates}
    # Codeless samples stay local to their context pack.
    codeless: dict[str, list[str]] = defaultdict(list)
    for row in sample_mappings:
        if row["status"] == "provider_relation_required":
            codeless[str(row["context_pack_id"])].append(str(row["candidate_id"]))
    for pack_id, ids in sorted(codeless.items()):
        for index, subset in enumerate(_chunked(sorted(ids), size=3), start=1):
            specs.append(
                {
                    "pack_kind": "sample_identity",
                    "group": f"codeless:{pack_id}:{index}",
                    "target_candidate_ids": subset,
                    "context_pack_ids": [pack_id],
                }
            )
    # Explicit families need semantic role/variant/control decisions.
    sample_groups = {
        "ewpu_family": [
            row["candidate_id"]
            for row in sample_mappings
            if str(row.get("normalized_sample_code") or "").startswith("ewpu")
            and row["status"] == "deterministic_exact_code"
        ],
        "cwpu_family": [
            row["candidate_id"]
            for row in sample_mappings
            if str(row.get("normalized_sample_code") or "").startswith("cwpu")
            and row["status"] == "deterministic_exact_code"
        ],
        "table_516_roles": [
            row["candidate_id"]
            for row in sample_mappings
            if row.get("normalized_sample_code")
            in {"本配方（pvc、pu）", "本配方（pe）", "市售胶黏剂"}
            and row["status"] == "deterministic_exact_code"
        ],
    }
    for group, ids in sorted(sample_groups.items()):
        if ids:
            family_ids = sorted(set(ids))
            for index, subset in enumerate(_chunked(family_ids), start=1):
                specs.append(
                    {
                        "pack_kind": "sample_relation",
                        "group": f"{group}:{index}",
                        "target_candidate_ids": subset,
                        "shared_candidate_ids": family_ids,
                        "context_pack_ids": sorted(
                            {str(by_id[value]["context_pack_id"]) for value in family_ids}
                        ),
                    }
                )
    # Method identities sharing a property family need semantic adjudication.
    method_groups: dict[str, list[str]] = defaultdict(list)
    for row in method_mappings:
        if row["status"] == "excluded_stage3a_status":
            continue
        identity = row["identity"]
        group = str(
            identity.get("canonical_property_code") or identity.get("property_name_raw") or ""
        )
        if group and group != "外观":
            method_groups[group].append(str(row["candidate_id"]))
    for group, ids in sorted(method_groups.items()):
        identity_count = len(
            {
                next(
                    row["identity_sha256"]
                    for row in method_mappings
                    if row["candidate_id"] == candidate_id
                )
                for candidate_id in ids
            }
        )
        if identity_count < 2 and all(
            next(row["status"] for row in method_mappings if row["candidate_id"] == candidate_id)
            == "deterministic_exact_method_identity"
            for candidate_id in ids
        ):
            continue
        for index, subset in enumerate(_chunked(sorted(ids), size=4), start=1):
            specs.append(
                {
                    "pack_kind": "method_identity",
                    "group": f"{group}:{index}",
                    "target_candidate_ids": subset,
                    "context_pack_ids": sorted(
                        {str(by_id[value]["context_pack_id"]) for value in subset}
                    ),
                }
            )
    # Unresolved Measurement linkage remains local by pack/table.
    measurement_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in measurement_rows:
        if row["provider_required"]:
            measurement_groups[
                (
                    str(row["context_pack_id"]),
                    str(row.get("table_id") or "no-table"),
                )
            ].append(str(row["candidate_id"]))
    for (pack_id, table_id), ids in sorted(measurement_groups.items()):
        for index, subset in enumerate(_chunked(sorted(ids), size=8), start=1):
            specs.append(
                {
                    "pack_kind": "measurement_linkage",
                    "group": f"{pack_id}:{table_id}:{index}",
                    "target_candidate_ids": subset,
                    "context_pack_ids": [pack_id],
                    "table_ids": [] if table_id == "no-table" else [table_id],
                }
            )
    # Procedure ownership is local by synthesis/test context pack.
    procedure_groups: dict[str, list[str]] = defaultdict(list)
    for row in procedure_rows:
        if row["provider_required"]:
            procedure_groups[str(row["context_pack_id"])].append(str(row["candidate_id"]))
    for pack_id, ids in sorted(procedure_groups.items()):
        for index, subset in enumerate(_chunked(sorted(ids), size=8), start=1):
            specs.append(
                {
                    "pack_kind": "procedure_linkage",
                    "group": f"{pack_id}:{index}",
                    "target_candidate_ids": subset,
                    "context_pack_ids": [pack_id],
                }
            )
    return specs


def _build_pack_payload(
    *,
    spec: dict[str, Any],
    candidates: list[dict[str, Any]],
    evidence_index: dict[str, dict[str, Any]],
    candidate_to_sample: dict[str, str],
    candidate_to_method: dict[str, str],
) -> dict[str, Any]:
    by_id = {str(row["candidate_id"]): row for row in candidates}
    target_ids = list(spec["target_candidate_ids"])
    context_ids = set(spec.get("context_pack_ids") or [])
    related_ids = set(target_ids)
    related_ids.update(str(value) for value in spec.get("shared_candidate_ids") or [])
    target_local_sample_refs = {
        normalize_sample_code(
            str((by_id[target_id].get("raw_payload") or {}).get("local_sample_ref") or "")
        )
        for target_id in target_ids
        if (by_id[target_id].get("raw_payload") or {}).get("local_sample_ref")
    }
    target_local_method_refs = {
        normalize_sample_code(
            str((by_id[target_id].get("raw_payload") or {}).get("local_test_method_ref") or "")
        )
        for target_id in target_ids
        if (by_id[target_id].get("raw_payload") or {}).get("local_test_method_ref")
    }
    for target_id in target_ids:
        related_ids.update(
            str(value) for value in by_id[target_id].get("depends_on_candidate_ids") or []
        )
    for candidate in candidates:
        raw = candidate.get("raw_payload") or {}
        sample_identity_neighbor = (
            spec["pack_kind"] == "sample_identity"
            and candidate["candidate_type"] == "sample_mention"
            and bool(str(raw.get("sample_code_raw") or "").strip())
        )
        measurement_neighbor = (
            spec["pack_kind"] == "measurement_linkage"
            and candidate["candidate_type"] in {"sample_mention", "test_method"}
            and normalize_sample_code(str(raw.get("local_ref") or ""))
            in (
                target_local_sample_refs
                if candidate["candidate_type"] == "sample_mention"
                else target_local_method_refs
            )
        )
        procedure_neighbor = (
            spec["pack_kind"] == "procedure_linkage"
            and candidate["candidate_type"] == "sample_mention"
        )
        if (
            candidate["validation_status"] != "dropped"
            and candidate["context_pack_id"] in context_ids
            and (sample_identity_neighbor or measurement_neighbor or procedure_neighbor)
        ):
            related_ids.add(str(candidate["candidate_id"]))
    candidate_rows = [
        _candidate_projection(by_id[candidate_id])
        for candidate_id in sorted(related_ids)
        if candidate_id in by_id
    ]
    evidence_ids = sorted(
        {str(evidence_id) for row in candidate_rows for evidence_id in row["evidence_ids"]}
    )
    pack_seed = {
        "kind": spec["pack_kind"],
        "group": spec["group"],
        "targets": target_ids,
        "contexts": sorted(context_ids),
    }
    pack_id = stable_id("RPACK", DOCUMENT_ID, _canonical_json_hash(pack_seed))
    evidence_rows = [
        evidence_index[evidence_id] for evidence_id in evidence_ids if evidence_id in evidence_index
    ]
    canonical_evidence: dict[str, dict[str, Any]] = {}
    aliases: dict[str, list[str]] = defaultdict(list)
    for evidence in evidence_rows:
        locator = dict(evidence.get("canonical_locator") or {})
        locator.pop("evidence_id", None)
        equivalence_key = _canonical_json_hash(
            {
                "quote": evidence["exact_source_quote"],
                "locator": locator,
                "table_id": evidence.get("table_id"),
                "row_index": evidence.get("row_index"),
                "column_index": evidence.get("column_index"),
            }
        )
        existing = canonical_evidence.get(equivalence_key)
        if existing is None:
            canonical_evidence[equivalence_key] = {
                **evidence,
                "canonical_evidence_id": evidence["evidence_id"],
                "alias_evidence_ids": [],
            }
        else:
            canonical_id = str(existing["canonical_evidence_id"])
            aliases[canonical_id].append(str(evidence["evidence_id"]))
    for evidence in canonical_evidence.values():
        evidence["alias_evidence_ids"] = sorted(
            aliases.get(str(evidence["canonical_evidence_id"]), [])
        )
    return {
        "document_id": DOCUMENT_ID,
        "pack_id": pack_id,
        "pack_kind": spec["pack_kind"],
        "group": spec["group"],
        "target_candidate_ids": target_ids,
        "candidate_ids": sorted(related_ids),
        "context_pack_ids": sorted(context_ids),
        "table_ids": sorted(spec.get("table_ids") or []),
        "allowed_evidence_ids": evidence_ids,
        "allowed_canonical_sample_ids": sorted(
            {
                candidate_to_sample[candidate_id]
                for candidate_id in related_ids
                if candidate_id in candidate_to_sample
            }
        ),
        "allowed_canonical_test_method_ids": sorted(
            {
                candidate_to_method[candidate_id]
                for candidate_id in related_ids
                if candidate_id in candidate_to_method
            }
        ),
        "candidates": candidate_rows,
        "evidence": sorted(
            canonical_evidence.values(),
            key=lambda row: str(row["canonical_evidence_id"]),
        ),
        "evidence_alias_count": sum(
            len(row["alias_evidence_ids"]) for row in canonical_evidence.values()
        ),
        "allowed_decisions": [
            "same_sample",
            "alias_of",
            "variant_of",
            "control_for",
            "member_of_series",
            "supports_existing_method",
            "distinct_sample",
            "unresolved",
        ],
        "constraints": {
            "outside_evidence_forbidden": True,
            "new_values_forbidden": True,
            "source_quote_mutation_forbidden": True,
            "python_revalidation_required": True,
            "same_quote_different_locator_not_identity": True,
            "appearance_promotion_forbidden": True,
        },
    }


def _request_contract(
    *,
    settings: Settings,
    revision_dir: Path,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if len(payload["target_candidate_ids"]) > MAX_TARGETS_PER_PACK:
        raise Stage3BPlanningError("relation pack exceeds response target capacity")
    routed = _execution_settings(settings, revision_dir)
    executor = create_routed_executor(routed, provider=_NoCallProvider())
    task_type = (
        TaskType.LITERATURE_SAMPLE_RELATION_RESOLUTION
        if payload["pack_kind"] in {"sample_identity", "sample_relation"}
        else TaskType.LITERATURE_METHOD_MEASUREMENT_LINKAGE
    )
    context = TaskContext(
        task_type=task_type,
        complexity=TaskComplexity.COMPLEX,
        document_id=DOCUMENT_ID,
        input_token_estimate=1,
        has_cross_page_context=len(payload["context_pack_ids"]) > 1,
        has_cross_table_context=bool(payload["table_ids"]),
        has_multiple_candidate_links=True,
        has_ambiguous_fields=True,
        risk_level=RiskLevel.MEDIUM,
        human_review_required=True,
        metadata={
            "explicit_thinking_mode": "disabled",
            "stage3b_relation_pack": True,
            "strict_no_recovery": True,
        },
    )
    decision = executor.router.route(context)
    if decision.model_tier.value != "pro":
        raise Stage3BPlanningError("semantic relation pack must route to Pro")
    decision = decision.model_copy(
        update={
            "thinking_mode": ThinkingMode.DISABLED,
            "reasoning_effort": None,
            "max_output_tokens": 8192,
            "max_retries": 0,
            "route_override": True,
            "override_reason": "stage3b_local_relation_pack_compact_json",
        }
    )
    messages = [
        {"role": "system", "content": _prompt(settings)},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
        },
    ]
    request = build_provider_request(
        decision,
        _with_response_schema(messages, RelationPackResponse),
    )
    token_contract = request_token_contract(decision, request)
    cache_key = build_route_cache_key(
        task_type=context.task_type,
        document_id=context.document_id,
        input_content_hash=_messages_hash(messages),
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
        routing_policy_version=decision.routing_policy_version,
        model_name=str(decision.model_name),
        thinking_mode=decision.thinking_mode,
        reasoning_effort=decision.reasoning_effort,
    )
    worst_response = {
        "pack_id": payload["pack_id"],
        "suggestions": [
            {
                "source_candidate_id": candidate_id,
                "target_candidate_id": "CAND-" + ("X" * 48),
                "target_canonical_id": "SMP-" + ("X" * 48),
                "decision": "unresolved",
                "evidence_ids": ["EVD-" + ("X" * 20)] * 24,
                "reason": "X" * 160,
                "confidence": 1.0,
            }
            for candidate_id in payload["target_candidate_ids"]
        ],
    }
    worst_tokens = max(
        1,
        math.ceil(
            len(
                json.dumps(
                    worst_response,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
            / 3
        ),
    )
    contract = {
        **token_contract,
        "pack_id": payload["pack_id"],
        "canonical_request_sha256": _payload_hash(request),
        "cache_key": cache_key,
        "cache_identity_version": CACHE_IDENTITY_VERSION,
        "model_name": decision.model_name,
        "model_tier": decision.model_tier.value,
        "thinking_mode": decision.thinking_mode.value,
        "reasoning_effort": decision.reasoning_effort,
        "max_retries": decision.max_retries,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": hashlib.sha256(_prompt(settings).encode("utf-8")).hexdigest(),
        "schema_version": SCHEMA_VERSION,
        "schema_sha256": _canonical_json_hash(RelationPackResponse.model_json_schema()),
        "routing_policy_version": decision.routing_policy_version,
        "validator_version": VALIDATOR_VERSION,
        "raw_response_capture_policy": RAW_CAPTURE_POLICY,
        "transport_retry_policy": TRANSPORT_RETRY_POLICY,
        "note_overflow_policy": NOTE_OVERFLOW_POLICY,
        "required_response_items": len(payload["target_candidate_ids"]),
        "worst_case_json_tokens": worst_tokens,
        "output_feasible": worst_tokens <= MAX_WORST_CASE_OUTPUT_TOKENS,
        "planning_target_overrun_reason": (
            None
            if token_contract["within_planning_target"]
            else "atomic_local_evidence_group_preserved_without_truncation"
        ),
    }
    if not contract["within_effective_limit"] or not contract["output_feasible"]:
        raise Stage3BPlanningError(
            f"{payload['pack_id']}: relation request is not provider feasible "
            f"(input={contract['serialized_request_token_count']}, "
            f"planning_target={contract['planning_target_limit']}, "
            f"effective_limit={contract['effective_input_limit']}, "
            f"worst_output={worst_tokens}, "
            f"targets={len(payload['target_candidate_ids'])})"
        )
    return contract, request


def _stale_lineage(
    *,
    settings: Settings,
    stage3b_root: Path,
) -> dict[str, Any]:
    roots = {
        "stage3b": stage3b_root,
        "stage3c": (
            settings.project_root
            / "data/real_data/literature/07_stage3c/documents/real"
            / DOCUMENT_ID
        ),
        "review": (
            settings.project_root
            / "data/real_data/literature/10_stage4b1/documents/real"
            / DOCUMENT_ID
        ),
    }
    lineage: dict[str, Any] = {}
    review_patterns = (
        "llm_review",
        "llm_provisional",
        "review_workbook",
        "workbook",
    )
    for stage, root in roots.items():
        rows = []
        if root.is_dir():
            for path in sorted(item for item in root.rglob("*") if item.is_file()):
                if "revisions" in path.parts:
                    continue
                if stage == "review" and not any(token in path.name for token in review_patterns):
                    continue
                rows.append(
                    {
                        "path": path.as_posix(),
                        "sha256": _sha256_file(path),
                        "status": "stale_inactive",
                    }
                )
        lineage[stage] = rows
    return {
        "version": "stage3b-stale-lineage-v1",
        "document_id": DOCUMENT_ID,
        "status": "stale_inactive",
        "reason": "dependency_changed_to_current_valid_stage3a_629_candidate_set",
        "artifacts": lineage,
        "old_artifacts_modified": False,
    }


def _build_plan(
    *,
    settings: Settings,
    stage2_dir: Path,
    stage3a_dir: Path,
    stage4_dir: Path,
    revision_dir: Path,
) -> dict[str, bytes]:
    candidates, report, stage3a_hashes = _stage3a_gate(
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
    )
    snapshot_rows = _input_snapshot_rows(
        candidates=candidates,
        stage3a_dir=stage3a_dir,
        stage3a_hashes=stage3a_hashes,
        report=report,
    )
    snapshot_bytes = _canonical_jsonl(snapshot_rows)
    snapshot_sha = hashlib.sha256(snapshot_bytes).hexdigest()
    sample_mappings, sample_clusters, candidate_to_sample, canonical_samples = _sample_preparse(
        candidates
    )
    method_mappings, method_clusters, candidate_to_method, canonical_methods = _method_preparse(
        candidates
    )
    measurement_rows = _measurement_precheck(
        candidates=candidates,
        candidate_to_sample=candidate_to_sample,
        candidate_to_method=candidate_to_method,
    )
    procedure_rows = _procedure_precheck(candidates)
    series_rows = _deterministic_series(canonical_samples)
    evidence_review_rows = _evidence_review_issues()
    artifacts = _load_stage2_artifacts(stage2_dir)
    evidence_index = _evidence_index(
        artifacts=artifacts,
        document_id=DOCUMENT_ID,
    )
    specs = _relation_pack_specs(
        candidates=candidates,
        sample_mappings=sample_mappings,
        method_mappings=method_mappings,
        measurement_rows=measurement_rows,
        procedure_rows=procedure_rows,
    )
    packs = [
        _build_pack_payload(
            spec=spec,
            candidates=candidates,
            evidence_index=evidence_index,
            candidate_to_sample=candidate_to_sample,
            candidate_to_method=candidate_to_method,
        )
        for spec in specs
    ]
    if len({row["pack_id"] for row in packs}) != len(packs):
        raise Stage3BPlanningError("relation pack ID collision")
    contracts = []
    request_hashes = []
    for pack in packs:
        contract, request = _request_contract(
            settings=settings,
            revision_dir=revision_dir,
            payload=pack,
        )
        contracts.append(contract)
        request_hashes.append(_payload_hash(request))
    serialized_input = sum(int(row["serialized_request_token_count"]) for row in contracts)
    worst_output = sum(int(row["worst_case_json_tokens"]) for row in contracts)
    highest_inputs = sorted(
        (int(row["serialized_request_token_count"]) for row in contracts),
        reverse=True,
    )[:TRANSPORT_RETRY_RESERVE]
    highest_outputs = sorted(
        (int(row["worst_case_json_tokens"]) for row in contracts),
        reverse=True,
    )[:TRANSPORT_RETRY_RESERVE]
    planned_input = math.ceil(serialized_input * INPUT_BILLING_FACTOR)
    retry_input = math.ceil(sum(highest_inputs) * INPUT_BILLING_FACTOR)
    planned_output = math.ceil(worst_output * OUTPUT_BILLING_FACTOR)
    retry_output = math.ceil(sum(highest_outputs) * OUTPUT_BILLING_FACTOR)
    budget = {
        "baseline": BASELINE_LEDGER,
        "provider_relation_packs": len(packs),
        "transport_retry_reserve_attempts": TRANSPORT_RETRY_RESERVE,
        "max_additional_calls": len(packs) + TRANSPORT_RETRY_RESERVE,
        "serialized_input_tokens": serialized_input,
        "planned_billed_input_1_35x": planned_input,
        "transport_retry_input_reserve_1_35x": retry_input,
        "worst_case_json_output_tokens": worst_output,
        "planned_output_1_50x": planned_output,
        "transport_retry_output_reserve_1_50x": retry_output,
        "recommended_cumulative_hard_limits": {
            "provider_calls": (
                BASELINE_LEDGER["provider_calls"] + len(packs) + TRANSPORT_RETRY_RESERVE
            ),
            "input_tokens": (BASELINE_LEDGER["input_tokens"] + planned_input + retry_input),
            "output_tokens": (BASELINE_LEDGER["output_tokens"] + planned_output + retry_output),
        },
        "provider_calls_authorized_now": 0,
    }
    lineage = _stale_lineage(
        settings=settings,
        stage3b_root=revision_dir.parent.parent,
    )
    manifest = {
        "version": "stage3b-input-snapshot-manifest-v1",
        "document_id": DOCUMENT_ID,
        "status": "frozen",
        "snapshot_sha256": snapshot_sha,
        "stage3a_artifact_status": "valid",
        "stage3a_hashes": stage3a_hashes,
        "schema_version": report["schema_version"],
        "field_dictionary_version": report["field_dictionary_version"],
        "locator_version": report["locator_version"],
        "artifact_version": report["artifact_version"],
        "candidate_count": 629,
        "stage3a_only_resume_new_calls": 0,
        "formal_measurement_orphan_count": 0,
        "evidence_level_unresolved_count": 1,
        "appearance_quarantine_count": 3,
    }
    proposal = {
        "version": "stage3b-zero-call-proposal-v1",
        "plan_version": PLAN_VERSION,
        "document_id": DOCUMENT_ID,
        "status": "awaiting_provider_budget_approval",
        "active_revision": REVISION_NAME,
        "supersedes_planning_revision": "stage3b-plan-r3",
        "stage3a_snapshot_sha256": snapshot_sha,
        "stage3a_dependency_hash": _canonical_json_hash(stage3a_hashes),
        "stage3a_hashes": stage3a_hashes,
        "old_downstream_status": "stale_inactive",
        "old_downstream_reuse_allowed": False,
        "deterministic": {
            "sample_candidate_count": len(sample_mappings),
            "sample_exact_cluster_count": len(sample_clusters),
            "sample_exact_candidate_mappings": sum(
                row["status"] == "deterministic_exact_code" for row in sample_mappings
            ),
            "sample_provider_required": sum(
                row["status"] == "provider_relation_required" for row in sample_mappings
            ),
            "sample_excluded": sum(
                row["status"] == "excluded_stage3a_status" for row in sample_mappings
            ),
            "canonical_test_method_count": len(method_clusters),
            "method_exact_candidate_mappings": len(candidate_to_method),
            "method_provider_required": sum(
                row["status"] == "provider_relation_required" for row in method_mappings
            ),
            "method_appearance_quarantine": sum(
                row["status"] == "quarantine_appearance_no_promotion" for row in method_mappings
            ),
            "deterministic_series_count": len(series_rows),
            "measurement_formal_link_ready": sum(
                row["disposition"] == "formal_link_ready" for row in measurement_rows
            ),
            "measurement_provider_required": sum(
                row["provider_required"] for row in measurement_rows
            ),
            "measurement_quarantine_preserved": sum(
                row["disposition"].startswith("quarantine") for row in measurement_rows
            ),
            "procedure_provider_required": sum(row["provider_required"] for row in procedure_rows),
            "same_id_different_payload": 0,
        },
        "relation_pack_count": len(packs),
        "relation_pack_kind_counts": dict(
            sorted(Counter(str(row["pack_kind"]) for row in packs).items())
        ),
        "route_distribution": {
            "pro_disabled": len(packs),
            "pro_medium": 0,
            "pro_high": 0,
            "flash_disabled": 0,
        },
        "relation_pack_ids": [row["pack_id"] for row in packs],
        "request_contracts": contracts,
        "canonical_request_set_sha256": _canonical_json_hash(request_hashes),
        "budget": budget,
        "policies": {
            "raw_response_capture": RAW_CAPTURE_POLICY,
            "transport_retry": TRANSPORT_RETRY_POLICY,
            "note_overflow": NOTE_OVERFLOW_POLICY,
            "provider_calls_authorized_now": 0,
        },
        "stage_boundaries": {
            "unit_normalization": False,
            "derived_features": False,
            "field_dictionary_mutation": False,
            "human_accept": False,
            "stage3c_started": False,
            "review_started": False,
            "workbook_started": False,
        },
    }
    payloads: dict[str, bytes] = {
        "stage3b_input_snapshot.jsonl": snapshot_bytes,
        "stage3b_input_snapshot_manifest.json": _canonical_bytes(manifest),
        "stage3b_sample_candidate_preparse.jsonl": _canonical_jsonl(sample_mappings),
        "stage3b_deterministic_sample_clusters.jsonl": _canonical_jsonl(sample_clusters),
        "stage3b_method_candidate_preparse.jsonl": _canonical_jsonl(method_mappings),
        "stage3b_deterministic_method_clusters.jsonl": _canonical_jsonl(method_clusters),
        "stage3b_deterministic_series.jsonl": _canonical_jsonl(series_rows),
        "stage3b_measurement_linkage_precheck.jsonl": _canonical_jsonl(measurement_rows),
        "stage3b_procedure_linkage_precheck.jsonl": _canonical_jsonl(procedure_rows),
        "stage3b_evidence_review_issues.jsonl": _canonical_jsonl(evidence_review_rows),
        "stage3b_relation_packs.jsonl": _canonical_jsonl(packs),
        "stage3b_stale_lineage.json": _canonical_bytes(lineage),
        "stage3b_zero_call_proposal.json": _canonical_bytes(proposal),
        "stage3b_budget_proposal.json": _canonical_bytes(budget),
    }
    return payloads


def plan_stage3b(
    *,
    settings: Settings,
    document_id: str,
) -> dict[str, Any]:
    if document_id != DOCUMENT_ID:
        raise Stage3BPlanningError("Stage 3B plan is document-specific")
    stage2_dir = settings.literature_v2_stage2_root / "real" / document_id
    stage3a_dir = settings.literature_v2_stage3a_root / "real" / document_id
    stage4_dir = (
        settings.project_root / "data/real_data/literature/10_stage4b1/documents/real" / document_id
    )
    stage3b_root = settings.literature_v2_stage3b_root / "real" / document_id
    revision_dir = stage3b_root / "revisions" / REVISION_NAME
    if (stage3a_dir / "run.lock").exists() or (stage3b_root / "run.lock").exists():
        raise Stage3BPlanningError("active document run.lock exists")
    protected = {
        key: _sha256_file(stage3a_dir / filename) for key, filename in STAGE3A_FILENAMES.items()
    }
    ledger_before = _sha256_file(stage4_dir / "billable_budget_ledger.json")
    routing_path = stage3a_dir.parent / "routing_usage.csv"
    routing_before = _sha256_file(routing_path)
    runs = [
        _build_plan(
            settings=settings,
            stage2_dir=stage2_dir,
            stage3a_dir=stage3a_dir,
            stage4_dir=stage4_dir,
            revision_dir=revision_dir,
        )
        for _ in range(3)
    ]
    run_hashes = [
        {name: hashlib.sha256(data).hexdigest() for name, data in run.items()} for run in runs
    ]
    if not (run_hashes[0] == run_hashes[1] == run_hashes[2]):
        raise Stage3BPlanningError("three zero-call replans are not stable")
    with RunLock(revision_dir / "run.lock", "stage3b-zero-call-planning"):
        for name, data in runs[0].items():
            _write_once(revision_dir / name, data)
    protected_after = {
        key: _sha256_file(stage3a_dir / filename) for key, filename in STAGE3A_FILENAMES.items()
    }
    if (
        protected_after != protected
        or _sha256_file(stage4_dir / "billable_budget_ledger.json") != ledger_before
        or _sha256_file(routing_path) != routing_before
        or _ledger_usage(stage4_dir / "billable_budget_ledger.json") != BASELINE_LEDGER
    ):
        raise Stage3BPlanningError("zero-call planning mutated protected state")
    proof = {
        "version": "stage3b-zero-call-stability-proof-v1",
        "document_id": DOCUMENT_ID,
        "runs": [
            {
                "run": index,
                "artifact_hashes": run_hashes[index - 1],
                "provider_calls": 0,
            }
            for index in range(1, 4)
        ],
        "snapshot_sha256_equal": len({row["stage3b_input_snapshot.jsonl"] for row in run_hashes})
        == 1,
        "proposal_sha256_equal": len({row["stage3b_zero_call_proposal.json"] for row in run_hashes})
        == 1,
        "relation_pack_sha256_equal": len(
            {row["stage3b_relation_packs.jsonl"] for row in run_hashes}
        )
        == 1,
        "stage3a_hashes_unchanged": protected_after == protected,
        "ledger_sha256_unchanged": True,
        "routing_log_sha256_unchanged": True,
        "provider_calls": 0,
    }
    proof_path = revision_dir / "stage3b_stability_proof.json"
    _write_once(proof_path, _canonical_bytes(proof))
    proposal_path = revision_dir / "stage3b_zero_call_proposal.json"
    proposal = _read_json(proposal_path)
    return {
        "status": "planned",
        "document_id": DOCUMENT_ID,
        "revision_dir": revision_dir.as_posix(),
        "snapshot_sha256": run_hashes[0]["stage3b_input_snapshot.jsonl"],
        "proposal_sha256": _sha256_file(proposal_path),
        "relation_packs_sha256": run_hashes[0]["stage3b_relation_packs.jsonl"],
        "stability_proof_sha256": _sha256_file(proof_path),
        "provider_calls": 0,
        "deterministic": proposal["deterministic"],
        "relation_pack_count": proposal["relation_pack_count"],
        "relation_pack_kind_counts": proposal["relation_pack_kind_counts"],
        "route_distribution": proposal["route_distribution"],
        "budget": proposal["budget"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id", required=True)
    args = parser.parse_args()
    try:
        result = plan_stage3b(
            settings=Settings(),
            document_id=args.document_id,
        )
    except Stage3BPlanningError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
