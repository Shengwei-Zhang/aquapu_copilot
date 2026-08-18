"""Zero-provider Stage 3B planning for PAT-666252D84970.

This module is a document-bound planning adapter over the existing Stage 3B
relation-pack, routing, cache identity, evidence projection, and token
feasibility contracts.  It never initializes a real provider.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal, cast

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
from backend.services.literature.parsers.base import sha256_file
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set
from backend.services.literature.stage3a_completeness_v3_execution import (
    _NoCallProvider,
)
from backend.services.literature.stage3a_execution_r1_runner import (
    _execution_settings,
)
from backend.services.literature.stage3a_pipeline import (
    _load_stage2_artifacts,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3b_validation import stable_id
from backend.services.literature.stage3b_zero_call_planner import (
    RelationPackResponse,
    _candidate_projection,
    _evidence_index,
)

DOCUMENT_ID = "PAT-666252D84970"
SOURCE_SHA256 = "666252d849709c5f8c05f6b28c6aa8bec63774354b9fb5930493b0f6c5dd9cd9"
ACTIVE_STAGE3A_REVISION = "patent-stage3a-recovery-execution-r1"
REVISION_NAME = "patent-stage3b-zero-call-plan-r3"
PLAN_VERSION = "patent-stage3b-zero-call-planning-v1"
PROMPT_VERSION = "patent-stage3b-relation-pack-v1"
SCHEMA_VERSION = "literature-stage3b-relation-pack-v1"
VALIDATOR_VERSION = "patent-stage3b-relation-pack-validator-v1"
CACHE_IDENTITY_VERSION = "routed-executor-cache-key-v1"
RAW_CAPTURE_POLICY = "provider-raw-response-capture-v1"
TRANSPORT_RETRY_POLICY = "transport-retry-policy-v2"
NOTE_OVERFLOW_POLICY = "nonsemantic-note-overflow-policy-v1"
MAX_TARGETS = 8
MAX_SERIALIZED_INPUT = 45_000
MAX_WORST_OUTPUT = 6_000
INPUT_FACTOR = 1.35
OUTPUT_FACTOR = 1.50
TRANSPORT_RESERVE = 3
BASELINE_LEDGER = {
    "provider_calls": 42,
    "input_tokens": 337_910,
    "output_tokens": 231_256,
    "cache_hits": 15,
}
EXPECTED_TYPE_COUNTS = {
    "formulation_fact": 40,
    "measurement": 70,
    "procedure_step": 88,
    "sample_mention": 31,
    "test_method": 12,
}
EXPECTED_STATUS_COUNTS = {
    "validated": 67,
    "quarantined": 62,
    "dropped": 71,
    "unmapped": 27,
    "duplicate": 14,
}
STAGE3A_FILES = {
    "candidate": "extraction_candidates.jsonl",
    "coverage": "extraction_coverage.json",
    "report": "stage3a_report.json",
    "checkpoint": "stage3a_checkpoint.json",
    "evidence_disposition": "patent_stage3a_evidence_dispositions.jsonl",
}
METHOD_IDENTITY_FIELDS = (
    "canonical_property_code",
    "property_name_raw",
    "conditioning_state",
    "conditioning_medium",
    "conditioning_duration",
    "substrate_pair",
    "test_rate",
    "peel_angle",
    "test_temperature",
    "standard",
    "instrument",
    "value_basis",
)

RelationKind = Literal[
    "sample_identity",
    "sample_role_family",
    "formulation_assignment",
    "procedure_assignment",
    "test_method_identity",
    "measurement_linkage",
]


class PatentStage3BPlanningError(RuntimeError):
    """A frozen Stage 3B planning gate failed closed."""


def _canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _canonical_jsonl(rows: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _write_once(path: Path, data: bytes) -> None:
    if path.is_file():
        if path.read_bytes() != data:
            raise PatentStage3BPlanningError(f"write-once artifact changed: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _paths(settings: Settings) -> dict[str, Path]:
    stage3a_root = settings.literature_v2_stage3a_root / "real" / DOCUMENT_ID
    stage3b_root = settings.literature_v2_stage3b_root / "real" / DOCUMENT_ID
    return {
        "source": (settings.literature_v2_corpus_root / "patents/CN202511999070_FullTextImage.pdf"),
        "stage2": settings.literature_v2_stage2_root / "real" / DOCUMENT_ID,
        "stage3a_root": stage3a_root,
        "stage3a": stage3a_root / "revisions" / ACTIVE_STAGE3A_REVISION,
        "stage3b_root": stage3b_root,
        "revision": stage3b_root / "revisions" / REVISION_NAME,
        "ledger": (
            settings.literature_v2_corpus_root
            / "10_stage4b1/documents/real"
            / DOCUMENT_ID
            / "billable_budget_ledger.json"
        ),
        "routing": stage3a_root.parent / "routing_usage.csv",
    }


def _ledger(path: Path) -> dict[str, int]:
    payload = _read_json(path)
    return {
        key: int(payload.get(key) or 0)
        for key in ("provider_calls", "input_tokens", "output_tokens", "cache_hits")
    }


def _method_identity(candidate: dict[str, Any]) -> dict[str, Any]:
    raw = candidate.get("raw_payload") or {}
    identity: dict[str, Any] = {}
    for field in METHOD_IDENTITY_FIELDS:
        value = raw.get(field)
        if isinstance(value, str):
            value = " ".join(value.strip().casefold().split())
        elif isinstance(value, list):
            value = sorted(" ".join(str(item).strip().casefold().split()) for item in value)
        identity[field] = value
    return identity


def _example_scope(candidate: dict[str, Any]) -> str | None:
    raw = candidate.get("raw_payload") or {}
    values = (
        str(raw.get("sample_code_raw") or ""),
        str(raw.get("local_ref") or ""),
        str(raw.get("local_sample_ref") or ""),
    )
    for value in values:
        compact = value.strip().casefold().replace(" ", "")
        match = re.search(r"(?:实施例|example[_-]?|ex)(\d+)", compact)
        if match:
            return f"实施例{int(match.group(1))}"
        match = re.search(r"(?:对比例|comparative[_-]?|comp)(\d+)", compact)
        if match:
            return f"对比例{int(match.group(1))}"
    return None


def _sample_role_key(candidate: dict[str, Any]) -> str:
    raw = candidate.get("raw_payload") or {}
    local_ref = str(raw.get("local_ref") or "").strip().casefold()
    code = str(raw.get("sample_code_raw") or "").strip().casefold()
    if "adhesive" in local_ref or "胶黏剂" in code:
        return "final_adhesive"
    scoped = re.sub(
        r"^(?:ex|example|comp|comparative)[_-]?\d+[_-]?",
        "",
        local_ref,
    )
    return scoped or code or local_ref


def _context_policy(
    candidate: dict[str, Any],
    packs: dict[str, dict[str, Any]],
) -> str:
    pack = packs.get(str(candidate.get("context_pack_id"))) or {}
    categories = set(pack.get("categories") or [])
    scope = str(pack.get("context_scope") or "")
    if "claims_only" in categories:
        return "excluded_claim"
    if scope == "secondary":
        return "excluded_secondary"
    if "discussion_only" in categories and not categories.intersection(
        {"measurement", "test_method", "sample_definition"}
    ):
        return "context_only"
    return "executed_or_mixed_primary"


def candidate_disposition(
    candidate: dict[str, Any],
    *,
    packs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    status = str(candidate["validation_status"])
    source_policy = _context_policy(candidate, packs)
    raw = candidate.get("raw_payload") or {}
    if status == "dropped":
        disposition = "excluded_dropped"
        eligible = False
    elif status == "duplicate":
        disposition = "canonical_alias_only"
        eligible = False
    elif source_policy in {"excluded_claim", "excluded_secondary", "context_only"}:
        disposition = source_policy
        eligible = False
    elif candidate["candidate_type"] == "measurement" and (
        raw.get("raw_value") in {None, ""} and raw.get("missing_reason") == "not_reported"
    ):
        disposition = "unresolved_table_cell"
        eligible = False
    elif status == "unmapped":
        disposition = "unresolved_unmapped"
        eligible = False
    elif status == "quarantined":
        disposition = "dependency_resolution_required"
        eligible = False
    else:
        disposition = "eligible_relation_resolution"
        eligible = True
    return {
        "candidate_id": candidate["candidate_id"],
        "candidate_type": candidate["candidate_type"],
        "stage3a_validation_status": status,
        "source_policy": source_policy,
        "stage3b_preresolution_disposition": disposition,
        "eligible_for_formal_relation_resolution": eligible,
        "provider_required": False,
        "candidate_materialized": False,
        "evidence_ids": candidate.get("evidence_ids") or [],
        "dependency_candidate_ids": candidate.get("depends_on_candidate_ids") or [],
    }


def _sample_preresolution(
    candidates: list[dict[str, Any]],
    dispositions: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    unresolved: list[dict[str, Any]] = []
    for candidate in candidates:
        if candidate["candidate_type"] != "sample_mention":
            continue
        candidate_id = str(candidate["candidate_id"])
        base = dispositions[candidate_id]
        if base["stage3b_preresolution_disposition"] == "canonical_alias_only":
            unresolved.append(
                {
                    "candidate_id": candidate_id,
                    "status": "canonical_alias_only",
                    "canonical_sample_id": None,
                    "provider_required": False,
                    "evidence_ids": candidate.get("evidence_ids") or [],
                }
            )
            continue
        if not base["eligible_for_formal_relation_resolution"]:
            unresolved.append(
                {
                    "candidate_id": candidate_id,
                    "status": base["stage3b_preresolution_disposition"],
                    "canonical_sample_id": None,
                    "provider_required": False,
                    "evidence_ids": candidate.get("evidence_ids") or [],
                }
            )
            continue
        scope = _example_scope(candidate)
        role_key = _sample_role_key(candidate)
        if not scope or not role_key:
            unresolved.append(
                {
                    "candidate_id": candidate_id,
                    "status": "provider_identity_or_assignment_required",
                    "canonical_sample_id": None,
                    "provider_required": True,
                    "example_scope": scope,
                    "role_key": role_key or None,
                    "context_pack_id": candidate["context_pack_id"],
                    "evidence_ids": candidate.get("evidence_ids") or [],
                }
            )
            continue
        groups[(scope, role_key)].append(candidate)
    mapping: dict[str, str] = {}
    canonical: dict[str, dict[str, Any]] = {}
    rows = list(unresolved)
    for (scope, role_key), members in sorted(groups.items()):
        sample_id = stable_id("SMP", DOCUMENT_ID, scope, role_key)
        row = {
            "canonical_sample_id": sample_id,
            "example_scope": scope,
            "role_key": role_key,
            "candidate_ids": sorted(str(item["candidate_id"]) for item in members),
            "evidence_ids": sorted(
                {
                    str(evidence_id)
                    for item in members
                    for evidence_id in item.get("evidence_ids") or []
                }
            ),
            "status": "deterministic_example_scoped_identity",
            "rule": "example_scope_plus_local_role_v1",
            "provider_required": False,
            "identity_evidence_present": True,
        }
        canonical[sample_id] = row
        for member in members:
            mapping[str(member["candidate_id"])] = sample_id
            rows.append(
                {
                    "candidate_id": member["candidate_id"],
                    "status": "deterministic_example_scoped_identity",
                    "canonical_sample_id": sample_id,
                    "provider_required": False,
                    "example_scope": scope,
                    "role_key": role_key,
                    "evidence_ids": member.get("evidence_ids") or [],
                }
            )
    rows.sort(key=lambda row: str(row["candidate_id"]))
    expected = sum(candidate["candidate_type"] == "sample_mention" for candidate in candidates)
    if len(rows) != expected:
        raise PatentStage3BPlanningError("sample preresolution coverage changed")
    return rows, mapping, canonical


def _method_preresolution(
    candidates: list[dict[str, Any]],
    dispositions: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, dict[str, Any]]]:
    exact: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        if candidate["candidate_type"] != "test_method":
            continue
        candidate_id = str(candidate["candidate_id"])
        base = dispositions[candidate_id]
        identity = _method_identity(candidate)
        identity_sha = _canonical_hash(identity)
        if base["stage3b_preresolution_disposition"] == "canonical_alias_only":
            rows.append(
                {
                    "candidate_id": candidate_id,
                    "status": "canonical_alias_only",
                    "canonical_test_method_id": None,
                    "identity": identity,
                    "identity_sha256": identity_sha,
                    "provider_required": False,
                    "evidence_ids": candidate.get("evidence_ids") or [],
                }
            )
        elif base["eligible_for_formal_relation_resolution"]:
            exact[identity_sha].append(candidate)
        else:
            rows.append(
                {
                    "candidate_id": candidate_id,
                    "status": base["stage3b_preresolution_disposition"],
                    "canonical_test_method_id": None,
                    "identity": identity,
                    "identity_sha256": identity_sha,
                    "provider_required": False,
                    "evidence_ids": candidate.get("evidence_ids") or [],
                }
            )
    mapping: dict[str, str] = {}
    canonical: dict[str, dict[str, Any]] = {}
    for identity_sha, members in sorted(exact.items()):
        method_id = stable_id("TM", DOCUMENT_ID, identity_sha)
        cluster = {
            "canonical_test_method_id": method_id,
            "identity": _method_identity(members[0]),
            "identity_sha256": identity_sha,
            "candidate_ids": sorted(str(item["candidate_id"]) for item in members),
            "evidence_ids": sorted(
                {
                    str(evidence_id)
                    for item in members
                    for evidence_id in item.get("evidence_ids") or []
                }
            ),
            "status": "deterministic_exact_method_identity",
            "identity_fields": list(METHOD_IDENTITY_FIELDS),
        }
        canonical[method_id] = cluster
        for member in members:
            mapping[str(member["candidate_id"])] = method_id
            rows.append(
                {
                    "candidate_id": member["candidate_id"],
                    "status": "deterministic_exact_method_identity",
                    "canonical_test_method_id": method_id,
                    "identity": cluster["identity"],
                    "identity_sha256": identity_sha,
                    "provider_required": False,
                    "evidence_ids": member.get("evidence_ids") or [],
                }
            )
    rows.sort(key=lambda row: str(row["candidate_id"]))
    expected = sum(candidate["candidate_type"] == "test_method" for candidate in candidates)
    if len(rows) != expected:
        raise PatentStage3BPlanningError("method preresolution coverage changed")
    return rows, mapping, canonical


def _measurement_matrix(
    candidates: list[dict[str, Any]],
    dispositions: dict[str, dict[str, Any]],
    sample_map: dict[str, str],
    method_map: dict[str, str],
) -> list[dict[str, Any]]:
    by_id = {str(row["candidate_id"]): row for row in candidates}
    sample_by_scope: dict[str, set[str]] = defaultdict(set)
    for candidate_id, sample_id in sample_map.items():
        scope = _example_scope(by_id[candidate_id])
        if scope and _sample_role_key(by_id[candidate_id]) == "final_adhesive":
            sample_by_scope[scope].add(sample_id)
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        if candidate["candidate_type"] != "measurement":
            continue
        candidate_id = str(candidate["candidate_id"])
        raw = candidate.get("raw_payload") or {}
        deps = [str(value) for value in candidate.get("depends_on_candidate_ids") or []]
        sample_ids = {sample_map[value] for value in deps if value in sample_map}
        method_ids = {method_map[value] for value in deps if value in method_map}
        scope = _example_scope(candidate)
        if not sample_ids and scope:
            sample_ids.update(sample_by_scope.get(scope, set()))
        base = dispositions[candidate_id]
        issue_codes = set(candidate.get("issue_codes") or [])
        if base["stage3b_preresolution_disposition"] in {
            "canonical_alias_only",
            "excluded_dropped",
        }:
            classification = "excluded"
        elif issue_codes.intersection(
            {"dependency_sample_dropped", "dependency_method_missing"}
        ) or (
            any(by_id.get(value, {}).get("validation_status") == "dropped" for value in deps)
            and len(sample_ids) != 1
        ):
            classification = "dependency_dropped"
        elif base["stage3b_preresolution_disposition"] == "unresolved_table_cell":
            classification = "unresolved_table_cell"
        elif len(sample_ids) == 1 and len(method_ids) == 1:
            classification = "formal_link_ready"
        elif len(sample_ids) != 1 and len(method_ids) != 1:
            classification = "both_links_required"
        elif len(sample_ids) != 1:
            classification = "sample_link_required"
        else:
            classification = "method_link_required"
        provider_required = classification in {
            "sample_link_required",
            "method_link_required",
            "both_links_required",
        }
        rows.append(
            {
                "candidate_id": candidate_id,
                "stage3a_status": candidate["validation_status"],
                "classification": classification,
                "provider_required": provider_required,
                "canonical_sample_ids": sorted(sample_ids),
                "canonical_test_method_ids": sorted(method_ids),
                "dependency_candidate_ids": deps,
                "issue_codes": sorted(issue_codes),
                "raw_value": raw.get("raw_value"),
                "raw_unit": raw.get("raw_unit"),
                "missing_reason": raw.get("missing_reason"),
                "example_scope": scope,
                "evidence_ids": candidate.get("evidence_ids") or [],
                "formal_contract_valid": (
                    classification == "formal_link_ready"
                    and len(sample_ids) == 1
                    and len(method_ids) == 1
                    and bool(candidate.get("evidence_ids"))
                ),
            }
        )
    rows.sort(key=lambda row: str(row["candidate_id"]))
    if len(rows) != 70:
        raise PatentStage3BPlanningError("measurement matrix coverage is not 70/70")
    return rows


def _inheritance_plan(
    candidates: list[dict[str, Any]],
    dispositions: dict[str, dict[str, Any]],
    sample_map: dict[str, str],
    stage3a_dispositions: list[dict[str, Any]],
) -> dict[str, Any]:
    by_id = {str(row["candidate_id"]): row for row in candidates}
    source_candidates = [
        candidate_id
        for candidate_id in sample_map
        if _example_scope(by_id[candidate_id]) == "实施例1"
        and _sample_role_key(by_id[candidate_id]) == "final_adhesive"
    ]
    target_candidates = [
        candidate_id
        for candidate_id in sample_map
        if _example_scope(by_id[candidate_id]) == "对比例2"
        and _sample_role_key(by_id[candidate_id]) == "final_adhesive"
    ]
    source_ids = {sample_map[value] for value in source_candidates}
    target_ids = {sample_map[value] for value in target_candidates}
    if len(source_ids) != 1 or len(target_ids) != 1:
        raise PatentStage3BPlanningError("Example 1 / Comparative Example 2 identity is not unique")
    inheritance_rows = [
        row
        for row in stage3a_dispositions
        if row.get("final_disposition") in {"overridden", "inherited"}
    ]
    if len(inheritance_rows) != 1:
        raise PatentStage3BPlanningError("frozen inheritance disposition changed")
    inheritance_evidence = sorted(
        set(inheritance_rows[0].get("llm_decision", {}).get("evidence_ids", []))
    )
    source_formulation: list[str] = []
    source_procedure: list[str] = []
    for candidate in candidates:
        candidate_id = str(candidate["candidate_id"])
        if not dispositions[candidate_id]["eligible_for_formal_relation_resolution"]:
            continue
        if candidate["candidate_type"] == "formulation_fact":
            deps = candidate.get("depends_on_candidate_ids") or []
            if any(
                value in sample_map and _example_scope(by_id[value]) == "实施例1" for value in deps
            ):
                source_formulation.append(candidate_id)
        elif candidate["candidate_type"] == "procedure_step":
            local_ref = str((candidate.get("raw_payload") or {}).get("local_ref") or "")
            if local_ref.casefold().startswith("ex1-"):
                source_procedure.append(candidate_id)
    inherited_ids = sorted(source_formulation + source_procedure)
    override_source_ids = sorted(
        candidate_id
        for candidate_id in sample_map
        if _example_scope(by_id[candidate_id]) == "实施例1"
        and _sample_role_key(by_id[candidate_id]) == "silane-xl"
    )
    if len(override_source_ids) != 1:
        raise PatentStage3BPlanningError("Example 1 S7 override material identity is not unique")
    materializations = [
        {
            "derived_entity_id": stable_id(
                "INH", DOCUMENT_ID, candidate_id, next(iter(target_ids))
            ),
            "source_entity_id": candidate_id,
            "target_sample_id": next(iter(target_ids)),
            "fact_origin": "derived/inherited",
            "source_fact_evidence_ids": by_id[candidate_id].get("evidence_ids") or [],
            "inheritance_evidence_ids": inheritance_evidence,
            "source_fact_id_preserved": True,
            "direct_source_fact": False,
        }
        for candidate_id in inherited_ids
    ]
    return {
        "version": "patent-stage3b-inheritance-materialization-v1",
        "document_id": DOCUMENT_ID,
        "relation": {
            "relation_id": stable_id(
                "REL",
                DOCUMENT_ID,
                next(iter(source_ids)),
                next(iter(target_ids)),
                "inherits_from_example",
            ),
            "source_sample_id": next(iter(source_ids)),
            "target_sample_id": next(iter(target_ids)),
            "source_sample_label": "实施例1",
            "target_sample_label": "对比例2",
            "relation_type": "inherits_from_example",
            "evidence_ids": inheritance_evidence,
            "status": "stage3a_resolved_no_provider_requery",
        },
        "inherited_source_entity_ids": inherited_ids,
        "overridden_entity_ids": override_source_ids,
        "override": {
            "step": "S7",
            "replaced_material": "硅烷封端动态交联剂",
            "replacement_material": "1,4-丁二醇",
            "evidence_ids": inheritance_evidence,
            "source": "explicit_stage3a_override",
            "source_entity_ids": override_source_ids,
            "materialization": {
                "derived_entity_id": stable_id(
                    "OVR",
                    DOCUMENT_ID,
                    override_source_ids[0],
                    next(iter(target_ids)),
                    "1,4-丁二醇",
                ),
                "target_sample_id": next(iter(target_ids)),
                "fact_origin": "derived/override",
                "source_fact_evidence_ids": by_id[override_source_ids[0]].get("evidence_ids") or [],
                "override_evidence_ids": inheritance_evidence,
                "direct_source_fact": False,
            },
        },
        "unchanged_fields": ["所有其他步骤和参数"],
        "unresolved_inheritance_fields": [
            row["evidence_id"]
            for row in stage3a_dispositions
            if row.get("final_disposition") == "unresolved_inheritance"
        ],
        "effective_formulation_procedure_view": materializations,
        "prohibited_inheritance_entity_types": [
            "measurement",
            "test_method",
            "performance_result",
            "claim",
            "recommended_range",
        ],
        "measurement_inherited_count": 0,
        "test_method_inherited_count": 0,
        "source_fact_ids_copied": False,
        "provider_requery_required": False,
    }


def _assignment_matrix(
    candidates: list[dict[str, Any]],
    dispositions: dict[str, dict[str, Any]],
    sample_map: dict[str, str],
) -> list[dict[str, Any]]:
    by_id = {str(row["candidate_id"]): row for row in candidates}
    sample_by_scope_role: dict[tuple[str, str], set[str]] = defaultdict(set)
    for candidate_id, sample_id in sample_map.items():
        sample = by_id[candidate_id]
        scope = _example_scope(sample)
        if scope:
            sample_by_scope_role[(scope, _sample_role_key(sample))].add(sample_id)
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        if candidate["candidate_type"] not in {
            "formulation_fact",
            "procedure_step",
        }:
            continue
        candidate_id = str(candidate["candidate_id"])
        base = dispositions[candidate_id]
        deps = [str(value) for value in candidate.get("depends_on_candidate_ids") or []]
        sample_ids = {sample_map[value] for value in deps if value in sample_map}
        scope = _example_scope(candidate)
        raw = candidate.get("raw_payload") or {}
        if not sample_ids and scope:
            local_sample_ref = str(raw.get("local_sample_ref") or "")
            role_key = "final_adhesive" if "adhesive" in local_sample_ref else ""
            if role_key:
                sample_ids.update(sample_by_scope_role.get((scope, role_key), set()))
        if base["stage3b_preresolution_disposition"] in {
            "excluded_dropped",
            "excluded_claim",
            "excluded_secondary",
            "context_only",
            "canonical_alias_only",
        }:
            status = base["stage3b_preresolution_disposition"]
            provider_required = False
        elif len(sample_ids) == 1:
            status = "deterministic_sample_assignment"
            provider_required = False
        elif candidate["validation_status"] in {"validated", "unmapped", "quarantined"}:
            status = "provider_assignment_required"
            provider_required = True
        else:
            status = "unresolved"
            provider_required = False
        rows.append(
            {
                "candidate_id": candidate_id,
                "candidate_type": candidate["candidate_type"],
                "stage3a_status": candidate["validation_status"],
                "status": status,
                "provider_required": provider_required,
                "canonical_sample_ids": sorted(sample_ids),
                "example_scope": scope,
                "context_pack_id": candidate["context_pack_id"],
                "evidence_ids": candidate.get("evidence_ids") or [],
            }
        )
    rows.sort(key=lambda row: str(row["candidate_id"]))
    if len(rows) != 128:
        raise PatentStage3BPlanningError("assignment matrix coverage is not 128/128")
    return rows


def _pack_specs(
    sample_rows: list[dict[str, Any]],
    assignments: list[dict[str, Any]],
    method_rows: list[dict[str, Any]],
    measurement_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    sample_groups: dict[str, list[str]] = defaultdict(list)
    for row in sample_rows:
        if row["provider_required"]:
            sample_groups[str(row.get("context_pack_id") or "no-context")].append(
                str(row["candidate_id"])
            )
    for context_id, ids in sorted(sample_groups.items()):
        for index in range(0, len(ids), MAX_TARGETS):
            specs.append(
                {
                    "pack_kind": "sample_identity",
                    "group": f"{context_id}:{index // MAX_TARGETS + 1}",
                    "target_candidate_ids": sorted(ids)[index : index + MAX_TARGETS],
                    "context_pack_ids": [context_id],
                    "route_class": "patent_semantic",
                }
            )
    assignment_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in assignments:
        if row["provider_required"]:
            assignment_groups[(str(row["candidate_type"]), str(row["context_pack_id"]))].append(
                str(row["candidate_id"])
            )
    for (candidate_type, context_id), ids in sorted(assignment_groups.items()):
        kind: RelationKind = (
            "formulation_assignment"
            if candidate_type == "formulation_fact"
            else "procedure_assignment"
        )
        for index in range(0, len(ids), MAX_TARGETS):
            specs.append(
                {
                    "pack_kind": kind,
                    "group": f"{context_id}:{index // MAX_TARGETS + 1}",
                    "target_candidate_ids": sorted(ids)[index : index + MAX_TARGETS],
                    "context_pack_ids": [context_id],
                    "route_class": "patent_semantic",
                }
            )
    method_ids = [str(row["candidate_id"]) for row in method_rows if row["provider_required"]]
    for index in range(0, len(method_ids), MAX_TARGETS):
        specs.append(
            {
                "pack_kind": "test_method_identity",
                "group": f"local:{index // MAX_TARGETS + 1}",
                "target_candidate_ids": sorted(method_ids)[index : index + MAX_TARGETS],
                "context_pack_ids": [],
                "route_class": "clear_local",
            }
        )
    measurement_groups: dict[str, list[str]] = defaultdict(list)
    for row in measurement_rows:
        if row["provider_required"]:
            candidate_id = str(row["candidate_id"])
            measurement_groups[str(row.get("example_scope") or "unscoped")].append(candidate_id)
    for scope, ids in sorted(measurement_groups.items()):
        for index in range(0, len(ids), MAX_TARGETS):
            specs.append(
                {
                    "pack_kind": "measurement_linkage",
                    "group": f"{scope}:{index // MAX_TARGETS + 1}",
                    "target_candidate_ids": sorted(ids)[index : index + MAX_TARGETS],
                    "context_pack_ids": [],
                    "route_class": "clear_local",
                }
            )
    return specs


def _pack_payload(
    spec: dict[str, Any],
    *,
    candidates: list[dict[str, Any]],
    evidence_index: dict[str, dict[str, Any]],
    sample_map: dict[str, str],
    method_map: dict[str, str],
    canonical_samples: dict[str, dict[str, Any]],
    canonical_methods: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    by_id = {str(row["candidate_id"]): row for row in candidates}
    targets = sorted(str(value) for value in spec["target_candidate_ids"])
    related = set(targets)
    context_ids = set(spec.get("context_pack_ids") or [])
    for target in targets:
        related.update(str(value) for value in by_id[target].get("depends_on_candidate_ids") or [])
    for candidate in candidates:
        if (
            candidate["validation_status"] != "dropped"
            and str(candidate["context_pack_id"]) in context_ids
            and candidate["candidate_type"] in {"sample_mention", "test_method"}
        ):
            related.add(str(candidate["candidate_id"]))
    projections = [
        _candidate_projection(by_id[candidate_id])
        for candidate_id in sorted(related)
        if candidate_id in by_id
    ]
    evidence_ids = sorted(
        {
            str(evidence_id)
            for row in projections
            for evidence_id in row.get("evidence_ids") or []
            if str(evidence_id) in evidence_index
        }
    )
    seed = {
        "document_id": DOCUMENT_ID,
        "kind": spec["pack_kind"],
        "group": spec["group"],
        "targets": targets,
        "contexts": sorted(context_ids),
    }
    pack_id = stable_id("RPACK", DOCUMENT_ID, _canonical_hash(seed))
    allowed_sample_ids = sorted(
        {sample_map[candidate_id] for candidate_id in related if candidate_id in sample_map}
        | {
            sample_id
            for sample_id, sample in canonical_samples.items()
            if sample.get("example_scope")
            in {_example_scope(by_id[target]) for target in targets if target in by_id}
        }
    )
    allowed_method_ids = sorted(
        {method_map[candidate_id] for candidate_id in related if candidate_id in method_map}
        | set(canonical_methods)
        if spec["pack_kind"] == "measurement_linkage"
        else {method_map[candidate_id] for candidate_id in related if candidate_id in method_map}
    )
    return {
        "document_id": DOCUMENT_ID,
        "document_type": "patent",
        "pack_id": pack_id,
        "pack_kind": spec["pack_kind"],
        "group": spec["group"],
        "target_candidate_ids": targets,
        "candidate_ids": sorted(related),
        "context_pack_ids": sorted(context_ids),
        "allowed_evidence_ids": evidence_ids,
        "allowed_canonical_sample_ids": allowed_sample_ids,
        "allowed_canonical_test_method_ids": allowed_method_ids,
        "candidates": projections,
        "evidence": [evidence_index[value] for value in evidence_ids],
        "route_class": spec["route_class"],
        "same_wave_dependencies": [],
        "already_resolved_inheritance_excluded": True,
        "constraints": {
            "outside_evidence_forbidden": True,
            "new_entities_forbidden": True,
            "new_values_forbidden": True,
            "claims_are_not_executed_facts": True,
            "examples_and_comparatives_never_merge_by_similarity": True,
            "stage3a_inheritance_requery_forbidden": True,
        },
    }


def _prompt(settings: Settings) -> str:
    return (
        settings.project_root / "backend/prompts/literature_v2/patent_stage3b_relation_pack_v1.txt"
    ).read_text(encoding="utf-8")


def _request_contract(
    settings: Settings,
    revision: Path,
    payload: dict[str, Any],
) -> dict[str, Any]:
    routed = _execution_settings(settings, revision)
    executor = create_routed_executor(routed, provider=_NoCallProvider())
    context, messages, decision, request, cache_key = _runtime_request_components(
        settings=settings,
        executor=executor,
        payload=payload,
    )
    tokens = request_token_contract(decision, request)
    worst = {
        "pack_id": payload["pack_id"],
        "suggestions": [
            {
                "source_candidate_id": candidate_id,
                "target_candidate_id": "CAND-" + ("X" * 48),
                "target_canonical_id": "SMP-" + ("X" * 48),
                "decision": "unresolved",
                "evidence_ids": ["EVD-" + ("X" * 20)] * 12,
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
                    worst,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
            / 3
        ),
    )
    serialized = int(tokens["serialized_request_token_count"])
    if (
        len(payload["target_candidate_ids"]) > MAX_TARGETS
        or serialized > MAX_SERIALIZED_INPUT
        or not tokens["within_effective_limit"]
        or worst_tokens > MAX_WORST_OUTPUT
    ):
        raise PatentStage3BPlanningError(f"{payload['pack_id']}: input/output feasibility failed")
    return {
        **tokens,
        "pack_id": payload["pack_id"],
        "pack_kind": payload["pack_kind"],
        "target_count": len(payload["target_candidate_ids"]),
        "canonical_request_sha256": _payload_hash(request),
        "cache_key": cache_key,
        "cache_identity_version": CACHE_IDENTITY_VERSION,
        "model_name": decision.model_name,
        "model_tier": decision.model_tier.value,
        "thinking_mode": decision.thinking_mode.value,
        "reasoning_effort": decision.reasoning_effort,
        "configured_max_output_tokens": decision.max_output_tokens,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": hashlib.sha256(_prompt(settings).encode("utf-8")).hexdigest(),
        "schema_version": SCHEMA_VERSION,
        "schema_sha256": _canonical_hash(RelationPackResponse.model_json_schema()),
        "routing_policy_version": decision.routing_policy_version,
        "validator_version": VALIDATOR_VERSION,
        "raw_response_capture_policy": RAW_CAPTURE_POLICY,
        "transport_retry_policy": TRANSPORT_RETRY_POLICY,
        "note_overflow_policy": NOTE_OVERFLOW_POLICY,
        "worst_case_json_tokens": worst_tokens,
        "provider_ready": True,
    }


def _runtime_request_components(
    *,
    settings: Settings,
    executor: Any,
    payload: dict[str, Any],
) -> tuple[
    TaskContext,
    list[dict[str, str]],
    Any,
    dict[str, Any],
    str,
]:
    """Build the exact frozen request used by both planner and executor."""

    clear = payload["route_class"] == "clear_local"
    task_type = (
        TaskType.LITERATURE_SAMPLE_RELATION_RESOLUTION
        if payload["pack_kind"] in {"sample_identity", "sample_role_family"}
        else TaskType.LITERATURE_METHOD_MEASUREMENT_LINKAGE
    )
    context = TaskContext(
        task_type=task_type,
        complexity=TaskComplexity.SIMPLE if clear else TaskComplexity.COMPLEX,
        document_id=DOCUMENT_ID,
        document_type="patent",
        language="zh",
        input_token_estimate=1,
        has_cross_page_context=not clear,
        has_multiple_candidate_links=True,
        has_ambiguous_fields=not clear,
        risk_level=RiskLevel.LOW if clear else RiskLevel.MEDIUM,
        human_review_required=True,
        metadata={
            "explicit_thinking_mode": "disabled",
            "strict_no_recovery": True,
            "patent_stage3b_relation_pack": True,
        },
    )
    decision = executor.router.route(context)
    expected_tier = "flash" if clear else "pro"
    if decision.model_tier.value != expected_tier:
        raise PatentStage3BPlanningError(f"{payload['pack_id']}: expected {expected_tier} route")
    decision = decision.model_copy(
        update={
            "thinking_mode": ThinkingMode.DISABLED,
            "reasoning_effort": None,
            "max_output_tokens": 6000,
            "max_retries": 0,
            "route_override": True,
            "override_reason": "frozen_patent_stage3b_local_pack",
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
    return context, messages, decision, request, cache_key


def _stale_lineage(paths: dict[str, Path], settings: Settings) -> dict[str, Any]:
    roots = {
        "stage3b_root": paths["stage3b_root"],
        "stage3c": (settings.literature_v2_corpus_root / "07_stage3c/documents/real" / DOCUMENT_ID),
        "review": (settings.literature_v2_corpus_root / "10_stage4b1/documents/real" / DOCUMENT_ID),
    }
    artifacts: dict[str, list[dict[str, Any]]] = {}
    for name, root in roots.items():
        rows: list[dict[str, Any]] = []
        if root.is_dir():
            for path in sorted(item for item in root.rglob("*") if item.is_file()):
                if paths["revision"] in path.parents or path == paths["revision"]:
                    continue
                if name == "review" and path.name == "billable_budget_ledger.json":
                    continue
                rows.append(
                    {
                        "path": path.as_posix(),
                        "sha256": sha256_file(path),
                        "status": "stale_inactive",
                    }
                )
        artifacts[name] = rows
    return {
        "version": "patent-stage3b-stale-lineage-v1",
        "document_id": DOCUMENT_ID,
        "reason": "new_active_stage3a_revision_dependency",
        "artifacts": artifacts,
        "old_artifacts_modified": False,
    }


def _build(settings: Settings, paths: dict[str, Path]) -> dict[str, bytes]:
    stage2_validation = validate_stage2_artifact_set(paths["stage2"])
    stage3a_validation = validate_stage3a_artifact_set(paths["stage3a"])
    if not stage2_validation.get("valid") or not stage3a_validation.get("valid"):
        raise PatentStage3BPlanningError("Stage2/Stage3A validator is not valid")
    if sha256_file(paths["source"]) != SOURCE_SHA256:
        raise PatentStage3BPlanningError("source SHA changed")
    if _ledger(paths["ledger"]) != BASELINE_LEDGER:
        raise PatentStage3BPlanningError("ledger baseline changed")
    candidates = _read_jsonl(paths["stage3a"] / STAGE3A_FILES["candidate"])
    types = Counter(str(row["candidate_type"]) for row in candidates)
    statuses = Counter(str(row["validation_status"]) for row in candidates)
    ids = [str(row["candidate_id"]) for row in candidates]
    payloads: dict[str, str] = {}
    conflicts = 0
    for row in candidates:
        candidate_id = str(row["candidate_id"])
        digest = _canonical_hash(row)
        if candidate_id in payloads and payloads[candidate_id] != digest:
            conflicts += 1
        payloads[candidate_id] = digest
    coverage = _read_json(paths["stage3a"] / STAGE3A_FILES["coverage"])
    if (
        len(candidates) != 241
        or dict(types) != EXPECTED_TYPE_COUNTS
        or dict(statuses) != EXPECTED_STATUS_COUNTS
        or coverage.get("missed_evidence_ids") != []
        or len(ids) != len(set(ids))
        or conflicts
    ):
        raise PatentStage3BPlanningError("frozen Stage3A counts changed")
    stage2_hashes = {
        path.name: sha256_file(path) for path in sorted(paths["stage2"].iterdir()) if path.is_file()
    }
    stage3a_hashes = {
        key: sha256_file(paths["stage3a"] / filename) for key, filename in STAGE3A_FILES.items()
    }
    raw_result = _read_json(paths["stage3a"] / "patent_stage3a_recovery_provider_result.json")
    raw_capture = raw_result.get("raw_capture") or {}
    raw_path = Path(str(raw_capture.get("artifact_path") or ""))
    if (
        raw_capture.get("raw_content_sha256")
        != "6233d6cad092f1e546c2ee367284739b94e5b35b44e903ac3e537db84fc6f48e"
        or not raw_path.is_file()
    ):
        raise PatentStage3BPlanningError("Stage3A raw response changed")
    context_packs = {
        str(row["context_pack_id"]): row
        for row in _read_jsonl(paths["stage2"] / "candidate_context_packs.jsonl")
    }
    stage3a_dispositions = _read_jsonl(paths["stage3a"] / STAGE3A_FILES["evidence_disposition"])
    disposition_rows = [
        candidate_disposition(candidate, packs=context_packs) for candidate in candidates
    ]
    disposition_map = {str(row["candidate_id"]): row for row in disposition_rows}
    sample_rows, sample_map, canonical_samples = _sample_preresolution(candidates, disposition_map)
    method_rows, method_map, canonical_methods = _method_preresolution(candidates, disposition_map)
    measurement_rows = _measurement_matrix(
        candidates,
        disposition_map,
        sample_map,
        method_map,
    )
    assignment_rows = _assignment_matrix(candidates, disposition_map, sample_map)
    inheritance = _inheritance_plan(
        candidates,
        disposition_map,
        sample_map,
        stage3a_dispositions,
    )
    artifacts = _load_stage2_artifacts(paths["stage2"])
    evidence = _evidence_index(artifacts=artifacts, document_id=DOCUMENT_ID)
    specs = _pack_specs(sample_rows, assignment_rows, method_rows, measurement_rows)
    packs = [
        _pack_payload(
            spec,
            candidates=candidates,
            evidence_index=evidence,
            sample_map=sample_map,
            method_map=method_map,
            canonical_samples=canonical_samples,
            canonical_methods=canonical_methods,
        )
        for spec in specs
    ]
    if len({row["pack_id"] for row in packs}) != len(packs):
        raise PatentStage3BPlanningError("relation pack ID collision")
    packed_targets = [
        str(candidate_id) for pack in packs for candidate_id in pack["target_candidate_ids"]
    ]
    if len(packed_targets) != len(set(packed_targets)) or any(
        pack["same_wave_dependencies"] for pack in packs
    ):
        raise PatentStage3BPlanningError(
            "relation packs overlap or have a same-wave output dependency"
        )
    contracts = [_request_contract(settings, paths["revision"], pack) for pack in packs]
    if len({row["canonical_request_sha256"] for row in contracts}) != len(contracts) or len(
        {row["cache_key"] for row in contracts}
    ) != len(contracts):
        raise PatentStage3BPlanningError("request or cache identity collision")
    provider_target_ids = {
        str(candidate_id) for pack in packs for candidate_id in pack["target_candidate_ids"]
    }
    route_distribution = dict(
        sorted(Counter(f"{row['model_tier']}_{row['thinking_mode']}" for row in contracts).items())
    )
    serialized_input = sum(int(row["serialized_request_token_count"]) for row in contracts)
    worst_output = sum(int(row["worst_case_json_tokens"]) for row in contracts)
    top_inputs = sorted(
        (int(row["serialized_request_token_count"]) for row in contracts),
        reverse=True,
    )[:TRANSPORT_RESERVE]
    top_outputs = sorted(
        (int(row["worst_case_json_tokens"]) for row in contracts),
        reverse=True,
    )[:TRANSPORT_RESERVE]
    planned_input = math.ceil(serialized_input * INPUT_FACTOR)
    retry_input = math.ceil(sum(top_inputs) * INPUT_FACTOR)
    planned_output = math.ceil(worst_output * OUTPUT_FACTOR)
    retry_output = math.ceil(sum(top_outputs) * OUTPUT_FACTOR)
    budget = {
        "version": "patent-stage3b-budget-proposal-v1",
        "document_id": DOCUMENT_ID,
        "baseline": BASELINE_LEDGER,
        "provider_pack_count": len(packs),
        "transport_retry_reserve": TRANSPORT_RESERVE,
        "python_deterministic_terminal_count": len(candidates) - len(provider_target_ids),
        "provider_relation_target_count": len(provider_target_ids),
        "route_distribution": route_distribution,
        "serialized_input_tokens": serialized_input,
        "input_plan_1_35x": planned_input,
        "transport_input_reserve_1_35x": retry_input,
        "worst_case_output_tokens": worst_output,
        "output_plan_1_50x": planned_output,
        "transport_output_reserve_1_50x": retry_output,
        "recommended_cumulative_hard_limits": {
            "provider_calls": BASELINE_LEDGER["provider_calls"] + len(packs) + TRANSPORT_RESERVE,
            "input_tokens": BASELINE_LEDGER["input_tokens"] + planned_input + retry_input,
            "output_tokens": BASELINE_LEDGER["output_tokens"] + planned_output + retry_output,
        },
        "provider_calls_authorized_now": 0,
    }
    snapshot_rows = [
        {
            "record_type": "metadata",
            "document_id": DOCUMENT_ID,
            "source_sha256": SOURCE_SHA256,
            "stage2_artifact_hashes": stage2_hashes,
            "stage3a_artifact_hashes": stage3a_hashes,
            "ledger_sha256": sha256_file(paths["ledger"]),
            "routing_log_sha256": sha256_file(paths["routing"]),
            "raw_content_sha256": raw_capture["raw_content_sha256"],
            "raw_artifact_sha256": sha256_file(raw_path),
        },
        *[
            {
                "record_type": "candidate",
                "candidate_id": row["candidate_id"],
                "payload": row,
            }
            for row in sorted(candidates, key=lambda item: str(item["candidate_id"]))
        ],
        *[
            {
                "record_type": "evidence_disposition",
                "evidence_id": row["evidence_id"],
                "payload": row,
            }
            for row in sorted(
                stage3a_dispositions,
                key=lambda item: str(item["evidence_id"]),
            )
        ],
    ]
    snapshot_bytes = _canonical_jsonl(snapshot_rows)
    manifest = {
        "version": "patent-stage3b-input-snapshot-manifest-v1",
        "document_id": DOCUMENT_ID,
        "status": "frozen",
        "active_stage3a_revision": ACTIVE_STAGE3A_REVISION,
        "input_snapshot_sha256": hashlib.sha256(snapshot_bytes).hexdigest(),
        "source_sha256": SOURCE_SHA256,
        "stage2_artifact_hashes": stage2_hashes,
        "stage2_artifact_set_sha256": _canonical_hash(stage2_hashes),
        "stage3a_artifact_hashes": stage3a_hashes,
        "ledger_sha256": sha256_file(paths["ledger"]),
        "routing_log_sha256": sha256_file(paths["routing"]),
        "raw_content_sha256": raw_capture["raw_content_sha256"],
        "raw_artifact_sha256": sha256_file(raw_path),
        "counts": {
            "candidates": len(candidates),
            "candidate_types": dict(sorted(types.items())),
            "validation_statuses": dict(sorted(statuses.items())),
            "missed_evidence": 0,
            "same_id_different_payload": conflicts,
        },
        "stage2_validation": stage2_validation,
        "stage3a_validation": stage3a_validation,
    }
    preresolution = {
        "version": "patent-stage3b-deterministic-preresolution-v1",
        "document_id": DOCUMENT_ID,
        "candidate_dispositions": disposition_rows,
        "candidate_disposition_counts": dict(
            sorted(
                Counter(
                    str(row["stage3b_preresolution_disposition"]) for row in disposition_rows
                ).items()
            )
        ),
        "sample_identity": {
            "rows": sample_rows,
            "canonical_sample_candidates": sorted(
                canonical_samples.values(),
                key=lambda row: str(row["canonical_sample_id"]),
            ),
            "canonical_sample_count": len(canonical_samples),
            "provider_required_mentions": sum(
                bool(row["provider_required"]) for row in sample_rows
            ),
            "unassigned_mentions": sum(
                row.get("canonical_sample_id") is None for row in sample_rows
            ),
            "example_comparative_similarity_merge_forbidden": True,
        },
        "test_method_identity": {
            "rows": method_rows,
            "canonical_methods": sorted(
                canonical_methods.values(),
                key=lambda row: str(row["canonical_test_method_id"]),
            ),
            "canonical_method_count": len(canonical_methods),
            "identity_fields": list(METHOD_IDENTITY_FIELDS),
        },
        "candidate_assignment": assignment_rows,
        "python_deterministic_preresolution_count": len(disposition_rows),
        "python_deterministic_terminal_count": len(candidates) - len(provider_target_ids),
        "provider_relation_target_count": len(provider_target_ids),
        "formal_package_gates": {
            "sample_identity_evidence_required": True,
            "formulation_sample_evidence_required": True,
            "procedure_sample_or_series_required": True,
            "test_method_evidence_required": True,
            "measurement_sample_method_evidence_required": True,
            "formal_measurement_orphan_target": 0,
            "claims_promoted_target": 0,
            "unresolved_table_cell_promoted_target": 0,
            "dropped_candidate_revived_target": 0,
            "duplicate_entity_materialized_target": 0,
        },
    }
    feasibility = {
        "version": "patent-stage3b-output-feasibility-v1",
        "document_id": DOCUMENT_ID,
        "all_provider_ready": all(row["provider_ready"] for row in contracts),
        "max_targets_per_pack": MAX_TARGETS,
        "serialized_input_target": MAX_SERIALIZED_INPUT,
        "worst_case_output_limit": MAX_WORST_OUTPUT,
        "contracts": contracts,
        "request_sha256_set": [row["canonical_request_sha256"] for row in contracts],
        "cache_key_set": [row["cache_key"] for row in contracts],
        "request_set_sha256": _canonical_hash(
            [row["canonical_request_sha256"] for row in contracts]
        ),
        "cache_key_set_sha256": _canonical_hash([row["cache_key"] for row in contracts]),
        "parent_child_map": [
            {
                "pack_id": row["pack_id"],
                "target_candidate_ids": row["target_candidate_ids"],
                "child_count": 1,
                "split_required": False,
            }
            for row in packs
        ],
    }
    stale = _stale_lineage(paths, settings)
    payloads_out = {
        "stage3b_input_snapshot.jsonl": snapshot_bytes,
        "stage3b_input_snapshot_manifest.json": _canonical_bytes(manifest),
        "stage3b_deterministic_preresolution.json": _canonical_bytes(preresolution),
        "stage3b_inheritance_materialization_plan.json": _canonical_bytes(inheritance),
        "stage3b_measurement_linkage_matrix.json": _canonical_bytes(
            {
                "version": "patent-stage3b-measurement-linkage-matrix-v1",
                "document_id": DOCUMENT_ID,
                "rows": measurement_rows,
                "classification_counts": dict(
                    sorted(Counter(str(row["classification"]) for row in measurement_rows).items())
                ),
                "formal_measurement_orphan_target": 0,
            }
        ),
        "stage3b_relation_packs.jsonl": _canonical_jsonl(packs),
        "stage3b_output_feasibility.json": _canonical_bytes(feasibility),
        "stage3b_budget_proposal.json": _canonical_bytes(budget),
        "stage3b_stale_lineage.json": _canonical_bytes(stale),
    }
    return payloads_out


def plan_stage3b(
    settings: Settings,
    *,
    document_id: str,
) -> dict[str, Any]:
    if document_id != DOCUMENT_ID:
        raise PatentStage3BPlanningError("planner is document-specific")
    paths = _paths(settings)
    for lock in (
        paths["stage3a_root"] / "run.lock",
        paths["stage3b_root"] / "run.lock",
    ):
        if lock.exists():
            raise PatentStage3BPlanningError(f"active run.lock exists: {lock}")
    protected = {
        "ledger": sha256_file(paths["ledger"]),
        "routing": sha256_file(paths["routing"]),
        **{
            f"stage3a:{key}": sha256_file(paths["stage3a"] / filename)
            for key, filename in STAGE3A_FILES.items()
        },
    }
    runs = [_build(settings, paths) for _ in range(3)]
    hashes = [
        {name: hashlib.sha256(data).hexdigest() for name, data in run.items()} for run in runs
    ]
    if not hashes[0] == hashes[1] == hashes[2]:
        raise PatentStage3BPlanningError("three replans are not byte-stable")
    with RunLock(paths["revision"] / "run.lock", PLAN_VERSION):
        for name, data in runs[0].items():
            _write_once(paths["revision"] / name, data)
    protected_after = {
        "ledger": sha256_file(paths["ledger"]),
        "routing": sha256_file(paths["routing"]),
        **{
            f"stage3a:{key}": sha256_file(paths["stage3a"] / filename)
            for key, filename in STAGE3A_FILES.items()
        },
    }
    if protected_after != protected or _ledger(paths["ledger"]) != BASELINE_LEDGER:
        raise PatentStage3BPlanningError("zero-call planning mutated frozen state")
    proof = {
        "version": "patent-stage3b-stability-proof-v1",
        "document_id": DOCUMENT_ID,
        "runs": [
            {
                "run": index + 1,
                "artifact_hashes": hashes[index],
                "provider_calls": 0,
            }
            for index in range(3)
        ],
        "input_snapshot_sha_equal": len({row["stage3b_input_snapshot.jsonl"] for row in hashes})
        == 1,
        "inheritance_plan_sha_equal": len(
            {row["stage3b_inheritance_materialization_plan.json"] for row in hashes}
        )
        == 1,
        "relation_pack_set_equal": len({row["stage3b_relation_packs.jsonl"] for row in hashes})
        == 1,
        "request_cache_token_budget_equal": len(
            {row["stage3b_output_feasibility.json"] for row in hashes}
        )
        == 1,
        "ledger_sha256_unchanged": protected["ledger"] == protected_after["ledger"],
        "routing_log_sha256_unchanged": protected["routing"] == protected_after["routing"],
        "stage3a_hashes_unchanged": protected == protected_after,
        "provider_calls": 0,
    }
    proof_path = paths["revision"] / "stage3b_stability_proof.json"
    _write_once(proof_path, _canonical_bytes(proof))
    preresolution = _read_json(paths["revision"] / "stage3b_deterministic_preresolution.json")
    feasibility = _read_json(paths["revision"] / "stage3b_output_feasibility.json")
    budget = _read_json(paths["revision"] / "stage3b_budget_proposal.json")
    packs = _read_jsonl(paths["revision"] / "stage3b_relation_packs.jsonl")
    return {
        "status": "planned_awaiting_approval",
        "document_id": DOCUMENT_ID,
        "revision_dir": paths["revision"].as_posix(),
        "input_snapshot_sha256": hashes[0]["stage3b_input_snapshot.jsonl"],
        "input_manifest_sha256": hashes[0]["stage3b_input_snapshot_manifest.json"],
        "preresolution_sha256": hashes[0]["stage3b_deterministic_preresolution.json"],
        "inheritance_plan_sha256": hashes[0]["stage3b_inheritance_materialization_plan.json"],
        "relation_packs_sha256": hashes[0]["stage3b_relation_packs.jsonl"],
        "output_feasibility_sha256": hashes[0]["stage3b_output_feasibility.json"],
        "budget_proposal_sha256": hashes[0]["stage3b_budget_proposal.json"],
        "stability_proof_sha256": sha256_file(proof_path),
        "provider_calls": 0,
        "canonical_sample_candidate_count": preresolution["sample_identity"][
            "canonical_sample_count"
        ],
        "canonical_test_method_count": preresolution["test_method_identity"][
            "canonical_method_count"
        ],
        "relation_pack_count": len(packs),
        "relation_pack_kind_counts": dict(
            sorted(Counter(str(row["pack_kind"]) for row in packs).items())
        ),
        "route_distribution": dict(
            sorted(
                Counter(
                    f"{row['model_tier']}_{row['thinking_mode']}"
                    for row in feasibility["contracts"]
                ).items()
            )
        ),
        "budget": budget,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        result = plan_stage3b(
            Settings(project_root=args.project_root.resolve()),
            document_id=args.document_id,
        )
    except PatentStage3BPlanningError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
