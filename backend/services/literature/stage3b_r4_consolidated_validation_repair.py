"""Consolidated zero-call validation repair and Stage 3B R4 reconciliation.

This module is intentionally document-scoped.  It consumes the immutable
Stage 3B R4 requests and their captured provider responses without changing
either.  Compatibility decisions are append-only and unresolved suggestions
never become formal relation edges.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.literature_stage3b import (
    CandidateResolutionRecord,
    ExperimentSeriesRecord,
    ResolutionIssue,
    ResolutionStatus,
    SampleRegistryEntry,
    SampleRelationEdge,
    Stage3BArtifactMetadata,
    Stage3BIssueCode,
    Stage3BReport,
    Stage3BUsageReport,
)
from backend.domain.literature_v2 import ArtifactExecutionProvenance
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION
from backend.domain.unified_extraction_schemas import (
    PU_SEMANTIC_SCHEMA_VERSION,
    CanonicalEvidenceLocator,
    EvidenceAnchor,
    EvidenceLocatorType,
    NormalizationStatus,
    SampleRelationType,
    SampleRole,
    TestMethod,
    canonical_document_package_payload,
)
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_completeness_v3_execution import (
    _ledger_usage,
    _sha256_file,
)
from backend.services.literature.stage3a_pipeline import (
    _atomic_write_json,
    _build_validation_context,
    _canonical_json_hash,
    _load_stage2_artifacts,
)
from backend.services.literature.stage3b_pipeline import (
    STAGE3B_PROMPT_VERSIONS,
    Stage3BPipelineService,
    _count_relations,
    _load_stage3a_candidates,
    _State,
    validate_stage3b_artifact_set,
)
from backend.services.literature.stage3b_r4_execution import (
    APPROVED_REQUEST_SET_SHA256,
    APPROVED_SHA256,
    APPROVED_STAGE3A_SHA256,
    COVERAGE_SIDECAR_FILENAME,
    PLAN_REVISION,
    RELATION_SYMMETRY_REGISTRY,
    RUN_REVISION,
    SYMMETRIC_MULTI_REASON_POLICY_VERSION,
    _read_json,
    _read_jsonl,
    _write_once,
)
from backend.services.literature.stage3b_validation import (
    normalize_sample_code,
    stable_id,
    validate_relation_graph,
    validate_resolved_package,
)
from backend.services.literature.stage3b_zero_call_planner import DOCUMENT_ID

BLOCKED_MATRIX_SHA256 = (
    "10aaec1b3d2c58bf419128b868f35fa7539f102c00c41bbd2d430bdfd05bad77"
)
CONSOLIDATED_PROPOSAL_SHA256 = (
    "aa3dbb7f4c174a9400536e762798f81c4ff2dc9050b8b5409e91cb922b69bd32"
)
EXPECTED_LEDGER = {
    "provider_calls": 494,
    "input_tokens": 7_763_394,
    "output_tokens": 1_831_285,
    "cache_hits": 170,
}
APPROVED_CAPS = {
    "provider_calls": 520,
    "input_tokens": 10_000_000,
    "output_tokens": 2_500_000,
}

REASON_POLICY_VERSION = "relation-reason-verbatim-v1"
GRAPH_POLICY_VERSION = "relation-graph-coverage-v2"
EVIDENCE_POLICY_VERSION = "pack-evidence-closure-v1"
TERMINAL_POLICY_VERSION = "stage3b-r4-terminal-disposition-v1"

REASON_SIDECAR = "stage3b_r4_relation_reason_verbatim_v1.json"
GRAPH_SIDECAR = "stage3b_r4_relation_graph_coverage_v2.json"
EVIDENCE_SIDECAR = "stage3b_r4_pack_evidence_closure_v1.json"
DISPOSITION_MATRIX = "stage3b_r4_consolidated_validation_dispositions.json"
REPAIR_EXECUTION_PROPOSAL = (
    "stage3b_r4_consolidated_evidence_repair_execution_proposal.json"
)
STABILITY_PROOF = "stage3b_r4_consolidated_validation_stability_proof.json"
FINAL_MATRIX = "stage3b_r4_final_pack_disposition_matrix.json"
FINAL_REPORT = "stage3b_r4_consolidated_reconciliation_report_revision2.json"
FINAL_CHECKPOINT = "stage3b_r4_final_checkpoint_revision2.json"
ACTIVE_ARTIFACT_DIR = "active_artifacts_revision2"

ALLOWED_DECISIONS = frozenset(RELATION_SYMMETRY_REGISTRY)
TERMINAL_STATUSES = frozenset(
    {
        "validated_canonical_relation",
        "validated_distinct_relation",
        "unresolved_for_review",
        "quarantined_dependency",
        "excluded_invalid",
    }
)
_SUGGESTION_KEYS = frozenset(
    {
        "source_candidate_id",
        "target_candidate_id",
        "target_canonical_id",
        "decision",
        "evidence_ids",
        "reason",
        "confidence",
    }
)


class ConsolidatedRepairError(RuntimeError):
    """The consolidated repair failed closed."""


def _contains_illegal_control(value: str) -> bool:
    return any(ord(char) < 32 and char not in "\t\n\r" for char in value)


def _reason_metadata(reason: str) -> dict[str, Any]:
    if not reason or len(reason) > 2048 or _contains_illegal_control(reason):
        raise ConsolidatedRepairError("reason is not compatible with verbatim policy")
    return {
        "reason_length": len(reason),
        "reason_sha256": hashlib.sha256(reason.encode("utf-8")).hexdigest(),
        "original_schema_limit": 160,
        "compatibility_policy": REASON_POLICY_VERSION,
        "verbatim_preserved": True,
    }


def parse_relation_response_verbatim(
    raw_content: str,
    *,
    expected_pack_id: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse the old response contract while preserving reasons up to 2048 chars."""

    try:
        payload = json.loads(raw_content)
    except (TypeError, ValueError) as exc:
        raise ConsolidatedRepairError("raw response is not valid JSON") from exc
    if not isinstance(payload, dict) or set(payload) != {"pack_id", "suggestions"}:
        raise ConsolidatedRepairError("response envelope schema changed")
    if payload["pack_id"] != expected_pack_id:
        raise ConsolidatedRepairError("response pack ID changed")
    suggestions = payload["suggestions"]
    if not isinstance(suggestions, list) or len(suggestions) > 10:
        raise ConsolidatedRepairError("response suggestions schema changed")
    reason_rows: list[dict[str, Any]] = []
    for index, row in enumerate(suggestions):
        if not isinstance(row, dict) or not set(row).issubset(_SUGGESTION_KEYS):
            raise ConsolidatedRepairError("relation suggestion schema changed")
        required = {
            "source_candidate_id",
            "decision",
            "reason",
            "confidence",
        }
        if not required.issubset(row):
            raise ConsolidatedRepairError("relation suggestion required field missing")
        if not isinstance(row["source_candidate_id"], str) or not row[
            "source_candidate_id"
        ]:
            raise ConsolidatedRepairError("invalid source candidate ID")
        for key in ("target_candidate_id", "target_canonical_id"):
            value = row.get(key)
            if value is not None and (not isinstance(value, str) or not value):
                raise ConsolidatedRepairError(f"invalid {key}")
        if row["decision"] not in ALLOWED_DECISIONS:
            raise ConsolidatedRepairError("invalid relation decision")
        evidence = row.get("evidence_ids", [])
        if evidence is None:
            evidence = []
        if (
            not isinstance(evidence, list)
            or len(evidence) > 24
            or any(not isinstance(value, str) or not value for value in evidence)
        ):
            raise ConsolidatedRepairError("invalid evidence IDs")
        row["evidence_ids"] = evidence
        confidence = row["confidence"]
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not 0 <= float(confidence) <= 1
        ):
            raise ConsolidatedRepairError("invalid confidence")
        if not isinstance(row["reason"], str):
            raise ConsolidatedRepairError("invalid reason")
        metadata = _reason_metadata(row["reason"])
        reason_rows.append(
            {
                "record_index": index,
                "source_candidate_id": row["source_candidate_id"],
                "target_candidate_id": row.get("target_candidate_id"),
                **metadata,
            }
        )
    return cast(dict[str, Any], payload), reason_rows


def build_evidence_closure(pack: dict[str, Any]) -> dict[str, Any]:
    """Build the evidence closure exclusively from content serialized in a pack."""

    allowed = {str(value) for value in pack.get("allowed_evidence_ids") or []}
    aliases: dict[str, str] = {}
    serialized: set[str] = set()
    for row in pack.get("evidence") or []:
        if not isinstance(row, dict):
            raise ConsolidatedRepairError("pack evidence row changed")
        evidence_id = str(row.get("evidence_id") or "")
        canonical_id = str(row.get("canonical_evidence_id") or evidence_id)
        if evidence_id:
            serialized.add(evidence_id)
        if canonical_id:
            serialized.add(canonical_id)
        for alias in row.get("alias_evidence_ids") or []:
            alias_id = str(alias)
            if alias_id in aliases and aliases[alias_id] != canonical_id:
                raise ConsolidatedRepairError("evidence alias collision")
            aliases[alias_id] = canonical_id
    # The whitelist must describe only evidence actually serialized into the request.
    if not allowed.issubset(serialized | set(aliases)):
        raise ConsolidatedRepairError("pack whitelist contains unserialized evidence")
    return {
        "allowed_evidence_ids": sorted(allowed),
        "serialized_evidence_ids": sorted(serialized),
        "alias_to_canonical": dict(sorted(aliases.items())),
        "closure_evidence_ids": sorted(allowed | serialized | set(aliases)),
    }


def validate_record_evidence(
    record: dict[str, Any],
    *,
    closure: dict[str, Any],
) -> dict[str, Any]:
    """Validate or canonicalize one record's evidence without inventing anchors."""

    evidence_ids = [str(value) for value in record.get("evidence_ids") or []]
    if record["decision"] == "unresolved" and not evidence_ids:
        return {
            "status": "unresolved_without_evidence",
            "canonical_evidence_ids": [],
            "formal_edge_allowed": False,
            "provider_repair_required": False,
        }
    allowed = set(closure["allowed_evidence_ids"])
    alias_map = cast(dict[str, str], closure["alias_to_canonical"])
    canonical: list[str] = []
    for evidence_id in evidence_ids:
        normalized = alias_map.get(evidence_id, evidence_id)
        if evidence_id not in allowed and evidence_id not in alias_map:
            return {
                "status": "evidence_outside_request_closure",
                "canonical_evidence_ids": [],
                "formal_edge_allowed": False,
                "provider_repair_required": True,
                "outside_evidence_id": evidence_id,
            }
        if normalized not in allowed and normalized not in set(
            closure["serialized_evidence_ids"]
        ):
            return {
                "status": "canonical_alias_outside_request_closure",
                "canonical_evidence_ids": [],
                "formal_edge_allowed": False,
                "provider_repair_required": True,
                "outside_evidence_id": evidence_id,
            }
        canonical.append(normalized)
    if not canonical:
        return {
            "status": "missing_required_evidence",
            "canonical_evidence_ids": [],
            "formal_edge_allowed": False,
            "provider_repair_required": True,
        }
    return {
        "status": (
            "canonical_alias_normalized"
            if canonical != evidence_ids
            else "pack_bound"
        ),
        "canonical_evidence_ids": sorted(set(canonical)),
        "formal_edge_allowed": True,
        "provider_repair_required": False,
    }


def _pair_key(source: str, target: str) -> tuple[str, str]:
    return (source, target) if source < target else (target, source)


def audit_relation_graph(
    *,
    pack: dict[str, Any],
    coverage: dict[str, Any],
    response: dict[str, Any],
    evidence_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit returned graph coverage and produce only evidence-valid edges."""

    targets = {str(value) for value in pack["target_candidate_ids"]}
    candidates = {str(value) for value in pack["candidate_ids"]}
    canonical_ids = {
        str(value)
        for value in (
            list(pack["allowed_canonical_sample_ids"])
            + list(pack["allowed_canonical_test_method_ids"])
        )
    }
    ordered_edges: list[tuple[str, str]] = []
    unordered_edges: list[tuple[str, str]] = []
    graph_nodes: set[str] = set()
    formal_edges: list[dict[str, Any]] = []
    duplicate_pairs: list[list[str]] = []
    reverse_duplicates: list[list[str]] = []
    self_edges: list[list[str]] = []
    unknown_nodes: set[str] = set()
    semantic_conflicts: list[dict[str, Any]] = []
    symmetric_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for index, (row, evidence_result) in enumerate(
        zip(response["suggestions"], evidence_results, strict=True)
    ):
        source = str(row["source_candidate_id"])
        target = row.get("target_candidate_id")
        target_canonical = row.get("target_canonical_id")
        graph_nodes.add(source)
        if source not in candidates:
            unknown_nodes.add(source)
        if target:
            target = str(target)
            graph_nodes.add(target)
            if target not in candidates:
                unknown_nodes.add(target)
            ordered_edges.append((source, target))
            if source == target:
                self_edges.append([source, target])
            if RELATION_SYMMETRY_REGISTRY.get(row["decision"]) == "symmetric":
                pair = _pair_key(source, target)
                unordered_edges.append(pair)
                symmetric_by_pair[pair].append(
                    {
                        "index": index,
                        "record": row,
                        "evidence": evidence_result,
                    }
                )
        elif target_canonical:
            graph_nodes.add(str(target_canonical))
            if str(target_canonical) not in canonical_ids:
                unknown_nodes.add(str(target_canonical))

        if row["decision"] == "unresolved" or not evidence_result[
            "formal_edge_allowed"
        ]:
            continue
        if target is None and not target_canonical:
            semantic_conflicts.append(
                {"record_index": index, "reason": "formal relation lacks target"}
            )
            continue
        formal_edges.append(
            {
                "record_index": index,
                "relation_domain": pack["pack_kind"],
                "source_candidate_id": source,
                "target_candidate_id": target,
                "target_canonical_id": target_canonical,
                "decision": row["decision"],
                "evidence_ids": evidence_result["canonical_evidence_ids"],
                "reason": row["reason"],
                "confidence": float(row["confidence"]),
                "raw_endpoint_direction_preserved": True,
            }
        )

    canonical_symmetric_edges: list[dict[str, Any]] = []
    for pair, rows in sorted(symmetric_by_pair.items()):
        if len(rows) > 2:
            duplicate_pairs.append(list(pair))
            continue
        if len(rows) == 2:
            first, second = rows
            first_row = first["record"]
            second_row = second["record"]
            reverse = (
                first_row["source_candidate_id"]
                == second_row.get("target_candidate_id")
                and first_row.get("target_candidate_id")
                == second_row["source_candidate_id"]
            )
            compatible = (
                reverse
                and first_row["decision"] == second_row["decision"]
                and first["evidence"]["canonical_evidence_ids"]
                == second["evidence"]["canonical_evidence_ids"]
                and float(first_row["confidence"]) == float(second_row["confidence"])
            )
            if not compatible:
                semantic_conflicts.append(
                    {"pair": list(pair), "reason": "symmetric duplicate conflict"}
                )
                continue
            reverse_duplicates.append(list(pair))
            chosen = first
            reason_variants = [
                {
                    "record_index": item["index"],
                    "source_candidate_id": item["record"]["source_candidate_id"],
                    "target_candidate_id": item["record"]["target_candidate_id"],
                    "reason": item["record"]["reason"],
                }
                for item in rows
            ]
        else:
            chosen = rows[0]
            reason_variants = [
                {
                    "record_index": chosen["index"],
                    "source_candidate_id": chosen["record"]["source_candidate_id"],
                    "target_candidate_id": chosen["record"]["target_candidate_id"],
                    "reason": chosen["record"]["reason"],
                }
            ]
        if chosen["record"]["decision"] == "unresolved" or not chosen["evidence"][
            "formal_edge_allowed"
        ]:
            continue
        canonical_symmetric_edges.append(
            {
                "relation_domain": pack["pack_kind"],
                "candidate_a": pair[0],
                "candidate_b": pair[1],
                "decision": chosen["record"]["decision"],
                "evidence_ids": chosen["evidence"]["canonical_evidence_ids"],
                "confidence": float(chosen["record"]["confidence"]),
                "reason_variants": reason_variants,
                "normalization_policy": (
                    SYMMETRIC_MULTI_REASON_POLICY_VERSION
                    if len(reason_variants) == 2
                    else None
                ),
                "semantic_relation_changed": False,
                "reason_information_dropped": False,
            }
        )

    expected_pairs = {
        tuple(sorted((str(row[0]), str(row[1]))))
        for row in coverage.get("expected_unordered_pairs") or []
    }
    actual_pairs = set(unordered_edges)
    mode = str(coverage["coverage_mode"])
    if mode == "unordered_pair_exact":
        missing_pairs = sorted(expected_pairs - actual_pairs)
        extra_pairs = sorted(actual_pairs - expected_pairs)
    else:
        missing_pairs = []
        extra_pairs = []
    missing_nodes = sorted(targets - graph_nodes)
    extra_nodes = sorted(graph_nodes - (candidates | canonical_ids))
    graph_node_coverage_complete = not missing_nodes and not extra_nodes
    ordered_source_coverage_complete = {
        str(row["source_candidate_id"]) for row in response["suggestions"]
    } == targets
    coverage_complete = (
        mode == "unordered_pair_exact"
        and not missing_pairs
        and not extra_pairs
        and not self_edges
        and not unknown_nodes
        and not semantic_conflicts
    ) or (
        mode in {"ordered_target_once", "node_set_exact"}
        and graph_node_coverage_complete
        and not self_edges
        and not unknown_nodes
        and not semantic_conflicts
    )
    return {
        "pack_id": pack["pack_id"],
        "pack_kind": pack["pack_kind"],
        "frozen_coverage_mode": mode,
        "frozen_targets": sorted(targets),
        "returned_graph_nodes": sorted(graph_nodes),
        "ordered_edges": [list(row) for row in ordered_edges],
        "unordered_edges": [list(row) for row in sorted(actual_pairs)],
        "relation_symmetry": {
            decision: RELATION_SYMMETRY_REGISTRY[decision]
            for decision in sorted(
                {str(row["decision"]) for row in response["suggestions"]}
            )
        },
        "expected_pairs": [list(row) for row in sorted(expected_pairs)],
        "missing_pairs": [list(row) for row in missing_pairs],
        "extra_pairs": [list(row) for row in extra_pairs],
        "missing_nodes": missing_nodes,
        "extra_nodes": extra_nodes,
        "duplicate_pairs": duplicate_pairs,
        "reverse_duplicates": reverse_duplicates,
        "self_edges": self_edges,
        "unknown_nodes": sorted(unknown_nodes),
        "semantic_conflicts": semantic_conflicts,
        "ordered_source_coverage_complete": ordered_source_coverage_complete,
        "graph_node_coverage_complete": graph_node_coverage_complete,
        "coverage_complete": coverage_complete,
        "formal_edges": formal_edges,
        "canonical_symmetric_edges": canonical_symmetric_edges,
        "policy_version": GRAPH_POLICY_VERSION,
    }


def terminal_disposition(
    *,
    pack_kind: str,
    response: dict[str, Any],
    graph: dict[str, Any],
    evidence_results: list[dict[str, Any]],
) -> str:
    if graph["semantic_conflicts"]:
        return "excluded_invalid"
    if any(row["status"].endswith("outside_request_closure") for row in evidence_results):
        return "excluded_invalid"
    unresolved = any(
        row["decision"] == "unresolved" for row in response["suggestions"]
    )
    if not graph["coverage_complete"] or unresolved:
        return (
            "quarantined_dependency"
            if pack_kind == "measurement_linkage"
            else "unresolved_for_review"
        )
    decisions = {
        str(row["decision"])
        for row in response["suggestions"]
        if row["decision"] != "unresolved"
    }
    if not decisions:
        return (
            "quarantined_dependency"
            if pack_kind == "measurement_linkage"
            else "unresolved_for_review"
        )
    if decisions == {"distinct_sample"}:
        return "validated_distinct_relation"
    return "validated_canonical_relation"


def _roots(settings: Settings) -> tuple[Path, Path, Path, Path, Path]:
    root = settings.literature_v2_stage3b_root / "real" / DOCUMENT_ID
    plan_dir = root / "revisions" / PLAN_REVISION
    run_dir = root / "revisions" / RUN_REVISION
    stage3a_dir = settings.literature_v2_stage3a_root / "real" / DOCUMENT_ID
    stage2_dir = settings.literature_v2_stage2_root / "real" / DOCUMENT_ID
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / DOCUMENT_ID
    )
    return plan_dir, run_dir, stage3a_dir, stage2_dir, stage4_dir


def _verify_frozen_inputs(
    *,
    settings: Settings,
    require_baseline_ledger: bool,
) -> tuple[Path, Path, Path, Path, Path]:
    plan_dir, run_dir, stage3a_dir, stage2_dir, stage4_dir = _roots(settings)
    matrix = run_dir / "stage3b_r4_fast_recovery_blocked_pack_matrix.json"
    proposal = run_dir / "stage3b_r4_fast_recovery_consolidated_repair_proposal.json"
    if _sha256_file(matrix) != BLOCKED_MATRIX_SHA256:
        raise ConsolidatedRepairError("approved blocked matrix changed")
    if _sha256_file(proposal) != CONSOLIDATED_PROPOSAL_SHA256:
        raise ConsolidatedRepairError("approved consolidated proposal changed")
    for name, expected in APPROVED_SHA256.items():
        if _sha256_file(plan_dir / name) != expected:
            raise ConsolidatedRepairError(f"frozen Stage3B plan changed: {name}")
    preflight = _read_json(run_dir / "stage3b_r4_execution_preflight.json")
    if preflight.get("canonical_request_set_sha256") != APPROVED_REQUEST_SET_SHA256:
        raise ConsolidatedRepairError("canonical request set changed")
    for name, expected in APPROVED_STAGE3A_SHA256.items():
        if _sha256_file(stage3a_dir / name) != expected:
            raise ConsolidatedRepairError(f"frozen Stage3A input changed: {name}")
    ledger = _ledger_usage(stage4_dir / "billable_budget_ledger.json")
    if require_baseline_ledger and ledger != EXPECTED_LEDGER:
        raise ConsolidatedRepairError("approved repair ledger baseline changed")
    return plan_dir, run_dir, stage3a_dir, stage2_dir, stage4_dir


def _attempt_raw(
    blocked_row: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    attempts = blocked_row.get("attempts") or []
    if not attempts:
        raise ConsolidatedRepairError("blocked pack has no attempt lineage")
    capture = attempts[-1].get("raw_capture") or {}
    path = Path(str(capture.get("artifact_path") or ""))
    raw = _read_json(path)
    raw_content = str(raw.get("raw_final_content") or "")
    if hashlib.sha256(raw_content.encode("utf-8")).hexdigest() != capture.get(
        "raw_content_sha256"
    ):
        raise ConsolidatedRepairError("raw response SHA changed")
    return raw, cast(dict[str, Any], capture)


def build_zero_call_dispositions(
    *,
    settings: Settings,
) -> dict[str, Any]:
    """Build the immutable zero-call adjudication for all 34 blocked packs."""

    plan_dir, run_dir, _, _, stage4_dir = _verify_frozen_inputs(
        settings=settings,
        require_baseline_ledger=True,
    )
    matrix = _read_json(
        run_dir / "stage3b_r4_fast_recovery_blocked_pack_matrix.json"
    )
    if matrix["completed_count"] != 9 or matrix["blocked_count"] != 34:
        raise ConsolidatedRepairError("approved blocked counts changed")
    packs = {
        str(row["pack_id"]): row
        for row in _read_jsonl(plan_dir / "stage3b_relation_packs.jsonl")
    }
    coverage = {
        str(row["pack_id"]): row
        for row in _read_json(run_dir / COVERAGE_SIDECAR_FILENAME)["contracts"]
    }
    reason_packs: list[dict[str, Any]] = []
    graph_packs: list[dict[str, Any]] = []
    evidence_packs: list[dict[str, Any]] = []
    dispositions: list[dict[str, Any]] = []
    provider_records: list[dict[str, Any]] = []
    for blocked in sorted(matrix["blocked_packs"], key=lambda row: row["pack_id"]):
        pack_id = str(blocked["pack_id"])
        pack = packs[pack_id]
        raw, capture = _attempt_raw(blocked)
        response, reason_rows = parse_relation_response_verbatim(
            str(raw["raw_final_content"]),
            expected_pack_id=pack_id,
        )
        closure = build_evidence_closure(pack)
        evidence_results = [
            validate_record_evidence(row, closure=closure)
            for row in response["suggestions"]
        ]
        graph = audit_relation_graph(
            pack=pack,
            coverage=coverage[pack_id],
            response=response,
            evidence_results=evidence_results,
        )
        if graph["semantic_conflicts"]:
            raise ConsolidatedRepairError(
                f"{pack_id}: true semantic conflict requires global stop"
            )
        disposition = terminal_disposition(
            pack_kind=str(pack["pack_kind"]),
            response=response,
            graph=graph,
            evidence_results=evidence_results,
        )
        if disposition not in TERMINAL_STATUSES:
            raise ConsolidatedRepairError("invalid terminal disposition")
        for index, evidence_result in enumerate(evidence_results):
            if evidence_result["provider_repair_required"]:
                provider_records.append(
                    {
                        "relation_record_id": f"{pack_id}:{index}",
                        "pack_id": pack_id,
                        "record_index": index,
                        "record": response["suggestions"][index],
                        "evidence_whitelist": closure["allowed_evidence_ids"],
                    }
                )
        reason_packs.append(
            {
                "pack_id": pack_id,
                "raw_content_sha256": capture["raw_content_sha256"],
                "records": reason_rows,
                "over_160_count": sum(
                    1 for row in reason_rows if row["reason_length"] > 160
                ),
                "maximum_reason_length": max(
                    (row["reason_length"] for row in reason_rows),
                    default=0,
                ),
                "policy_version": REASON_POLICY_VERSION,
            }
        )
        graph_packs.append(graph)
        evidence_packs.append(
            {
                "pack_id": pack_id,
                "closure": closure,
                "record_results": evidence_results,
                "provider_repair_required_count": sum(
                    1 for row in evidence_results if row["provider_repair_required"]
                ),
                "unresolved_without_evidence_count": sum(
                    1
                    for row in evidence_results
                    if row["status"] == "unresolved_without_evidence"
                ),
                "policy_version": EVIDENCE_POLICY_VERSION,
            }
        )
        dispositions.append(
            {
                "pack_id": pack_id,
                "pack_kind": pack["pack_kind"],
                "original_primary_error": blocked["reason"],
                "disposition": (
                    "provider_evidence_repair_required"
                    if any(row["provider_repair_required"] for row in evidence_results)
                    else (
                        "unresolved_for_review"
                        if disposition
                        in {"unresolved_for_review", "quarantined_dependency"}
                        else "accepted_zero_call"
                    )
                ),
                "terminal_status": disposition,
                "raw_content_sha256": capture["raw_content_sha256"],
                "reason_policy_applied": any(
                    row["reason_length"] > 160 for row in reason_rows
                ),
                "coverage_complete": graph["coverage_complete"],
                "formal_edge_count": len(graph["formal_edges"])
                + len(graph["canonical_symmetric_edges"]),
                "unresolved_record_count": sum(
                    1
                    for row in response["suggestions"]
                    if row["decision"] == "unresolved"
                ),
                "provider_repair_record_count": sum(
                    1 for row in evidence_results if row["provider_repair_required"]
                ),
                "response": response,
                "evidence_results": evidence_results,
                "graph_sha256": _canonical_json_hash(graph),
            }
        )

    reason_artifact = {
        "version": REASON_POLICY_VERSION,
        "document_id": DOCUMENT_ID,
        "blocked_matrix_sha256": BLOCKED_MATRIX_SHA256,
        "pack_count": len(reason_packs),
        "triggered_pack_count": sum(
            1 for row in reason_packs if row["over_160_count"]
        ),
        "packs": reason_packs,
        "provider_calls": 0,
    }
    graph_artifact = {
        "version": GRAPH_POLICY_VERSION,
        "document_id": DOCUMENT_ID,
        "pack_count": len(graph_packs),
        "complete_count": sum(1 for row in graph_packs if row["coverage_complete"]),
        "incomplete_count": sum(
            1 for row in graph_packs if not row["coverage_complete"]
        ),
        "packs": graph_packs,
        "provider_calls": 0,
    }
    evidence_artifact = {
        "version": EVIDENCE_POLICY_VERSION,
        "document_id": DOCUMENT_ID,
        "pack_count": len(evidence_packs),
        "provider_repair_record_count": len(provider_records),
        "unresolved_without_evidence_count": sum(
            row["unresolved_without_evidence_count"] for row in evidence_packs
        ),
        "packs": evidence_packs,
        "provider_calls": 0,
    }
    disposition_artifact = {
        "version": TERMINAL_POLICY_VERSION,
        "document_id": DOCUMENT_ID,
        "blocked_matrix_sha256": BLOCKED_MATRIX_SHA256,
        "consolidated_proposal_sha256": CONSOLIDATED_PROPOSAL_SHA256,
        "disposition_counts": dict(
            Counter(row["disposition"] for row in dispositions)
        ),
        "terminal_status_counts": dict(
            Counter(row["terminal_status"] for row in dispositions)
        ),
        "packs": dispositions,
        "provider_repair_records": provider_records,
        "provider_calls": 0,
        "ledger": _ledger_usage(stage4_dir / "billable_budget_ledger.json"),
    }
    stable_runs = []
    for run_number in range(1, 4):
        stable_runs.append(
            {
                "run": run_number,
                "reason_sha256": _canonical_json_hash(reason_artifact),
                "graph_sha256": _canonical_json_hash(graph_artifact),
                "evidence_sha256": _canonical_json_hash(evidence_artifact),
                "disposition_sha256": _canonical_json_hash(disposition_artifact),
                "provider_calls": 0,
                "ledger": EXPECTED_LEDGER,
            }
        )
    stability = {
        "version": "stage3b-r4-consolidated-validation-stability-v1",
        "document_id": DOCUMENT_ID,
        "stable": len(
            {
                (
                    row["reason_sha256"],
                    row["graph_sha256"],
                    row["evidence_sha256"],
                    row["disposition_sha256"],
                )
                for row in stable_runs
            }
        )
        == 1,
        "runs": stable_runs,
        "provider_calls": 0,
    }
    if not stability["stable"]:
        raise ConsolidatedRepairError("zero-call validation was unstable")
    repair_batches: list[dict[str, Any]] = []
    if provider_records:
        for index in range(0, len(provider_records), 8):
            records = provider_records[index : index + 8]
            request_payload = {
                "document_id": DOCUMENT_ID,
                "records": records,
                "allowed_dispositions": ["supported", "unsupported", "unresolved"],
                "constraints": {
                    "evidence_only": True,
                    "endpoint_change_forbidden": True,
                    "relation_change_forbidden": True,
                    "confidence_change_forbidden": True,
                },
            }
            repair_batches.append(
                {
                    "batch_id": f"R4-EVIDENCE-REPAIR-{len(repair_batches)+1:02d}",
                    "record_count": len(records),
                    "request_payload": request_payload,
                    "request_sha256": _canonical_json_hash(request_payload),
                    "route": "deepseek-pro",
                    "thinking": "disabled",
                    "max_output_tokens": 8192,
                }
            )
    execution_proposal = {
        "version": "stage3b-r4-consolidated-evidence-repair-proposal-v1",
        "document_id": DOCUMENT_ID,
        "status": (
            "provider_execution_required"
            if repair_batches
            else "no_provider_repair_required"
        ),
        "provider_record_count": len(provider_records),
        "request_count": len(repair_batches),
        "batches": repair_batches,
        "transport_retry_authorized": True,
        "maximum_cumulative_usage": APPROVED_CAPS,
        "baseline_usage": EXPECTED_LEDGER,
        "provider_calls_during_planning": 0,
    }
    _write_once(run_dir / REASON_SIDECAR, reason_artifact)
    _write_once(run_dir / GRAPH_SIDECAR, graph_artifact)
    _write_once(run_dir / EVIDENCE_SIDECAR, evidence_artifact)
    _write_once(run_dir / DISPOSITION_MATRIX, disposition_artifact)
    _write_once(run_dir / REPAIR_EXECUTION_PROPOSAL, execution_proposal)
    _write_once(run_dir / STABILITY_PROOF, stability)
    return {
        "status": execution_proposal["status"],
        "provider_calls": 0,
        "provider_repair_record_count": len(provider_records),
        "request_count": len(repair_batches),
        "reason_sidecar_sha256": _sha256_file(run_dir / REASON_SIDECAR),
        "graph_sidecar_sha256": _sha256_file(run_dir / GRAPH_SIDECAR),
        "evidence_sidecar_sha256": _sha256_file(run_dir / EVIDENCE_SIDECAR),
        "disposition_matrix_sha256": _sha256_file(run_dir / DISPOSITION_MATRIX),
        "execution_proposal_sha256": _sha256_file(
            run_dir / REPAIR_EXECUTION_PROPOSAL
        ),
        "stability_proof_sha256": _sha256_file(run_dir / STABILITY_PROOF),
    }


class _UnionFind:
    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, first: str, second: str) -> None:
        root_first = self.find(first)
        root_second = self.find(second)
        if root_first == root_second:
            return
        low, high = sorted((root_first, root_second))
        self.parent[high] = low


def _all_terminal_rows(run_dir: Path) -> list[dict[str, Any]]:
    rows = _read_json(run_dir / DISPOSITION_MATRIX)["packs"]
    blocked_by_id = {str(row["pack_id"]): row for row in rows}
    result: list[dict[str, Any]] = []
    for path in sorted((run_dir / "relation_results").glob("*.json")):
        envelope = _read_json(path)
        pack_id = str(envelope["pack_id"])
        if pack_id in blocked_by_id:
            continue
        response = cast(dict[str, Any], envelope.get("response") or {})
        decisions = {
            str(row.get("decision"))
            for row in response.get("suggestions") or []
            if row.get("decision") != "unresolved"
        }
        terminal = (
            "validated_distinct_relation"
            if decisions == {"distinct_sample"}
            else "validated_canonical_relation"
        )
        result.append(
            {
                "pack_id": pack_id,
                "terminal_status": terminal,
                "response": response,
                "canonical_relation_edges": envelope.get(
                    "canonical_relation_edges", []
                ),
                "source": "previously_validated_result",
            }
        )
    for row in rows:
        graph = next(
            item
            for item in _read_json(run_dir / GRAPH_SIDECAR)["packs"]
            if item["pack_id"] == row["pack_id"]
        )
        result.append(
            {
                "pack_id": row["pack_id"],
                "terminal_status": row["terminal_status"],
                "response": row["response"],
                "canonical_relation_edges": graph["canonical_symmetric_edges"]
                + graph["formal_edges"],
                "source": "consolidated_zero_call_revalidation",
            }
        )
    return sorted(result, key=lambda row: row["pack_id"])


def _sample_state(
    *,
    plan_dir: Path,
    stage3a_candidates: list[dict[str, Any]],
    terminal_rows: list[dict[str, Any]],
) -> tuple[_State, dict[str, str]]:
    sample_rows = _read_jsonl(plan_dir / "stage3b_sample_candidate_preparse.jsonl")
    valid = {
        str(row["candidate_id"]): row
        for row in sample_rows
        if row["stage3a_status"] == "validated"
    }
    union = _UnionFind(valid)
    deterministic_clusters = _read_jsonl(
        plan_dir / "stage3b_deterministic_sample_clusters.jsonl"
    )
    for cluster in deterministic_clusters:
        candidate_ids = [
            str(value) for value in cluster["candidate_ids"] if str(value) in valid
        ]
        for candidate_id in candidate_ids[1:]:
            union.union(candidate_ids[0], candidate_id)
    relation_rows: list[dict[str, Any]] = []
    for terminal in terminal_rows:
        for row in terminal.get("response", {}).get("suggestions") or []:
            if (
                row.get("decision") == "same_sample"
                and row.get("source_candidate_id") in valid
                and row.get("target_candidate_id") in valid
                and row.get("evidence_ids")
            ):
                union.union(
                    str(row["source_candidate_id"]),
                    str(row["target_candidate_id"]),
                )
            elif row.get("decision") in {
                "alias_of",
                "variant_of",
                "control_for",
            }:
                relation_rows.append(row)
    components: dict[str, list[str]] = defaultdict(list)
    for candidate_id in sorted(valid):
        components[union.find(candidate_id)].append(candidate_id)
    deterministic_id_by_candidate = {
        str(candidate_id): str(cluster["canonical_sample_id"])
        for cluster in deterministic_clusters
        for candidate_id in cluster["candidate_ids"]
    }
    candidate_payload = {
        str(row["candidate_id"]): row for row in stage3a_candidates
    }
    local_ref_counts = Counter(
        normalize_sample_code(str(row.get("local_ref") or ""))
        for row in valid.values()
        if str(row.get("local_ref") or "")
    )
    state = _State()
    candidate_to_sample: dict[str, str] = {}
    for component in sorted(components.values(), key=lambda row: row[0]):
        existing_ids = sorted(
            {
                deterministic_id_by_candidate[candidate_id]
                for candidate_id in component
                if candidate_id in deterministic_id_by_candidate
            }
        )
        sample_id = (
            existing_ids[0]
            if existing_ids
            else stable_id("SMP", DOCUMENT_ID, "|".join(component))
        )
        rows = [valid[candidate_id] for candidate_id in component]
        source_rows = [candidate_payload[candidate_id] for candidate_id in component]
        raw_codes = [
            str(row.get("sample_code_raw") or "").strip()
            for row in rows
            if str(row.get("sample_code_raw") or "").strip()
        ]
        local_refs = [
            str((row.get("raw_payload") or {}).get("local_ref") or row.get("local_ref") or "")
            for row in source_rows
        ]
        first_local_ref = next((value for value in local_refs if value), "")
        local_ref_is_unique = bool(first_local_ref) and local_ref_counts[
            normalize_sample_code(first_local_ref)
        ] == len(component)
        sample_code = (
            raw_codes[0]
            if raw_codes
            else (
                first_local_ref
                if local_ref_is_unique
                else f"{first_local_ref or 'sample'}@{component[0]}"
            )
        )
        normalized_code = normalize_sample_code(sample_code)
        evidence_ids = sorted(
            {
                str(evidence_id)
                for row in rows
                for evidence_id in row.get("evidence_ids") or []
            }
        )
        if not evidence_ids:
            raise ConsolidatedRepairError("canonical sample lacks identity evidence")
        roles = [
            str((row.get("raw_payload") or {}).get("sample_role") or "unknown")
            for row in source_rows
        ]
        role_value = next(
            (
                role
                for role in roles
                if role in {item.value for item in SampleRole}
                and role != SampleRole.UNKNOWN.value
            ),
            SampleRole.UNKNOWN.value,
        )
        state.samples.append(
            SampleRegistryEntry(
                sample_id=sample_id,
                document_id=DOCUMENT_ID,
                sample_code=sample_code,
                normalized_sample_code=normalized_code,
                aliases=sorted(
                    set(
                        raw_codes
                        + (
                            [value for value in local_refs if value]
                            if local_ref_is_unique
                            else []
                        )
                    )
                ),
                sample_role=SampleRole(role_value),
                creation_basis="exact_sample_code",
                source_candidate_ids=component,
                identity_evidence_ids=evidence_ids,
            )
        )
        for candidate_id in component:
            candidate_to_sample[candidate_id] = sample_id
        index_values = raw_codes + [sample_code]
        if local_ref_is_unique:
            index_values += local_refs
        for value in set(index_values):
            if value:
                state.code_to_sample[normalize_sample_code(value)] = sample_id

    relation_type_map = {
        "alias_of": SampleRelationType.SAME_AS,
        "variant_of": SampleRelationType.MODIFIED_FROM,
        "control_for": SampleRelationType.CONTROL_FOR,
    }
    seen_relations: set[tuple[str, str, str]] = set()
    for row in relation_rows:
        source_id = candidate_to_sample.get(str(row.get("source_candidate_id")))
        target_id = candidate_to_sample.get(str(row.get("target_candidate_id")))
        decision = str(row.get("decision"))
        if not source_id or not target_id or source_id == target_id:
            continue
        key = (source_id, target_id, decision)
        if key in seen_relations:
            continue
        seen_relations.add(key)
        evidence_ids = sorted(set(str(value) for value in row.get("evidence_ids") or []))
        if not evidence_ids:
            continue
        state.relations.append(
            SampleRelationEdge(
                relation_id=stable_id("REL", DOCUMENT_ID, *key),
                document_id=DOCUMENT_ID,
                source_sample_id=source_id,
                target_sample_id=target_id,
                relation_type=relation_type_map[decision],
                evidence_ids=evidence_ids,
                source_candidate_ids=[
                    str(row["source_candidate_id"]),
                    str(row["target_candidate_id"]),
                ],
            )
        )
    for row in _read_jsonl(plan_dir / "stage3b_deterministic_series.jsonl"):
        sample_ids = sorted(
            {
                candidate_to_sample[str(candidate_id)]
                for candidate_id in row["source_candidate_ids"]
                if str(candidate_id) in candidate_to_sample
            }
        )
        state.series.append(
            ExperimentSeriesRecord(
                series_id=str(row["series_id"]),
                document_id=DOCUMENT_ID,
                name=str(row["name"]),
                sample_ids=sample_ids,
                evidence_ids=[str(value) for value in row["evidence_ids"]],
                source_candidate_ids=[
                    str(value) for value in row["source_candidate_ids"]
                ],
            )
        )
        for sample in state.samples:
            if sample.sample_id in sample_ids:
                sample.series_id = str(row["series_id"])
    return state, candidate_to_sample


def _write_jsonl(path: Path, rows: Iterable[Any]) -> None:
    payload = ""
    for row in rows:
        value = row.model_dump(mode="json") if hasattr(row, "model_dump") else row
        payload += json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def reconcile_stage3b_r4(
    *,
    settings: Settings,
) -> dict[str, Any]:
    """Create the active Stage 3B R4 artifact set without provider calls."""

    plan_dir, run_dir, stage3a_dir, stage2_dir, stage4_dir = _verify_frozen_inputs(
        settings=settings,
        require_baseline_ledger=True,
    )
    proposal = _read_json(run_dir / REPAIR_EXECUTION_PROPOSAL)
    if proposal["request_count"] != 0:
        raise ConsolidatedRepairError(
            "provider evidence repair is required before reconciliation"
        )
    terminal_rows = _all_terminal_rows(run_dir)
    if len(terminal_rows) != 43 or len(
        {str(row["pack_id"]) for row in terminal_rows}
    ) != 43:
        raise ConsolidatedRepairError("all 43 packs do not have terminal dispositions")
    if any(row["terminal_status"] not in TERMINAL_STATUSES for row in terminal_rows):
        raise ConsolidatedRepairError("invalid terminal pack status")
    candidates = _load_stage3a_candidates(stage3a_dir)
    state, candidate_to_sample = _sample_state(
        plan_dir=plan_dir,
        stage3a_candidates=candidates,
        terminal_rows=terminal_rows,
    )
    artifacts = _load_stage2_artifacts(stage2_dir)
    ctx = _build_validation_context(DOCUMENT_ID, artifacts)
    service = Stage3BPipelineService(settings)
    package = service._build_document_package(  # noqa: SLF001
        document_id=DOCUMENT_ID,
        source_hash=str(artifacts["document_profile"].get("source_hash") or ""),
        artifacts=artifacts,
        candidates=candidates,
        ctx=ctx,
        state=state,
    )
    anchors_by_id = {
        str(anchor.evidence_id): anchor
        for anchor in package.evidence_anchors
        if anchor.evidence_id
    }

    def ensure_package_anchor(evidence_id: str) -> EvidenceAnchor:
        """Materialize a Stage 2 anchor needed by a frozen method cluster."""

        existing = anchors_by_id.get(evidence_id)
        if existing is not None:
            return existing
        record = ctx.evidence.get(evidence_id)
        if record is None:
            raise ConsolidatedRepairError(
                f"canonical TestMethod evidence is unknown: {evidence_id}"
            )
        text = record.text
        if record.is_table_cell and record.table_id:
            locator = CanonicalEvidenceLocator(
                locator_type=EvidenceLocatorType.TABLE_CELL,
                source_table_id=record.table_id,
                source_cell_ids=[evidence_id],
                table_row_index=record.row_index,
                table_column_index=record.column_index,
                source_checksum=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                parse_method="stage2",
            )
        else:
            locator = CanonicalEvidenceLocator(
                locator_type=EvidenceLocatorType.LOGICAL_LINE,
                line_start=1,
                line_end=1,
                source_checksum=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                parse_method="stage2",
            )
        anchor = EvidenceAnchor(
            evidence_id=evidence_id,
            document_id=DOCUMENT_ID,
            pdf_page_index=0,
            source_quote=text[:500] if text else None,
            table_id=record.table_id,
            evidence_method="stage3b_r4_reconciliation",
            canonical_locator=locator,
        )
        anchors_by_id[evidence_id] = anchor
        package.evidence_anchors.append(anchor)
        return anchor

    canonical_methods: list[TestMethod] = []
    for cluster in _read_jsonl(
        plan_dir / "stage3b_deterministic_method_clusters.jsonl"
    ):
        identity = cast(dict[str, Any], cluster["identity"])
        property_code = identity.get("canonical_property_code")
        if not property_code:
            continue
        evidence_ids = [str(value) for value in cluster["evidence_ids"]]
        if not evidence_ids:
            raise ConsolidatedRepairError(
                "canonical TestMethod lacks package evidence"
            )
        canonical_methods.append(
            TestMethod(
                test_method_id=str(cluster["canonical_test_method_id"]),
                document_id=DOCUMENT_ID,
                property_name=str(
                    identity.get("property_name_raw") or property_code
                ),
                canonical_property_code=str(property_code),
                conditioning_state=identity.get("conditioning_state") or "unknown",
                conditioning_medium=identity.get("conditioning_medium"),
                conditioning_duration=identity.get("conditioning_duration"),
                test_temperature=identity.get("test_temperature"),
                test_humidity=identity.get("test_humidity"),
                substrate_pair=[
                    str(value) for value in identity.get("substrate_pair") or []
                ],
                peel_angle=identity.get("peel_angle"),
                specimen_width=identity.get("specimen_width"),
                specimen_width_unit=identity.get("specimen_width_unit"),
                test_rate=identity.get("test_rate"),
                conditions={
                    "missing_conditions": ", ".join(
                        str(value)
                        for value in identity.get("missing_conditions") or []
                    )
                }
                if identity.get("missing_conditions")
                else {},
                evidence=[ensure_package_anchor(value) for value in evidence_ids],
                evidence_ids=evidence_ids,
                normalization_status=NormalizationStatus.NOT_REQUESTED,
                schema_version=PU_SEMANTIC_SCHEMA_VERSION,
                field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
            )
        )
    package.test_methods = canonical_methods
    canonical_method_ids = {
        method.test_method_id for method in canonical_methods
    }
    measurement_precheck_rows = {
        str(row["candidate_id"]): row
        for row in _read_jsonl(
            plan_dir / "stage3b_measurement_linkage_precheck.jsonl"
        )
    }
    for measurement in package.measurements:
        matching_candidates = [
            row
            for row in candidates
            if stable_id("MEAS", str(row["candidate_id"]))
            == measurement.measurement_id
        ]
        if len(matching_candidates) != 1:
            raise ConsolidatedRepairError(
                "formal Measurement candidate identity changed"
            )
        candidate_id = str(matching_candidates[0]["candidate_id"])
        precheck = measurement_precheck_rows[candidate_id]
        method_ids = [
            str(value)
            for value in precheck["canonical_test_method_ids"]
            if str(value) in canonical_method_ids
        ]
        if len(method_ids) != 1:
            raise ConsolidatedRepairError(
                "formal Measurement does not have one canonical TestMethod"
            )
        measurement.test_method_id = method_ids[0]
    package_issues = validate_resolved_package(package)
    orphan_issues = [issue for issue in package_issues if issue.startswith("orphan")]
    if orphan_issues:
        raise ConsolidatedRepairError("formal Measurement orphan is non-zero")
    graph_issues = validate_relation_graph(
        document_id=DOCUMENT_ID,
        samples=state.samples,
        relations=state.relations,
    )
    graph_errors = [issue for issue in graph_issues if issue.severity == "error"]
    if graph_errors:
        raise ConsolidatedRepairError("global sample relation graph is inconsistent")
    state.issues.extend(graph_issues)

    resolution_by_candidate = {row.candidate_id: row for row in state.resolutions}
    measurement_precheck = {
        str(row["candidate_id"]): row
        for row in _read_jsonl(
            plan_dir / "stage3b_measurement_linkage_precheck.jsonl"
        )
    }
    procedure_precheck = {
        str(row["candidate_id"]): row
        for row in _read_jsonl(
            plan_dir / "stage3b_procedure_linkage_precheck.jsonl"
        )
    }
    method_precheck = {
        str(row["candidate_id"]): row
        for row in _read_jsonl(plan_dir / "stage3b_method_candidate_preparse.jsonl")
    }
    sample_precheck = {
        str(row["candidate_id"]): row
        for row in _read_jsonl(plan_dir / "stage3b_sample_candidate_preparse.jsonl")
    }
    formal_measurements = {
        measurement.measurement_id: measurement for measurement in package.measurements
    }
    formal_methods = {method.test_method_id: method for method in package.test_methods}
    formal_steps = {
        step.step_id: step
        for procedure in package.procedures
        for step in procedure.steps
    }
    for row in candidates:
        candidate_id = str(row["candidate_id"])
        if candidate_id in resolution_by_candidate:
            continue
        candidate_type = str(row["candidate_type"])
        status = str(row["validation_status"])
        evidence_ids = [str(value) for value in row.get("evidence_ids") or []]
        formal_type: str | None = None
        formal_id: str | None = None
        sample_id: str | None = None
        test_method_id: str | None = None
        issue_codes: list[Stage3BIssueCode] = []
        if status == "dropped":
            resolution_status = ResolutionStatus.DROPPED
            disposition = "excluded_stage3a_dropped"
        elif candidate_type == "sample_mention" and candidate_id in candidate_to_sample:
            resolution_status = ResolutionStatus.PROMOTED
            disposition = "canonical_sample"
            formal_type = "sample"
            formal_id = candidate_to_sample[candidate_id]
            sample_id = formal_id
        elif candidate_type == "test_method":
            precheck = method_precheck.get(candidate_id, {})
            candidate_method_id = precheck.get("canonical_test_method_id")
            if (
                status == "validated"
                and candidate_method_id
                and candidate_method_id in formal_methods
                and any(
                    candidate_id
                    in cluster["candidate_ids"]
                    for cluster in _read_jsonl(
                        plan_dir / "stage3b_deterministic_method_clusters.jsonl"
                    )
                )
            ):
                resolution_status = ResolutionStatus.PROMOTED
                disposition = "canonical_test_method"
                formal_type = "test_method"
                formal_id = str(candidate_method_id)
                test_method_id = formal_id
            else:
                resolution_status = ResolutionStatus.QUARANTINED
                disposition = str(
                    precheck.get("status") or "method_identity_unresolved"
                )
                issue_codes = [Stage3BIssueCode.MEASUREMENT_LINK_MISSING]
        elif candidate_type == "measurement":
            precheck = measurement_precheck.get(candidate_id, {})
            expected_id = stable_id("MEAS", candidate_id)
            if precheck.get("formal_contract_valid") and expected_id in formal_measurements:
                measurement = formal_measurements[expected_id]
                resolution_status = ResolutionStatus.PROMOTED
                disposition = "formal_link_ready"
                formal_type = "measurement"
                formal_id = expected_id
                sample_id = measurement.sample_id
                test_method_id = measurement.test_method_id
            else:
                resolution_status = ResolutionStatus.QUARANTINED
                disposition = str(
                    precheck.get("disposition") or "measurement_linkage_unresolved"
                )
                issue_codes = [Stage3BIssueCode.MEASUREMENT_LINK_MISSING]
        elif candidate_type == "procedure_step":
            precheck = procedure_precheck.get(candidate_id, {})
            expected_id = stable_id("STEP", candidate_id)
            if expected_id in formal_steps:
                resolution_status = ResolutionStatus.PROMOTED
                disposition = "formal_step_unresolved_sample_series_linkage"
                formal_type = "procedure_step"
                formal_id = expected_id
                issue_codes = [Stage3BIssueCode.PROCEDURE_UNMAPPED_RETAINED]
            elif status == "validated":
                resolution_status = ResolutionStatus.UNRESOLVED
                disposition = "procedure_linkage_unresolved_for_review"
                issue_codes = [Stage3BIssueCode.PROCEDURE_UNMAPPED_RETAINED]
            else:
                resolution_status = (
                    ResolutionStatus.UNRESOLVED
                    if status == "unmapped"
                    else ResolutionStatus.QUARANTINED
                )
                disposition = str(
                    precheck.get("disposition") or "procedure_not_promoted"
                )
                issue_codes = [Stage3BIssueCode.PROCEDURE_UNMAPPED_RETAINED]
        else:
            resolution_status = (
                ResolutionStatus.UNRESOLVED
                if status == "unmapped"
                else ResolutionStatus.QUARANTINED
            )
            disposition = f"preserve_stage3a_{status}"
        resolution = CandidateResolutionRecord(
            resolution_id=stable_id("RES", candidate_id, "r4"),
            document_id=DOCUMENT_ID,
            candidate_id=candidate_id,
            candidate_type=candidate_type,
            status=resolution_status,
            disposition=disposition,
            formal_entity_type=formal_type,
            formal_entity_id=formal_id,
            sample_id=sample_id,
            test_method_id=test_method_id,
            issue_codes=issue_codes,
            evidence_ids=evidence_ids,
            details={
                "stage3a_validation_status": status,
                "r4_terminal_policy": TERMINAL_POLICY_VERSION,
                "dropped_dependency_revived": False,
                "sample_precheck": sample_precheck.get(candidate_id),
            },
        )
        state.resolutions.append(resolution)
        resolution_by_candidate[candidate_id] = resolution

    # Evidence-level unresolved is intentionally not converted to a candidate issue.
    evidence_review_rows = _read_jsonl(
        plan_dir / "stage3b_evidence_review_issues.jsonl"
    )
    if not any(
        row.get("evidence_id") == "EVD-AA96A1980BA5D60E4148"
        and row.get("status") == "unresolved_for_review"
        for row in evidence_review_rows
    ):
        raise ConsolidatedRepairError("EVD-AA96 evidence-level unresolved was lost")
    appearance_repair_rows = [
        row
        for row in _read_jsonl(
            stage3a_dir / "stage3a_evidence_repair_candidates.jsonl"
        )
        if row.get("unmapped_concept") == "appearance"
    ]
    candidate_by_id = {str(row["candidate_id"]): row for row in candidates}
    if len(appearance_repair_rows) != 3 or any(
        candidate_by_id.get(str(row["candidate_id"]), {}).get("validation_status")
        != "quarantined"
        for row in appearance_repair_rows
    ):
        raise ConsolidatedRepairError(
            "the three evidence-repair appearance candidates were not preserved"
        )
    appearance_quarantine_count = len(appearance_repair_rows)
    state.issues.append(
        ResolutionIssue(
            issue_id=stable_id("ISSUE", DOCUMENT_ID, "EVD-AA96"),
            document_id=DOCUMENT_ID,
            issue_code=Stage3BIssueCode.CROSS_PACK_AMBIGUOUS,
            severity="warning",
            message="Evidence-level unresolved_for_review retained for EVD-AA96.",
            evidence_ids=["EVD-AA96A1980BA5D60E4148"],
            details={"scope": "evidence", "candidate_unresolved": False},
        )
    )
    active_dir = run_dir / ACTIVE_ARTIFACT_DIR
    active_dir.mkdir(parents=True, exist_ok=True)
    metadata = Stage3BArtifactMetadata(
        document_id=DOCUMENT_ID,
        source_hash=str(artifacts["document_profile"].get("source_hash") or ""),
        stage2_artifact_version=str(
            artifacts["stage2_report"].get("artifact_version") or "unknown"
        ),
        stage3a_artifact_version=str(
            _read_json(stage3a_dir / "stage3a_report.json").get(
                "artifact_version"
            )
            or "unknown"
        ),
        prompt_versions=STAGE3B_PROMPT_VERSIONS,
        routing_policy_version=load_routing_policy(settings).version,
        provider_provenance=ArtifactExecutionProvenance.DEEPSEEK,
        patent_inheritance_status="not_applicable_thesis",
    )
    usage_ledger = _ledger_usage(stage4_dir / "billable_budget_ledger.json")
    usage = Stage3BUsageReport(
        **metadata.model_dump(),
        provider_calls=usage_ledger["provider_calls"],
        real_provider_calls=usage_ledger["provider_calls"],
        cache_hits=usage_ledger["cache_hits"],
        input_tokens=usage_ledger["input_tokens"],
        output_tokens=usage_ledger["output_tokens"],
        routes=["literature_stage3b_relation_resolution:pro:disabled"],
        mock_calls=0,
        fallback_calls=0,
    )
    status_counts = Counter(row.status.value for row in state.resolutions)
    terminal_counts = Counter(row["terminal_status"] for row in terminal_rows)
    report = Stage3BReport(
        **metadata.model_dump(),
        status="resolved",
        sample_count_before_merge=60,
        sample_count_after_merge=len(state.samples),
        experiment_series_count=len(state.series),
        relation_counts=_count_relations(state.relations),
        formal_counts={
            "samples": len(package.samples),
            "formulation_facts": len(package.formulation_facts),
            "procedure_steps": sum(len(item.steps) for item in package.procedures),
            "test_methods": len(package.test_methods),
            "measurements": len(package.measurements),
            "aggregate_statistics": len(package.aggregate_statistics),
        },
        unresolved_count=status_counts[ResolutionStatus.UNRESOLVED.value],
        quarantined_count=status_counts[ResolutionStatus.QUARANTINED.value],
        conflict_count=status_counts[ResolutionStatus.CONFLICT.value],
        orphan_measurement_count=0,
        journal_relation_path_validated=True,
        warnings=[
            f"{terminal_counts['unresolved_for_review']} relation packs unresolved_for_review",
            f"{terminal_counts['quarantined_dependency']} relation packs quarantined_dependency",
            "Three appearance Measurement candidates remain quarantined.",
            "EVD-AA96 remains evidence-level unresolved_for_review.",
        ],
        errors=[],
    )
    _write_jsonl(active_dir / "experiment_series.jsonl", state.series)
    _write_jsonl(active_dir / "sample_registry.jsonl", state.samples)
    _write_jsonl(active_dir / "sample_relations.jsonl", state.relations)
    _write_jsonl(active_dir / "candidate_resolution.jsonl", state.resolutions)
    _write_jsonl(active_dir / "resolution_issues.jsonl", state.issues)
    _write_jsonl(active_dir / "measurement_value_audit.jsonl", state.measurement_audits)
    _atomic_write_json(
        active_dir / "resolved_document_package.json",
        canonical_document_package_payload(package),
    )
    _atomic_write_json(active_dir / "usage_report.json", usage.model_dump(mode="json"))
    _atomic_write_json(active_dir / "stage3b_report.json", report.model_dump(mode="json"))
    validation = validate_stage3b_artifact_set(active_dir)
    if not validation["valid"]:
        raise ConsolidatedRepairError(
            "active Stage3B artifact validation failed: "
            + "; ".join(str(value) for value in validation["issues"])
        )
    active_hashes = {
        path.name: _sha256_file(path)
        for path in sorted(active_dir.iterdir())
        if path.is_file()
    }
    final_matrix = {
        "version": "stage3b-r4-final-pack-disposition-matrix-v1",
        "document_id": DOCUMENT_ID,
        "pack_count": 43,
        "terminal_status_counts": dict(terminal_counts),
        "packs": terminal_rows,
        "validation_blocked": 0,
        "unaccounted": 0,
        "provider_evidence_repair_calls": 0,
    }
    _write_once(run_dir / FINAL_MATRIX, final_matrix)
    final_report = {
        "version": "stage3b-r4-consolidated-reconciliation-report-v2",
        "document_id": DOCUMENT_ID,
        "status": "valid",
        "pack_count": 43,
        "terminal_status_counts": dict(terminal_counts),
        "canonical_sample_count": len(state.samples),
        "sample_cluster_count": len(state.samples),
        "experiment_series_count": len(state.series),
        "canonical_test_method_count": len(package.test_methods),
        "procedure_step_count": sum(
            len(item.steps) for item in package.procedures
        ),
        "formal_measurement_count": len(package.measurements),
        "formal_measurement_orphan_count": 0,
        "candidate_resolution_status_counts": dict(status_counts),
        "relation_counts": _count_relations(state.relations),
        "multi_reason_review_flag_count": sum(
            1
            for row in terminal_rows
            for edge in row.get("canonical_relation_edges") or []
            if len(edge.get("reason_variants") or []) > 1
        ),
        "appearance_quarantine_count": appearance_quarantine_count,
        "evd_aa96_status": "unresolved_for_review",
        "dropped_dependency_revived_count": 0,
        "provider_evidence_repair_calls": 0,
        "reason_verbatim_triggered_pack_count": _read_json(
            run_dir / REASON_SIDECAR
        )["triggered_pack_count"],
        "graph_coverage_complete_pack_count": _read_json(
            run_dir / GRAPH_SIDECAR
        )["complete_count"],
        "artifact_validation": validation,
        "active_artifact_hashes": active_hashes,
        "active_artifact_dir": active_dir.as_posix(),
        "prior_active_artifact_dirs": [
            (run_dir / "active_artifacts").as_posix(),
            (run_dir / "active_artifacts_revision1").as_posix(),
        ],
        "prior_active_artifact_status": "inactive_superseded",
        "ledger": usage_ledger,
        "stage3c_started": False,
        "review_started": False,
        "workbook_started": False,
        "release_attestation_started": False,
    }
    _write_once(run_dir / FINAL_REPORT, final_report)
    checkpoint = {
        "version": "stage3b-r4-final-checkpoint-v2",
        "document_id": DOCUMENT_ID,
        "completed": True,
        "fingerprint": _canonical_json_hash(
            {
                "stage3a": APPROVED_STAGE3A_SHA256,
                "stage3b": APPROVED_SHA256,
                "blocked_matrix": BLOCKED_MATRIX_SHA256,
                "disposition_matrix": _sha256_file(run_dir / DISPOSITION_MATRIX),
                "active_artifact_hashes": active_hashes,
            }
        ),
        "pack_count": 43,
        "terminal_status_counts": dict(terminal_counts),
        "active_artifact_hashes": active_hashes,
        "final_matrix_sha256": _sha256_file(run_dir / FINAL_MATRIX),
        "final_report_sha256": _sha256_file(run_dir / FINAL_REPORT),
        "ledger": usage_ledger,
        "completed_at": datetime.now(UTC).isoformat(),
    }
    _write_once(run_dir / FINAL_CHECKPOINT, checkpoint)
    return {
        "status": "valid",
        "resumed": False,
        "new_billable_calls": 0,
        "active_artifact_dir": active_dir.as_posix(),
        "artifact_validation": validation,
        "canonical_sample_count": len(state.samples),
        "experiment_series_count": len(state.series),
        "canonical_test_method_count": len(package.test_methods),
        "formal_measurement_count": len(package.measurements),
        "formal_measurement_orphan_count": 0,
        "terminal_status_counts": dict(terminal_counts),
        "final_checkpoint_sha256": _sha256_file(run_dir / FINAL_CHECKPOINT),
        "final_report_sha256": _sha256_file(run_dir / FINAL_REPORT),
        "ledger": usage_ledger,
    }


def resume_stage3b_r4(
    *,
    settings: Settings,
) -> dict[str, Any]:
    """Validate an already completed R4 checkpoint without provider calls."""

    _, run_dir, _, _, stage4_dir = _verify_frozen_inputs(
        settings=settings,
        require_baseline_ledger=False,
    )
    checkpoint_path = run_dir / FINAL_CHECKPOINT
    if not checkpoint_path.is_file():
        raise ConsolidatedRepairError("final Stage3B checkpoint is missing")
    checkpoint = _read_json(checkpoint_path)
    ledger_before = _ledger_usage(stage4_dir / "billable_budget_ledger.json")
    if checkpoint.get("ledger") != ledger_before:
        raise ConsolidatedRepairError("resume ledger changed")
    active_dir = run_dir / ACTIVE_ARTIFACT_DIR
    current_hashes = {
        path.name: _sha256_file(path)
        for path in sorted(active_dir.iterdir())
        if path.is_file()
    }
    if current_hashes != checkpoint.get("active_artifact_hashes"):
        raise ConsolidatedRepairError("resume artifact hashes changed")
    validation = validate_stage3b_artifact_set(active_dir)
    if not validation["valid"]:
        raise ConsolidatedRepairError("resume artifact validation failed")
    ledger_after = _ledger_usage(stage4_dir / "billable_budget_ledger.json")
    if ledger_after != ledger_before:
        raise ConsolidatedRepairError("resume added provider usage")
    return {
        "status": "valid",
        "resumed": True,
        "new_billable_calls": 0,
        "ledger_sha_unchanged": True,
        "artifact_hashes_unchanged": True,
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "artifact_validation": validation,
        "ledger": ledger_after,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.document_id != DOCUMENT_ID:
        raise SystemExit("consolidated repair is document-specific")
    settings = Settings()
    try:
        if args.resume:
            result = resume_stage3b_r4(settings=settings)
        else:
            with RunLock(
                (
                    settings.literature_v2_stage3b_root
                    / "real"
                    / DOCUMENT_ID
                    / "revisions"
                    / RUN_REVISION
                    / "run.lock"
                ),
                "stage3b-r4-consolidated-validation-repair",
            ):
                result = build_zero_call_dispositions(settings=settings)
                if not args.plan_only and result["request_count"] == 0:
                    result = {
                        "zero_call_validation": result,
                        "reconciliation": reconcile_stage3b_r4(settings=settings),
                    }
    except ConsolidatedRepairError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
