"""Strict execution of the approved THS Stage 3B local relation plan r4."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.budget import BudgetedRoutedProvider, ProviderBudgetExceeded
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing import create_routed_executor
from backend.llm.routing.executor import (
    _payload_hash,
    _with_response_schema,
    build_provider_request,
)
from backend.llm.routing.models import (
    RiskLevel,
    TaskComplexity,
    TaskContext,
)
from backend.llm.routing.task_types import TaskType
from backend.services.literature.provider_raw_capture import (
    RawCaptureContext,
    RawCapturingRoutedProvider,
    load_verified_raw_capture,
)
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_completeness_v3_execution import (
    _ledger_usage,
    _persist_cumulative_ledger,
    _sha256_file,
)
from backend.services.literature.stage3a_execution_r1_runner import (
    _execution_settings,
)
from backend.services.literature.stage3a_pipeline import (
    _atomic_write_json,
    _canonical_json_hash,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3b_zero_call_planner import (
    DOCUMENT_ID,
    PROMPT_VERSION,
    SCHEMA_VERSION,
    RelationPackResponse,
    _prompt,
    _request_contract,
    validate_relation_pack_response,
)
from backend.services.literature.transport_retry import (
    RequestIdentity,
    TransportExecutionResult,
    TransportRetryPool,
    TransportRetryStopped,
    execute_with_transport_retry,
    network_transport_preflight,
)

PLAN_REVISION = "stage3b-plan-r4"
RUN_REVISION = "stage3b-run-r4"
APPROVED_SHA256 = {
    "stage3b_input_snapshot.jsonl": (
        "2c583b7ae25c8b14dcbada6d3f5cf7866e7d62cab053a8cb0fa9a7c8de9f0c6a"
    ),
    "stage3b_zero_call_proposal.json": (
        "c20050417de519ef670029bb01d42395ec9a07bd1dbc21c21b6bb823beaebfb2"
    ),
    "stage3b_relation_packs.jsonl": (
        "ec4bf63b06d798c6b0503373b09a0d35e5e5996bf93c74e3fd8519c85f9ff746"
    ),
    "stage3b_stability_proof.json": (
        "e90bb7eb06c6b04bd4c417378581f4fa59183580dfb2c17c397af1e5d300beb8"
    ),
}
APPROVED_REQUEST_SET_SHA256 = (
    "07d4ab47caee6954ca5fb463e147390f183b12385664dea3eb6a8e3ae31b70db"
)
APPROVED_REPAIR_PROPOSAL_SHA256 = (
    "7a79d565607df16038054a723bcacb0e7ff99a738a6cdd5bcb55e7fcbc268d0b"
)
APPROVED_DEPENDENCY_GRAPH_SHA256 = (
    "a8dfceb1ae7ede9f0dbbd5a6fd4d23ae1098998f6fd3309162d3e2fb4cc2cf65"
)
APPROVED_REVERSE_DUPLICATE_PROPOSAL_SHA256 = (
    "4ae8466a957cf6e303987e98dd2d77a5db0cfea7d7bcfd477d18dace759fea77"
)
APPROVED_COVERAGE_SIDECAR_SHA256 = (
    "23db49bd616ce181e844439cb13f1c484e8524e7808f468ee1fa7e826055828e"
)
APPROVED_FIRST_CANONICAL_EDGE_SHA256 = (
    "376a18b29d9c0e4cbfcd6f490f5b23c8f298daa644ff9d3032b3f6d55b17db66"
)
APPROVED_FOLD_ADJUDICATION_SHA256 = (
    "b56c3f31c529c860ae3c77c8ab578ce8a86fa1cdddd38dafb221fb95c04d1a27"
)
PAIRWISE_PACK_ID = "RPACK-76C574FFFAFA9B2C"
PAIRWISE_REQUEST_SHA256 = (
    "deb9501edbe860172f742e2079a7a6749b37f15277015495c46b9be0deccc0ff"
)
PAIRWISE_CACHE_KEY = (
    "07d18e330973713f81a8df00c4d505cbebf399c0aa4a644f9a595d87bd013e31"
)
PAIRWISE_RAW_CONTENT_SHA256 = (
    "2eee607d511741fe3a763822ff91c2e2216c7beb572db3512fae8f6cc6cd004a"
)
PAIRWISE_RAW_ARTIFACT_SHA256 = (
    "ea549a889d81b27cbf9bdd185a831478557c2734a041ab2517b837b0a275f8ec"
)
APPROVED_STAGE3A_SHA256 = {
    "extraction_candidates.jsonl": (
        "74b0f37ba8cc4f4eb7060ba5b974d60d95cff9b5bf11893b58156fd34325f809"
    ),
    "stage3a_evidence_dispositions.jsonl": (
        "75062e4ca2c961390fdc127b3b9846ba539378f78b5acf29d62339b90bd46ed6"
    ),
    "stage3a_report.json": (
        "691db2fc1eb3ff1f7e0a0e1603c9f258e6c5c091ca716fe2e4dd2aa20924be0a"
    ),
    "stage3a_audit_input_snapshot.jsonl": (
        "c1cb3c41b11865fa3bf145866023529bfde4445bb8b447f10009a89870a0d7be"
    ),
}
APPROVED_BASELINE = {
    "provider_calls": 447,
    "input_tokens": 7_162_928,
    "output_tokens": 1_805_694,
    "cache_hits": 170,
}
APPROVED_CAPS = {
    "provider_calls": 520,
    "input_tokens": 10_000_000,
    "output_tokens": 2_500_000,
}
CHECKPOINT_FILENAME = "stage3b_r4_execution_checkpoint.json"
PREFLIGHT_FILENAME = "stage3b_r4_execution_preflight.json"
DEPENDENCY_FILENAME = "stage3b_r4_dependency_graph.json"
EXECUTION_REPORT_FILENAME = "stage3b_r4_execution_report.json"
OUTPUT_CONTRACT_REPAIR_FILENAME = (
    "stage3b_r4_relation_output_contract_repair_proposal.json"
)
COVERAGE_SIDECAR_FILENAME = "stage3b_r4_relation_coverage_contracts.json"
PAIRWISE_PREFLIGHT_FILENAME = "stage3b_r4_pairwise_coverage_preflight.json"
PAIRWISE_REVALIDATION_FILENAME = (
    "stage3b_r4_pairwise_response_revalidation.json"
)
PAIRWISE_DUPLICATE_REPAIR_FILENAME = (
    "stage3b_r4_pairwise_reverse_duplicate_repair_proposal.json"
)
SYMMETRIC_FOLD_ADJUDICATION_FILENAME = (
    "stage3b_r4_symmetric_reverse_duplicate_fold_adjudication.json"
)
SYMMETRIC_REASON_FOLD_FILENAME = (
    "stage3b_r4_symmetric_reason_variant_fold_adjudication.json"
)
SYMMETRIC_REASON_FOLD_REVISION_FILENAME = (
    "stage3b_r4_symmetric_reason_variant_fold_adjudication_r1.json"
)
SYMMETRIC_REASON_FOLD_LINEAGE_SHA256 = (
    "915d26cdea9fb1c4d477ec86991866dfd2695ec12504d4954c98bf3b2a2d886c"
)
APPROVED_REASON_FOLD_R1_SHA256 = (
    "4e53a6ab73b677701396a979f74b304b2f056e35cdc8863d2197e54b8c290f7b"
)
APPROVED_TWO_NODE_REPAIR_SHA256 = (
    "cd2dbdad131d0b4b41ea509ea2d7d26a2af4ebc8dcd2f85c7bc44ef9e1c18054"
)
APPROVED_MULTI_REASON_ADJUDICATION_SHA256 = (
    "d59a7a86a191ea13a98615923015e764d4a93fc7ae8d6961cbb6f5b8d98e8e3a"
)
SYMMETRIC_MULTI_REASON_FILENAME = (
    "stage3b_r4_symmetric_edge_multi_reason_adjudication.json"
)
SYMMETRIC_MULTI_REASON_PREFLIGHT_FILENAME = (
    "stage3b_r4_symmetric_edge_multi_reason_resume_preflight.json"
)
TWO_NODE_COVERAGE_REPAIR_FILENAME = (
    "stage3b_r4_two_node_sample_identity_coverage_repair_proposal.json"
)
TWO_NODE_COVERAGE_OVERLAY_FILENAME = (
    "stage3b_r4_two_node_symmetric_coverage_overlay.json"
)
TWO_NODE_COVERAGE_ADJUDICATION_FILENAME = (
    "stage3b_r4_two_node_symmetric_coverage_adjudication.json"
)
TWO_NODE_COVERAGE_PREFLIGHT_FILENAME = (
    "stage3b_r4_two_node_symmetric_coverage_resume_preflight.json"
)
FAST_RECOVERY_APPROVAL_FILENAME = "stage3b_r4_fast_recovery_budget_approval.json"
FAST_RECOVERY_BLOCKED_MATRIX_FILENAME = (
    "stage3b_r4_fast_recovery_blocked_pack_matrix.json"
)
FAST_RECOVERY_REPAIR_FILENAME = (
    "stage3b_r4_fast_recovery_consolidated_repair_proposal.json"
)
PAIRWISE_POLICY_VERSION = "pairwise-relation-coverage-policy-v1"
SYMMETRY_REGISTRY_VERSION = "relation-symmetry-registry-v1"
SYMMETRIC_FOLD_POLICY_VERSION = "symmetric-reverse-duplicate-fold-v1"
SYMMETRIC_REASON_FOLD_POLICY_VERSION = "symmetric-reason-variant-fold-v1"
SYMMETRIC_MULTI_REASON_POLICY_VERSION = "symmetric-edge-multi-reason-v1"
TWO_NODE_COVERAGE_POLICY_VERSION = "two-node-symmetric-edge-coverage-v1"
RELATION_SYMMETRY_REGISTRY = {
    "same_sample": "symmetric",
    "distinct_sample": "symmetric",
    "alias_of": "directed",
    "variant_of": "directed",
    "control_for": "directed",
    "member_of_series": "directed",
    "supports_existing_method": "directed",
    "unresolved": "directed",
}


class Stage3BR4ExecutionError(RuntimeError):
    """The approved Stage 3B r4 execution failed closed."""


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise Stage3BR4ExecutionError(f"{path.name} must contain an object")
    return payload


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _canonical_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _write_json(path: Path, payload: Any) -> None:
    _atomic_write_bytes(path, _canonical_bytes(payload))


def _write_once(path: Path, payload: Any) -> None:
    data = _canonical_bytes(payload)
    if path.is_file():
        if path.read_bytes() != data:
            raise Stage3BR4ExecutionError(f"write-once artifact changed: {path.name}")
        return
    _atomic_write_bytes(path, data)


def _coverage_contracts(
    *,
    packs: list[dict[str, Any]],
    contracts: list[dict[str, Any]],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for pack, contract in zip(packs, contracts, strict=True):
        targets = sorted(str(value) for value in pack["target_candidate_ids"])
        pair_count = len(targets) * (len(targets) - 1) // 2
        required_items = int(contract["required_response_items"])
        if (
            pack["pack_kind"] == "sample_identity"
            and len(targets) >= 3
            and required_items == pair_count
        ):
            mode = "unordered_pair_exact"
            expected_pairs = [
                [targets[left], targets[right]]
                for left in range(len(targets))
                for right in range(left + 1, len(targets))
            ]
            basis = (
                "frozen sample_identity domain plus required_response_items "
                "equals complete unordered pair count"
            )
        else:
            mode = "ordered_target_once"
            expected_pairs = []
            basis = (
                "frozen required_response_items equals target count; "
                "directional relation domain remains ordered"
            )
        rows.append(
            {
                "pack_id": pack["pack_id"],
                "pack_kind": pack["pack_kind"],
                "coverage_mode": mode,
                "expected_target_ids": targets,
                "expected_unordered_pairs": expected_pairs,
                "relation_domain": str(pack["pack_kind"]),
                "required_response_items": required_items,
                "canonical_request_sha256": contract[
                    "canonical_request_sha256"
                ],
                "cache_key": contract["cache_key"],
                "coverage_basis": basis,
                "metadata_changes_request_identity": False,
            }
        )
    return {
        "version": "stage3b-r4-relation-coverage-contract-sidecar-v1",
        "document_id": DOCUMENT_ID,
        "plan_revision": PLAN_REVISION,
        "policy_version": PAIRWISE_POLICY_VERSION,
        "symmetry_registry_version": SYMMETRY_REGISTRY_VERSION,
        "relation_symmetry_registry": RELATION_SYMMETRY_REGISTRY,
        "pack_count": len(rows),
        "coverage_mode_counts": dict(
            Counter(str(row["coverage_mode"]) for row in rows)
        ),
        "request_identity_unchanged": True,
        "contracts": rows,
    }


def _coverage_contract_for(
    *,
    sidecar: dict[str, Any],
    pack_id: str,
) -> dict[str, Any]:
    matches = [
        row
        for row in sidecar.get("contracts") or []
        if row.get("pack_id") == pack_id
    ]
    if len(matches) != 1:
        raise Stage3BR4ExecutionError(f"{pack_id}: coverage contract missing/duplicate")
    return cast(dict[str, Any], matches[0])


def validate_relation_response_with_coverage(
    *,
    response: RelationPackResponse,
    payload: dict[str, Any],
    coverage: dict[str, Any],
) -> list[dict[str, Any]]:
    """Validate one response using a predeclared frozen coverage mode."""

    if (
        response.pack_id != payload["pack_id"]
        or coverage["pack_id"] != payload["pack_id"]
    ):
        raise Stage3BR4ExecutionError("relation response coverage identity changed")
    target_ids = {str(value) for value in payload["target_candidate_ids"]}
    if target_ids != {str(value) for value in coverage["expected_target_ids"]}:
        raise Stage3BR4ExecutionError("coverage target set changed")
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
        if suggestion.source_candidate_id not in candidate_ids:
            raise Stage3BR4ExecutionError("relation response used source outside pack")
        if suggestion.target_candidate_id not in {None, ""} and (
            suggestion.target_candidate_id not in candidate_ids
        ):
            raise Stage3BR4ExecutionError("relation response used target outside pack")
        if suggestion.target_canonical_id not in {None, ""} and (
            suggestion.target_canonical_id not in canonical_ids
        ):
            raise Stage3BR4ExecutionError("relation response used canonical ID outside pack")
        if not suggestion.evidence_ids or not set(suggestion.evidence_ids).issubset(
            evidence_ids
        ):
            raise Stage3BR4ExecutionError("relation response lacks pack-bound evidence")
    mode = str(coverage["coverage_mode"])
    if mode == "ordered_target_once":
        if len(target_ids) == 2 and len(response.suggestions) == 1:
            two_node = evaluate_two_node_symmetric_coverage(
                response=response,
                payload=payload,
                coverage=coverage,
            )
            if two_node["eligible"]:
                return cast(list[dict[str, Any]], two_node["canonical_edges"])
        validate_relation_pack_response(response=response, payload=payload)
        return []
    if mode == "node_set_exact":
        nodes = {
            value
            for suggestion in response.suggestions
            for value in (
                suggestion.source_candidate_id,
                suggestion.target_candidate_id,
            )
            if value
        }
        if nodes != target_ids:
            raise Stage3BR4ExecutionError("node_set_exact coverage changed")
        return []
    if mode != "unordered_pair_exact":
        raise Stage3BR4ExecutionError(f"unsupported coverage mode: {mode}")
    expected_pairs = {
        tuple(sorted((str(row[0]), str(row[1]))))
        for row in coverage["expected_unordered_pairs"]
    }
    response_pair_keys = [
        tuple(
            sorted(
                (
                    suggestion.source_candidate_id,
                    str(suggestion.target_candidate_id),
                )
            )
        )
        for suggestion in response.suggestions
        if suggestion.target_candidate_id is not None
    ]
    if len(response_pair_keys) != len(set(response_pair_keys)):
        folded = evaluate_symmetric_multi_reason_fold(
            response=response,
            payload=payload,
            coverage=coverage,
        )
        if not folded["eligible"]:
            raise Stage3BR4ExecutionError(
                "symmetric multi-reason fold validation failed"
            )
        return cast(list[dict[str, Any]], folded["canonical_edges"])
    actual: dict[tuple[str, str], str] = {}
    canonical_edges: list[dict[str, Any]] = []
    for suggestion in response.suggestions:
        target = suggestion.target_candidate_id
        if target is None:
            raise Stage3BR4ExecutionError("unordered pair response lacks target endpoint")
        if suggestion.source_candidate_id not in target_ids or target not in target_ids:
            raise Stage3BR4ExecutionError("unordered pair endpoint outside target set")
        if suggestion.source_candidate_id == target:
            raise Stage3BR4ExecutionError("unordered pair response contains self-edge")
        if RELATION_SYMMETRY_REGISTRY.get(suggestion.decision) != "symmetric":
            raise Stage3BR4ExecutionError(
                "directed relation cannot use unordered pair coverage"
            )
        pair = (
            (suggestion.source_candidate_id, target)
            if suggestion.source_candidate_id < target
            else (target, suggestion.source_candidate_id)
        )
        prior = actual.get(pair)
        if prior is not None:
            if prior != suggestion.decision:
                raise Stage3BR4ExecutionError("unordered pair relation conflict")
            raise Stage3BR4ExecutionError("unordered pair duplicated/reversed")
        actual[pair] = suggestion.decision
        canonical_edges.append(
            {
                "relation_domain": coverage["relation_domain"],
                "candidate_a": pair[0],
                "candidate_b": pair[1],
                "decision": suggestion.decision,
                "evidence_ids": sorted(set(suggestion.evidence_ids)),
                "provider_source_candidate_id": suggestion.source_candidate_id,
                "provider_target_candidate_id": target,
            }
        )
    if set(actual) != expected_pairs:
        raise Stage3BR4ExecutionError("unordered pair expected coverage changed")
    return sorted(
        canonical_edges,
        key=lambda row: (str(row["candidate_a"]), str(row["candidate_b"])),
    )


def evaluate_symmetric_reverse_duplicate_fold(
    *,
    response: RelationPackResponse,
    payload: dict[str, Any],
    coverage: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate strict reverse-pair folding without changing provider records."""

    if coverage["coverage_mode"] != "unordered_pair_exact":
        raise Stage3BR4ExecutionError("reverse fold requires unordered_pair_exact")
    if response.pack_id != payload["pack_id"]:
        raise Stage3BR4ExecutionError("reverse fold response identity changed")
    target_ids = {str(value) for value in payload["target_candidate_ids"]}
    if target_ids != {str(value) for value in coverage["expected_target_ids"]}:
        raise Stage3BR4ExecutionError("reverse fold target set changed")
    candidate_ids = {str(value) for value in payload["candidate_ids"]}
    evidence_ids = {str(value) for value in payload["allowed_evidence_ids"]}
    expected_pairs = {
        tuple(str(value) for value in row)
        for row in coverage["expected_unordered_pairs"]
    }
    grouped: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
    global_issues: list[str] = []
    for index, suggestion in enumerate(response.suggestions):
        row = suggestion.model_dump(mode="json")
        source = suggestion.source_candidate_id
        target = suggestion.target_candidate_id
        if target is None:
            global_issues.append(f"record_{index}:missing_target")
            continue
        if source not in candidate_ids or target not in candidate_ids:
            global_issues.append(f"record_{index}:candidate_outside_whitelist")
        if (
            not suggestion.evidence_ids
            or not set(suggestion.evidence_ids).issubset(evidence_ids)
        ):
            global_issues.append(f"record_{index}:evidence_outside_whitelist")
        if source == target:
            global_issues.append(f"record_{index}:self_edge")
        pair = (source, target) if source < target else (target, source)
        grouped.setdefault(pair, []).append((index, row))
    if set(grouped) != expected_pairs:
        global_issues.append("expected_pair_coverage_changed")
    comparisons: list[dict[str, Any]] = []
    canonical_edges: list[dict[str, Any]] = []
    for pair, indexed_rows in sorted(grouped.items()):
        issues: list[str] = []
        if len(indexed_rows) != 2:
            issues.append("raw_record_count_not_two")
        rows = [row for _, row in indexed_rows]
        if len(rows) == 2:
            forward = rows[0]
            reverse = rows[1]
            if not (
                forward["source_candidate_id"]
                == reverse["target_candidate_id"]
                and forward["target_candidate_id"]
                == reverse["source_candidate_id"]
            ):
                issues.append("endpoints_not_exactly_reversed")
            decisions = {str(row["decision"]) for row in rows}
            if len(decisions) != 1:
                issues.append("relation_decision_changed")
            elif (
                RELATION_SYMMETRY_REGISTRY.get(next(iter(decisions)))
                != "symmetric"
            ):
                issues.append("relation_not_registry_symmetric")
            evidence_sets = {
                tuple(sorted(str(value) for value in row["evidence_ids"]))
                for row in rows
            }
            if len(evidence_sets) != 1:
                issues.append("canonical_evidence_set_changed")
            semantic_rows = [
                {
                    "relation_type": row["decision"],
                    "evidence_ids": sorted(
                        str(value) for value in row["evidence_ids"]
                    ),
                    "relation_domain": payload["pack_kind"],
                    "target_canonical_id": row["target_canonical_id"],
                    "confidence": row["confidence"],
                    "reason": row["reason"],
                }
                for row in rows
            ]
            differing_fields = sorted(
                key
                for key in semantic_rows[0]
                if semantic_rows[0][key] != semantic_rows[1][key]
            )
            if differing_fields:
                issues.extend(f"semantic_field_changed:{key}" for key in differing_fields)
        else:
            evidence_sets = set()
            semantic_rows = []
            differing_fields = []
        eligible = not issues
        comparison = {
            "candidate_a": pair[0],
            "candidate_b": pair[1],
            "raw_record_count": len(rows),
            "raw_record_indices": [index for index, _ in indexed_rows],
            "raw_record_sha256": [
                _canonical_json_hash(row) for _, row in indexed_rows
            ],
            "directions": [
                [row["source_candidate_id"], row["target_candidate_id"]]
                for row in rows
            ],
            "semantic_comparison_rows": semantic_rows,
            "differing_semantic_fields": differing_fields,
            "issues": issues,
            "eligible": eligible,
        }
        comparisons.append(comparison)
        if eligible:
            [first, second] = rows
            canonical_edges.append(
                {
                    "relation_domain": payload["pack_kind"],
                    "candidate_a": pair[0],
                    "candidate_b": pair[1],
                    "decision": first["decision"],
                    "evidence_ids": sorted(
                        set(str(value) for value in first["evidence_ids"])
                    ),
                    "confidence": first["confidence"],
                    "reason": first["reason"],
                    "normalization_policy": SYMMETRIC_FOLD_POLICY_VERSION,
                    "raw_record_count": 2,
                    "canonical_edge_count": 1,
                    "raw_record_indices": [index for index, _ in indexed_rows],
                    "raw_record_sha256": [
                        _canonical_json_hash(first),
                        _canonical_json_hash(second),
                    ],
                    "semantic_fields_changed": False,
                }
            )
    eligible = not global_issues and all(
        bool(row["eligible"]) for row in comparisons
    )
    return {
        "policy_version": SYMMETRIC_FOLD_POLICY_VERSION,
        "eligible": eligible,
        "global_issues": global_issues,
        "pair_comparisons": comparisons,
        "expected_pair_count": len(expected_pairs),
        "covered_pair_count": len(grouped),
        "canonical_edges": canonical_edges if eligible else [],
        "canonical_edge_sha256": (
            _canonical_json_hash(canonical_edges) if eligible else None
        ),
        "semantic_fields_changed": False if eligible else None,
    }


def _normalize_reason_for_incremental_proof(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = "".join(
        " " if unicodedata.category(character)[0] in {"P", "Z"} else character
        for character in normalized
    )
    return " ".join(normalized.split())


def _is_token_subsequence(shorter: list[str], longer: list[str]) -> bool:
    if not shorter:
        return False
    position = 0
    for token in longer:
        if token == shorter[position]:
            position += 1
            if position == len(shorter):
                return True
    return False


def _reason_incremental_proof(left: str, right: str) -> dict[str, Any]:
    normalized = [
        _normalize_reason_for_incremental_proof(left),
        _normalize_reason_for_incremental_proof(right),
    ]
    shorter_index = min(range(2), key=lambda index: len(normalized[index]))
    longer_index = 1 - shorter_index
    shorter = normalized[shorter_index]
    longer = normalized[longer_index]
    shorter_tokens = re.findall(r"\w+|[^\w\s]", shorter, flags=re.UNICODE)
    longer_tokens = re.findall(r"\w+|[^\w\s]", longer, flags=re.UNICODE)
    exact = shorter == longer
    substring = bool(shorter) and shorter in longer
    token_subsequence = _is_token_subsequence(shorter_tokens, longer_tokens)
    remaining = Counter(longer_tokens) - Counter(shorter_tokens)
    added_tokens: list[str] = []
    for token in longer_tokens:
        if remaining[token] > 0:
            added_tokens.append(token)
            remaining[token] -= 1
    negation_tokens = {
        "no",
        "not",
        "never",
        "without",
        "neither",
        "nor",
        "不",
        "无",
        "未",
        "非",
        "没有",
        "不能",
    }
    shorter_negation = sorted(set(shorter_tokens) & negation_tokens)
    longer_negation = sorted(set(longer_tokens) & negation_tokens)
    shorter_numbers = re.findall(r"\d+(?:\.\d+)?", shorter)
    longer_numbers = re.findall(r"\d+(?:\.\d+)?", longer)
    polarity_changed = shorter_negation != longer_negation
    numeric_token_sets_changed = sorted(set(shorter_numbers)) != sorted(
        set(longer_numbers)
    )
    compatible = (
        (exact or substring or token_subsequence)
        and not polarity_changed
        and not numeric_token_sets_changed
    )
    return {
        "shorter_original_index": shorter_index,
        "longer_original_index": longer_index,
        "normalized_shorter_reason": shorter,
        "normalized_longer_reason": longer,
        "normalized_exact_match": exact,
        "continuous_substring": substring,
        "token_subsequence": token_subsequence,
        "shorter_tokens": shorter_tokens,
        "longer_tokens": longer_tokens,
        "added_tokens": added_tokens if compatible else [],
        "longer_only_tokens_without_compatibility_claim": (
            added_tokens if not compatible else []
        ),
        "shorter_negation_tokens": shorter_negation,
        "longer_negation_tokens": longer_negation,
        "polarity_or_negation_changed": polarity_changed,
        "shorter_numeric_tokens": shorter_numbers,
        "longer_numeric_tokens": longer_numbers,
        "numeric_token_sets_changed": numeric_token_sets_changed,
        "strict_incremental_compatibility": compatible,
    }


def evaluate_symmetric_reason_variant_fold(
    *,
    response: RelationPackResponse,
    payload: dict[str, Any],
    coverage: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate reason variants using only strict deterministic string proofs."""

    if coverage["coverage_mode"] != "unordered_pair_exact":
        raise Stage3BR4ExecutionError("reason fold requires unordered_pair_exact")
    target_ids = {str(value) for value in payload["target_candidate_ids"]}
    if target_ids != {str(value) for value in coverage["expected_target_ids"]}:
        raise Stage3BR4ExecutionError("reason fold target set changed")
    candidate_ids = {str(value) for value in payload["candidate_ids"]}
    evidence_ids = {str(value) for value in payload["allowed_evidence_ids"]}
    expected_pairs = {
        tuple(str(value) for value in row)
        for row in coverage["expected_unordered_pairs"]
    }
    grouped: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
    global_issues: list[str] = []
    for index, suggestion in enumerate(response.suggestions):
        row = suggestion.model_dump(mode="json")
        source = suggestion.source_candidate_id
        target = suggestion.target_candidate_id
        if target is None:
            global_issues.append(f"record_{index}:missing_target")
            continue
        pair = (source, target) if source < target else (target, source)
        grouped.setdefault(pair, []).append((index, row))
        if source not in candidate_ids or target not in candidate_ids:
            global_issues.append(f"record_{index}:candidate_outside_whitelist")
        if (
            not suggestion.evidence_ids
            or not set(suggestion.evidence_ids).issubset(evidence_ids)
        ):
            global_issues.append(f"record_{index}:evidence_outside_whitelist")
        if source == target:
            global_issues.append(f"record_{index}:self_edge")
    if set(grouped) != expected_pairs:
        global_issues.append("expected_pair_coverage_changed")
    comparisons: list[dict[str, Any]] = []
    canonical_edges: list[dict[str, Any]] = []
    reason_variant_sidecar: list[dict[str, Any]] = []
    for pair, indexed_rows in sorted(grouped.items()):
        rows = [row for _, row in indexed_rows]
        issues: list[str] = []
        if len(rows) != 2:
            issues.append("raw_record_count_not_two")
            reason_proof = None
        else:
            first, second = rows
            if not (
                first["source_candidate_id"] == second["target_candidate_id"]
                and first["target_candidate_id"] == second["source_candidate_id"]
            ):
                issues.append("endpoints_not_exactly_reversed")
            structural_first = {
                "relation_domain": payload["pack_kind"],
                "decision": first["decision"],
                "evidence_ids": sorted(first["evidence_ids"]),
                "target_canonical_id": first["target_canonical_id"],
                "confidence": first["confidence"],
            }
            structural_second = {
                "relation_domain": payload["pack_kind"],
                "decision": second["decision"],
                "evidence_ids": sorted(second["evidence_ids"]),
                "target_canonical_id": second["target_canonical_id"],
                "confidence": second["confidence"],
            }
            differing_structured_fields = sorted(
                key
                for key in structural_first
                if structural_first[key] != structural_second[key]
            )
            issues.extend(
                f"structured_field_changed:{key}"
                for key in differing_structured_fields
            )
            if (
                RELATION_SYMMETRY_REGISTRY.get(str(first["decision"]))
                != "symmetric"
            ):
                issues.append("relation_not_registry_symmetric")
            reason_proof = _reason_incremental_proof(
                str(first["reason"]),
                str(second["reason"]),
            )
            if not reason_proof["strict_incremental_compatibility"]:
                issues.append("reason_not_strict_additive_variant")
        eligible = not issues
        comparison = {
            "candidate_a": pair[0],
            "candidate_b": pair[1],
            "raw_record_count": len(rows),
            "directions": [
                [row["source_candidate_id"], row["target_candidate_id"]]
                for row in rows
            ],
            "reason_proof": reason_proof,
            "issues": issues,
            "eligible": eligible,
        }
        comparisons.append(comparison)
        if eligible:
            first, second = rows
            assert reason_proof is not None
            longer_index = int(reason_proof["longer_original_index"])
            canonical_reason = str(rows[longer_index]["reason"])
            reason_variants = [
                {
                    "source_candidate_id": row["source_candidate_id"],
                    "target_candidate_id": row["target_candidate_id"],
                    "reason": row["reason"],
                    "raw_record_index": index,
                }
                for index, row in indexed_rows
            ]
            reason_variant_sidecar.append(
                {
                    "candidate_a": pair[0],
                    "candidate_b": pair[1],
                    "reason_variants": reason_variants,
                }
            )
            canonical_edges.append(
                {
                    "relation_domain": payload["pack_kind"],
                    "candidate_a": pair[0],
                    "candidate_b": pair[1],
                    "decision": first["decision"],
                    "evidence_ids": sorted(set(first["evidence_ids"])),
                    "confidence": first["confidence"],
                    "reason": canonical_reason,
                    "reason_selection_policy": "verbatim_additive_superset_v1",
                    "reason_variants": reason_variants,
                    "normalization_policy": (
                        SYMMETRIC_REASON_FOLD_POLICY_VERSION
                    ),
                    "semantic_decision_changed": False,
                    "reason_information_dropped": False,
                }
            )
    eligible = not global_issues and all(
        bool(row["eligible"]) for row in comparisons
    )
    active_edges = canonical_edges if eligible else []
    active_variants = reason_variant_sidecar if eligible else []
    return {
        "policy_version": SYMMETRIC_REASON_FOLD_POLICY_VERSION,
        "eligible": eligible,
        "global_issues": global_issues,
        "pair_comparisons": comparisons,
        "expected_pair_count": len(expected_pairs),
        "covered_pair_count": len(grouped),
        "canonical_edges": active_edges,
        "canonical_edge_sha256": (
            _canonical_json_hash(active_edges) if eligible else None
        ),
        "reason_variant_sidecar": active_variants,
        "reason_variant_sha256": (
            _canonical_json_hash(active_variants) if eligible else None
        ),
        "reason_information_dropped": False if eligible else None,
        "semantic_decision_changed": False if eligible else None,
    }


def evaluate_symmetric_multi_reason_fold(
    *,
    response: RelationPackResponse,
    payload: dict[str, Any],
    coverage: dict[str, Any],
) -> dict[str, Any]:
    """Fold exact symmetric reverse records while retaining every reason."""

    if coverage["coverage_mode"] != "unordered_pair_exact":
        raise Stage3BR4ExecutionError("multi-reason fold requires unordered pairs")
    if response.pack_id != payload["pack_id"]:
        raise Stage3BR4ExecutionError("multi-reason response identity changed")
    target_ids = {str(value) for value in payload["target_candidate_ids"]}
    if target_ids != {str(value) for value in coverage["expected_target_ids"]}:
        raise Stage3BR4ExecutionError("multi-reason target set changed")
    candidate_ids = {str(value) for value in payload["candidate_ids"]}
    evidence_ids = {str(value) for value in payload["allowed_evidence_ids"]}
    expected_pairs = {
        tuple(str(value) for value in row)
        for row in coverage["expected_unordered_pairs"]
    }
    grouped: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
    global_issues: list[str] = []
    for index, suggestion in enumerate(response.suggestions):
        row = suggestion.model_dump(mode="json")
        source = suggestion.source_candidate_id
        target = suggestion.target_candidate_id
        if target is None:
            global_issues.append(f"record_{index}:missing_target")
            continue
        pair = (source, target) if source < target else (target, source)
        grouped.setdefault(pair, []).append((index, row))
        if source not in candidate_ids or target not in candidate_ids:
            global_issues.append(f"record_{index}:candidate_outside_whitelist")
        if (
            not suggestion.evidence_ids
            or not set(suggestion.evidence_ids).issubset(evidence_ids)
        ):
            global_issues.append(f"record_{index}:evidence_outside_whitelist")
        if source == target:
            global_issues.append(f"record_{index}:self_edge")
    if set(grouped) != expected_pairs:
        global_issues.append("expected_pair_coverage_changed")
    comparisons: list[dict[str, Any]] = []
    canonical_edges: list[dict[str, Any]] = []
    edge_identities: list[dict[str, Any]] = []
    reason_sidecar: list[dict[str, Any]] = []
    for pair, indexed_rows in sorted(grouped.items()):
        rows = [row for _, row in indexed_rows]
        issues: list[str] = []
        if len(rows) not in {1, 2}:
            issues.append("pair_record_count_not_one_or_two")
        if len(rows) == 2:
            first, second = rows
            if not (
                first["source_candidate_id"] == second["target_candidate_id"]
                and first["target_candidate_id"] == second["source_candidate_id"]
            ):
                issues.append("duplicate_is_not_strict_reverse")
        structured_rows = [
            {
                "relation_domain": payload["pack_kind"],
                "decision": row["decision"],
                "evidence_ids": sorted(row["evidence_ids"]),
                "target_canonical_id": row["target_canonical_id"],
                "confidence": row["confidence"],
            }
            for row in rows
        ]
        differing_fields = (
            sorted(
                key
                for key in structured_rows[0]
                if any(
                    row[key] != structured_rows[0][key]
                    for row in structured_rows[1:]
                )
            )
            if structured_rows
            else []
        )
        issues.extend(
            f"structured_field_changed:{key}" for key in differing_fields
        )
        if structured_rows and (
            RELATION_SYMMETRY_REGISTRY.get(
                str(structured_rows[0]["decision"])
            )
            != "symmetric"
        ):
            issues.append("relation_not_registry_symmetric")
        eligible = not issues
        comparison = {
            "candidate_a": pair[0],
            "candidate_b": pair[1],
            "raw_record_count": len(rows),
            "directions": [
                [row["source_candidate_id"], row["target_candidate_id"]]
                for row in rows
            ],
            "structured_comparison_rows": structured_rows,
            "differing_structured_fields": differing_fields,
            "issues": issues,
            "eligible": eligible,
        }
        comparisons.append(comparison)
        if not eligible:
            continue
        canonical_direction_index = next(
            (
                index
                for index, row in enumerate(rows)
                if row["source_candidate_id"] == pair[0]
                and row["target_candidate_id"] == pair[1]
            ),
            0,
        )
        selected = rows[canonical_direction_index]
        variants = [
            {
                "source_candidate_id": row["source_candidate_id"],
                "target_candidate_id": row["target_candidate_id"],
                "reason": row["reason"],
                "raw_record_index": raw_index,
                "raw_record_sha256": _canonical_json_hash(row),
            }
            for (raw_index, _), row in zip(indexed_rows, rows, strict=True)
        ]
        identity = {
            "relation_domain": payload["pack_kind"],
            "candidate_a": pair[0],
            "candidate_b": pair[1],
            "decision": selected["decision"],
            "evidence_ids": sorted(set(selected["evidence_ids"])),
            "target_canonical_id": selected["target_canonical_id"],
            "confidence": selected["confidence"],
        }
        edge_identities.append(identity)
        reason_sidecar.append(
            {
                "candidate_a": pair[0],
                "candidate_b": pair[1],
                "reason_variants": variants,
            }
        )
        canonical_edges.append(
            {
                **identity,
                "reason": selected["reason"],
                "reason_selection_policy": (
                    "canonical_endpoint_direction_verbatim_v1"
                ),
                "reason_variants": variants,
                "multiple_reason_variants": len(variants) > 1,
                "normalization_policy": (
                    SYMMETRIC_MULTI_REASON_POLICY_VERSION
                ),
                "semantic_relation_changed": False,
                "reason_information_dropped": False,
                "raw_record_count": len(rows),
                "canonical_edge_count": 1,
            }
        )
    eligible = not global_issues and all(
        bool(row["eligible"]) for row in comparisons
    )
    active_edges = canonical_edges if eligible else []
    active_identities = edge_identities if eligible else []
    active_reasons = reason_sidecar if eligible else []
    return {
        "policy_version": SYMMETRIC_MULTI_REASON_POLICY_VERSION,
        "eligible": eligible,
        "global_issues": global_issues,
        "pair_comparisons": comparisons,
        "expected_pair_count": len(expected_pairs),
        "covered_pair_count": len(grouped),
        "canonical_edges": active_edges,
        "canonical_edge_identity_sha256": (
            _canonical_json_hash(active_identities) if eligible else None
        ),
        "reason_variant_sidecar": active_reasons,
        "reason_variant_sha256": (
            _canonical_json_hash(active_reasons) if eligible else None
        ),
        "multiple_reason_variant_edge_count": sum(
            1 for edge in active_edges if edge["multiple_reason_variants"]
        ),
        "semantic_relation_changed": False if eligible else None,
        "reason_information_dropped": False if eligible else None,
    }


def evaluate_two_node_symmetric_coverage(
    *,
    response: RelationPackResponse,
    payload: dict[str, Any],
    coverage: dict[str, Any],
) -> dict[str, Any]:
    """Validate a single symmetric edge over exactly two frozen targets."""

    target_ids = {str(value) for value in payload["target_candidate_ids"]}
    candidate_ids = {str(value) for value in payload["candidate_ids"]}
    evidence_ids = {str(value) for value in payload["allowed_evidence_ids"]}
    issues: list[str] = []
    if coverage["coverage_mode"] != "ordered_target_once":
        issues.append("original_coverage_mode_not_ordered_target_once")
    if len(target_ids) != 2:
        issues.append("frozen_target_count_not_two")
    if len(response.suggestions) != 1:
        issues.append("response_record_count_not_one")
    canonical_edges: list[dict[str, Any]] = []
    raw_record: dict[str, Any] | None = None
    if len(response.suggestions) == 1:
        suggestion = response.suggestions[0]
        raw_record = suggestion.model_dump(mode="json")
        source = suggestion.source_candidate_id
        target = suggestion.target_candidate_id
        endpoint_set = {source, str(target)}
        if target is None:
            issues.append("missing_target")
        elif endpoint_set != target_ids:
            issues.append("endpoint_set_does_not_equal_frozen_targets")
        if source == target:
            issues.append("self_edge")
        if source not in candidate_ids or target not in candidate_ids:
            issues.append("candidate_outside_whitelist")
        if (
            not suggestion.evidence_ids
            or not set(suggestion.evidence_ids).issubset(evidence_ids)
        ):
            issues.append("evidence_outside_whitelist")
        if suggestion.decision != "distinct_sample":
            issues.append("relation_is_not_distinct_sample")
        if (
            RELATION_SYMMETRY_REGISTRY.get(suggestion.decision)
            != "symmetric"
        ):
            issues.append("relation_not_registry_symmetric")
        if not issues and target is not None:
            candidate_a, candidate_b = sorted((source, target))
            canonical_edges.append(
                {
                    "relation_domain": payload["pack_kind"],
                    "candidate_a": candidate_a,
                    "candidate_b": candidate_b,
                    "decision": suggestion.decision,
                    "evidence_ids": sorted(set(suggestion.evidence_ids)),
                    "confidence": suggestion.confidence,
                    "reason": suggestion.reason,
                    "provider_source_candidate_id": source,
                    "provider_target_candidate_id": target,
                    "raw_record_index": 0,
                    "raw_record_sha256": _canonical_json_hash(raw_record),
                    "coverage_mode_applied": "unordered_pair_exact",
                    "policy_version": TWO_NODE_COVERAGE_POLICY_VERSION,
                    "semantic_relation_changed": False,
                    "reason_information_dropped": False,
                }
            )
    coverage_payload = {
        "original_coverage_mode": coverage["coverage_mode"],
        "coverage_mode_applied": "unordered_pair_exact",
        "target_ids": sorted(target_ids),
        "expected_pair_count": 1,
        "covered_pair_count": len(canonical_edges),
        "policy_version": TWO_NODE_COVERAGE_POLICY_VERSION,
    }
    return {
        "policy_version": TWO_NODE_COVERAGE_POLICY_VERSION,
        "eligible": not issues,
        "issues": issues,
        "raw_record": raw_record,
        "canonical_edges": canonical_edges,
        "canonical_edge_sha256": (
            _canonical_json_hash(canonical_edges) if not issues else None
        ),
        "coverage": coverage_payload,
        "coverage_sha256": _canonical_json_hash(coverage_payload),
        "semantic_relation_changed": False if not issues else None,
        "reason_information_dropped": False if not issues else None,
    }


def _runtime_context(pack: dict[str, Any]) -> TaskContext:
    task_type = (
        TaskType.LITERATURE_SAMPLE_RELATION_RESOLUTION
        if pack["pack_kind"] in {"sample_identity", "sample_relation"}
        else TaskType.LITERATURE_METHOD_MEASUREMENT_LINKAGE
    )
    return TaskContext(
        task_type=task_type,
        complexity=TaskComplexity.COMPLEX,
        document_id=DOCUMENT_ID,
        input_token_estimate=1,
        has_cross_page_context=len(pack["context_pack_ids"]) > 1,
        has_cross_table_context=bool(pack["table_ids"]),
        has_multiple_candidate_links=True,
        has_ambiguous_fields=True,
        risk_level=RiskLevel.MEDIUM,
        human_review_required=True,
        metadata={
            "explicit_thinking_mode": "disabled",
            "max_output_tokens_override": 8192,
            "stage3b_relation_pack": True,
            "strict_no_recovery": True,
        },
    )


def _runtime_messages(settings: Settings, pack: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": _prompt(settings)},
        {
            "role": "user",
            "content": json.dumps(pack, ensure_ascii=False, sort_keys=True),
        },
    ]


def _runtime_request(
    *,
    executor: Any,
    settings: Settings,
    pack: dict[str, Any],
) -> tuple[TaskContext, list[dict[str, str]], dict[str, Any], str]:
    context = _runtime_context(pack)
    messages = _runtime_messages(settings, pack)
    decision = executor.router.route(context)
    request = build_provider_request(
        decision,
        _with_response_schema(messages, RelationPackResponse),
    )
    cache_key = executor.resolve_cache_key(
        context=context,
        messages=messages,
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
    )
    return context, messages, request, cache_key


def _validate_stage3a(stage3a_dir: Path, stage4_dir: Path) -> None:
    validation = validate_stage3a_artifact_set(stage3a_dir)
    if not validation.get("valid"):
        raise Stage3BR4ExecutionError("Stage 3A artifact set is not valid")
    for filename, expected in APPROVED_STAGE3A_SHA256.items():
        if _sha256_file(stage3a_dir / filename) != expected:
            raise Stage3BR4ExecutionError(f"Stage 3A hash changed: {filename}")
    candidates = _read_jsonl(stage3a_dir / "extraction_candidates.jsonl")
    if len(candidates) != 629:
        raise Stage3BR4ExecutionError("Stage 3A candidate count changed")
    coverage = _read_json(stage3a_dir / "extraction_coverage.json")
    if coverage.get("missed_evidence_ids") != []:
        raise Stage3BR4ExecutionError("Stage 3A missed evidence changed")
    final = _read_json(
        stage4_dir / "stage3a_completeness_repair_wave_8aad_final_report.json"
    )
    if (
        final.get("formal_measurement_orphan_count") != 0
        or (final.get("resume_proof") or {}).get("new_billable_calls") != 0
    ):
        raise Stage3BR4ExecutionError("Stage 3A final/resume gate changed")


def _dependency_graph(
    *,
    plan_dir: Path,
    packs: list[dict[str, Any]],
    contracts: list[dict[str, Any]],
) -> dict[str, Any]:
    measurement_rows = {
        str(row["candidate_id"]): row
        for row in _read_jsonl(plan_dir / "stage3b_measurement_linkage_precheck.jsonl")
    }
    deterministic_candidate_to_canonical: dict[str, str] = {}
    for filename, key in (
        ("stage3b_sample_candidate_preparse.jsonl", "canonical_sample_id"),
        ("stage3b_method_candidate_preparse.jsonl", "canonical_test_method_id"),
    ):
        for row in _read_jsonl(plan_dir / filename):
            canonical_id = row.get(key)
            if canonical_id:
                deterministic_candidate_to_canonical[str(row["candidate_id"])] = str(
                    canonical_id
                )
    target_owners: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    for pack, contract in zip(packs, contracts, strict=True):
        pack_id = str(pack["pack_id"])
        for target in pack["target_candidate_ids"]:
            target = str(target)
            if target in target_owners:
                raise Stage3BR4ExecutionError(
                    f"target appears in multiple relation packs: {target}"
                )
            target_owners[target] = pack_id
        candidate_ids = {str(value) for value in pack["candidate_ids"]}
        option_check: list[dict[str, Any]] = []
        if pack["pack_kind"] == "measurement_linkage":
            for target in pack["target_candidate_ids"]:
                precheck = measurement_rows[str(target)]
                dependency_types = precheck.get("dependency_candidate_types") or {}
                explicit_sample_options = {
                    str(value)
                    for value, candidate_type in dependency_types.items()
                    if candidate_type == "sample_mention"
                }
                explicit_method_options = {
                    str(value)
                    for value, candidate_type in dependency_types.items()
                    if candidate_type == "test_method"
                }
                discovered_sample_options = {
                    str(value)
                    for value in precheck.get("sample_candidate_ids") or []
                }
                discovered_method_options = {
                    str(value)
                    for value in precheck.get("test_method_candidate_ids") or []
                }
                options = (
                    explicit_sample_options or discovered_sample_options
                ) | (
                    explicit_method_options or discovered_method_options
                )
                unresolved_options = {
                    value
                    for value in options
                    if value not in deterministic_candidate_to_canonical
                }
                deterministic_ids = {
                    deterministic_candidate_to_canonical[value]
                    for value in options
                    if value in deterministic_candidate_to_canonical
                }
                allowed_canonical_ids = {
                    str(value)
                    for value in (
                        list(pack["allowed_canonical_sample_ids"])
                        + list(pack["allowed_canonical_test_method_ids"])
                    )
                }
                if (
                    not unresolved_options.issubset(candidate_ids)
                    or not deterministic_ids.issubset(allowed_canonical_ids)
                ):
                    raise Stage3BR4ExecutionError(
                        f"{pack_id}: measurement candidate options are incomplete"
                    )
                option_check.append(
                    {
                        "candidate_id": target,
                        "frozen_candidate_options": sorted(options),
                        "unresolved_candidate_options_in_request": sorted(
                            unresolved_options
                        ),
                        "deterministic_canonical_options_in_request": sorted(
                            deterministic_ids
                        ),
                        "all_options_in_request": True,
                        "future_canonical_id_required_by_request": False,
                    }
                )
        rows.append(
            {
                "pack_id": pack_id,
                "pack_kind": pack["pack_kind"],
                "request_sha256": contract["canonical_request_sha256"],
                "cache_key": contract["cache_key"],
                "target_candidate_ids": pack["target_candidate_ids"],
                "allowed_candidate_ids_sha256": _canonical_json_hash(
                    sorted(candidate_ids)
                ),
                "allowed_evidence_ids_sha256": _canonical_json_hash(
                    pack["allowed_evidence_ids"]
                ),
                "allowed_canonical_sample_ids": pack[
                    "allowed_canonical_sample_ids"
                ],
                "allowed_canonical_test_method_ids": pack[
                    "allowed_canonical_test_method_ids"
                ],
                "dependencies": [
                    "frozen_stage3a_artifacts",
                    "python_deterministic_preparse",
                    "frozen_candidate_and_canonical_id_sets",
                ],
                "same_wave_llm_output_dependencies": [],
                "measurement_option_checks": option_check,
                "pending_request_immutable_after_result": True,
            }
        )
    return {
        "version": "stage3b-r4-readonly-dependency-graph-v1",
        "document_id": DOCUMENT_ID,
        "plan_revision": PLAN_REVISION,
        "pack_count": len(rows),
        "target_count": len(target_owners),
        "same_wave_output_dependency_count": 0,
        "sample_family_results_mutate_pending_requests": False,
        "all_requests_read_only": True,
        "provider_gate": "passed",
        "packs": rows,
    }


def _preflight(
    *,
    settings: Settings,
    plan_dir: Path,
    run_dir: Path,
    stage3a_dir: Path,
    stage4_dir: Path,
    require_initial_ledger: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    for filename, expected in APPROVED_SHA256.items():
        if _sha256_file(plan_dir / filename) != expected:
            raise Stage3BR4ExecutionError(f"approved plan hash changed: {filename}")
    _validate_stage3a(stage3a_dir, stage4_dir)
    proposal = _read_json(plan_dir / "stage3b_zero_call_proposal.json")
    packs = _read_jsonl(plan_dir / "stage3b_relation_packs.jsonl")
    contracts = cast(list[dict[str, Any]], proposal["request_contracts"])
    if (
        len(packs) != 43
        or len(contracts) != 43
        or proposal.get("canonical_request_set_sha256")
        != APPROVED_REQUEST_SET_SHA256
        or Counter(str(pack["pack_kind"]) for pack in packs)
        != Counter(
            {
                "sample_identity": 7,
                "sample_relation": 5,
                "method_identity": 20,
                "measurement_linkage": 5,
                "procedure_linkage": 6,
            }
        )
    ):
        raise Stage3BR4ExecutionError("approved relation execution set changed")
    routed = _execution_settings(settings, plan_dir).model_copy(
        update={"aquapu_allow_real_api": True}
    )
    no_call_executor = create_routed_executor(
        routed,
        provider=_FailClosedNoCallProvider(),
    )
    request_hashes: list[str] = []
    cache_keys: list[str] = []
    for pack, frozen in zip(packs, contracts, strict=True):
        recomputed, planned_request = _request_contract(
            settings=routed,
            revision_dir=plan_dir,
            payload=pack,
        )
        if recomputed != frozen:
            raise Stage3BR4ExecutionError(
                f"{pack['pack_id']}: frozen request contract changed"
            )
        _, _, runtime_request, runtime_cache_key = _runtime_request(
            executor=no_call_executor,
            settings=routed,
            pack=pack,
        )
        if (
            _payload_hash(planned_request) != frozen["canonical_request_sha256"]
            or _payload_hash(runtime_request) != frozen["canonical_request_sha256"]
            or runtime_cache_key != frozen["cache_key"]
        ):
            raise Stage3BR4ExecutionError(
                f"{pack['pack_id']}: runtime request/cache identity changed"
            )
        request_hashes.append(str(frozen["canonical_request_sha256"]))
        cache_keys.append(str(frozen["cache_key"]))
    if (
        _canonical_json_hash(request_hashes) != APPROVED_REQUEST_SET_SHA256
        or len(set(request_hashes)) != 43
        or len(set(cache_keys)) != 43
    ):
        raise Stage3BR4ExecutionError("canonical request/cache set mismatch")
    dependency = _dependency_graph(
        plan_dir=plan_dir,
        packs=packs,
        contracts=contracts,
    )
    if dependency["same_wave_output_dependency_count"] != 0:
        raise Stage3BR4ExecutionError("same-wave output dependency detected")
    coverage_sidecar = _coverage_contracts(packs=packs, contracts=contracts)
    coverage_rows = cast(
        list[dict[str, Any]], coverage_sidecar["contracts"]
    )
    if (
        len(coverage_rows) != 43
        or len({str(row["pack_id"]) for row in coverage_rows}) != 43
        or any(
            row["canonical_request_sha256"]
            != contract["canonical_request_sha256"]
            or row["cache_key"] != contract["cache_key"]
            or row["metadata_changes_request_identity"] is not False
            for row, contract in zip(coverage_rows, contracts, strict=True)
        )
    ):
        raise Stage3BR4ExecutionError("coverage sidecar identity scan failed")
    current_usage = _ledger_usage(stage4_dir / "billable_budget_ledger.json")
    if require_initial_ledger and current_usage != APPROVED_BASELINE:
        raise Stage3BR4ExecutionError("approved execution ledger baseline changed")
    if any(
        current_usage[key] > APPROVED_CAPS[key]
        for key in ("provider_calls", "input_tokens", "output_tokens")
    ):
        raise Stage3BR4ExecutionError("approved cumulative budget already exceeded")
    for path in (
        stage3a_dir / "run.lock",
        plan_dir.parent.parent / "run.lock",
        run_dir / "run.lock",
    ):
        if path.exists():
            raise Stage3BR4ExecutionError(f"active run lock exists: {path}")
    _write_once(run_dir / DEPENDENCY_FILENAME, dependency)
    _write_once(run_dir / COVERAGE_SIDECAR_FILENAME, coverage_sidecar)
    if _sha256_file(run_dir / DEPENDENCY_FILENAME) != (
        APPROVED_DEPENDENCY_GRAPH_SHA256
    ):
        raise Stage3BR4ExecutionError("approved dependency graph changed")
    preflight = {
        "version": "stage3b-r4-execution-preflight-v1",
        "document_id": DOCUMENT_ID,
        "status": "passed",
        "approved_sha256": APPROVED_SHA256,
        "approved_stage3a_sha256": APPROVED_STAGE3A_SHA256,
        "canonical_request_set_sha256": APPROVED_REQUEST_SET_SHA256,
        "ledger": current_usage,
        "caps": APPROVED_CAPS,
        "pack_count": 43,
        "route_distribution": {"pro_disabled": 43},
        "same_wave_output_dependency_count": 0,
        "dependency_graph_sha256": _sha256_file(run_dir / DEPENDENCY_FILENAME),
        "provider_calls_during_preflight": 0,
    }
    if (run_dir / PREFLIGHT_FILENAME).is_file():
        frozen_preflight = _read_json(run_dir / PREFLIGHT_FILENAME)
        for key in (
            "approved_sha256",
            "approved_stage3a_sha256",
            "canonical_request_set_sha256",
            "pack_count",
            "route_distribution",
            "same_wave_output_dependency_count",
            "dependency_graph_sha256",
            "provider_calls_during_preflight",
        ):
            if frozen_preflight.get(key) != preflight.get(key):
                raise Stage3BR4ExecutionError(
                    f"original preflight lineage changed: {key}"
                )
    else:
        _write_once(run_dir / PREFLIGHT_FILENAME, preflight)
    pairwise_preflight = {
        "version": "stage3b-r4-pairwise-coverage-preflight-v1",
        "document_id": DOCUMENT_ID,
        "status": "passed",
        "coverage_policy_version": PAIRWISE_POLICY_VERSION,
        "symmetry_registry_version": SYMMETRY_REGISTRY_VERSION,
        "coverage_sidecar_sha256": _sha256_file(
            run_dir / COVERAGE_SIDECAR_FILENAME
        ),
        "coverage_mode_counts": coverage_sidecar["coverage_mode_counts"],
        "pack_count": len(coverage_rows),
        "request_identity_unchanged": True,
        "provider_calls": 0,
    }
    _write_once(run_dir / PAIRWISE_PREFLIGHT_FILENAME, pairwise_preflight)
    preflight["coverage_sidecar_sha256"] = pairwise_preflight[
        "coverage_sidecar_sha256"
    ]
    preflight["coverage_mode_counts"] = coverage_sidecar[
        "coverage_mode_counts"
    ]
    return packs, contracts, preflight


def _write_fast_recovery_approval(run_dir: Path) -> None:
    payload = {
        "version": "stage3b-r4-fast-recovery-approval-v1",
        "document_id": DOCUMENT_ID,
        "scope": "stage3b_r4_completion_only",
        "approved_baseline": {
            "provider_calls": 459,
            "input_tokens": 7_303_066,
            "output_tokens": 1_810_483,
            "cache_hits": 170,
        },
        "cumulative_hard_limits": APPROVED_CAPS,
        "legacy_transport_retry_pool": {
            "used": 3,
            "limit": 3,
            "preserved": True,
        },
        "transport_retry_v2_reserve": {
            "limit": 20,
            "reset_legacy_pool": False,
        },
        "max_cumulative_transport_attempts_per_unit": 4,
        "independent_pack_continuation_policy": (
            "independent-pack-continuation-policy-v1"
        ),
        "transport_retry_policy": "transport-retry-policy-v2",
        "two_node_adjudication_sha256": (
            "bc4c43c8652433ccc93c088831319d79a263201c92891f73b69e1e7153ec0830"
        ),
        "two_node_overlay_sha256": (
            "fc38f6a4afaead3504809490eabfafeebd0bd472b4b5926c5c3c6ca020951b09"
        ),
        "stage3c_review_workbook_authorized": False,
    }
    _write_once(run_dir / FAST_RECOVERY_APPROVAL_FILENAME, payload)


class _FailClosedNoCallProvider:
    last_call_metrics: Any = None

    def generate_routed(self, *_args: Any, **_kwargs: Any) -> str:
        raise Stage3BR4ExecutionError("provider call prohibited during preflight")


def _result_path(run_dir: Path, pack_id: str) -> Path:
    return run_dir / "relation_results" / f"{pack_id}.json"


def _load_valid_result(
    *,
    path: Path,
    pack: dict[str, Any],
    contract: dict[str, Any],
    coverage: dict[str, Any],
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    envelope = _read_json(path)
    if (
        envelope.get("pack_id") != pack["pack_id"]
        or envelope.get("canonical_request_sha256")
        != contract["canonical_request_sha256"]
        or envelope.get("cache_key") != contract["cache_key"]
        or envelope.get("base_validator_version", envelope.get("validator_version"))
        != contract["validator_version"]
        or envelope.get("coverage_policy_version") != PAIRWISE_POLICY_VERSION
        or envelope.get("symmetry_registry_version")
        != SYMMETRY_REGISTRY_VERSION
        or envelope.get("coverage_mode") != coverage["coverage_mode"]
    ):
        raise Stage3BR4ExecutionError(f"{pack['pack_id']}: saved result identity changed")
    response = RelationPackResponse.model_validate(envelope["response"])
    canonical_edges = validate_relation_response_with_coverage(
        response=response,
        payload=pack,
        coverage=coverage,
    )
    if envelope.get("canonical_relation_edges", []) != canonical_edges:
        raise Stage3BR4ExecutionError(
            f"{pack['pack_id']}: canonical relation edges changed"
        )
    capture = envelope.get("raw_capture") or {}
    capture_path = Path(str(capture.get("artifact_path") or ""))
    if not capture_path.is_file():
        raise Stage3BR4ExecutionError(f"{pack['pack_id']}: raw capture missing")
    raw = load_verified_raw_capture(capture_path)
    if raw.get("raw_content_sha256") != capture.get("raw_content_sha256"):
        raise Stage3BR4ExecutionError(f"{pack['pack_id']}: raw capture hash changed")
    return envelope


def _identity(pack: dict[str, Any], contract: dict[str, Any]) -> RequestIdentity:
    return RequestIdentity(
        canonical_request_sha256=str(contract["canonical_request_sha256"]),
        cache_key=str(contract["cache_key"]),
        dependency_hash=_canonical_json_hash(pack),
        model_name=str(contract["model_name"]),
        model_tier=str(contract["model_tier"]),
        thinking_mode=str(contract["thinking_mode"]),
        reasoning_effort=contract.get("reasoning_effort"),
        configured_max_output_tokens=int(contract["configured_max_output_tokens"]),
    )


def _write_success_cache(
    *,
    path: Path,
    content: str,
    response: RelationPackResponse,
    result: Any,
    contract: dict[str, Any],
    capture: dict[str, Any],
    coverage: dict[str, Any],
    canonical_edges: list[dict[str, Any]],
) -> None:
    multi_reason_folded = any(
        edge.get("normalization_policy")
        == SYMMETRIC_MULTI_REASON_POLICY_VERSION
        for edge in canonical_edges
    )
    two_node_coverage_applied = any(
        edge.get("policy_version") == TWO_NODE_COVERAGE_POLICY_VERSION
        for edge in canonical_edges
    )
    payload = {
        "version": "stage3b-r4-success-cache-v1",
        "content": content,
        "parsed_result": response.model_dump(mode="json"),
        "provider_provenance": [
            item.model_dump(mode="json") for item in result.provider_provenance
        ],
        "canonical_request_sha256": contract["canonical_request_sha256"],
        "cache_key": contract["cache_key"],
        "prompt_version": contract["prompt_version"],
        "schema_version": contract["schema_version"],
        "routing_policy_version": contract["routing_policy_version"],
        "model_name": contract["model_name"],
        "model_tier": contract["model_tier"],
        "thinking_mode": contract["thinking_mode"],
        "base_validator_version": contract["validator_version"],
        "validator_version": (
            f"{contract['validator_version']}+{PAIRWISE_POLICY_VERSION}"
            + (
                f"+{SYMMETRIC_MULTI_REASON_POLICY_VERSION}"
                if multi_reason_folded
                else (
                    f"+{TWO_NODE_COVERAGE_POLICY_VERSION}"
                    if two_node_coverage_applied
                    else ""
                )
            )
        ),
        "coverage_policy_version": PAIRWISE_POLICY_VERSION,
        "symmetry_registry_version": SYMMETRY_REGISTRY_VERSION,
        "coverage_mode": coverage["coverage_mode"],
        "canonical_relation_edges": canonical_edges,
        "normalization_policy": (
            SYMMETRIC_MULTI_REASON_POLICY_VERSION
            if multi_reason_folded
            else (
                TWO_NODE_COVERAGE_POLICY_VERSION
                if two_node_coverage_applied
                else None
            )
        ),
        "raw_capture": capture,
    }
    _write_json(path, payload)


def _execution_report(
    *,
    status: str,
    run_dir: Path,
    checkpoint: dict[str, Any],
    stage4_dir: Path,
    failure: dict[str, Any] | None = None,
) -> dict[str, Any]:
    plan_dir = run_dir.parent / PLAN_REVISION
    planned_ids = [
        str(row["pack_id"])
        for row in _read_jsonl(plan_dir / "stage3b_relation_packs.jsonl")
    ]
    results = [
        _read_json(path)
        for path in sorted((run_dir / "relation_results").glob("*.json"))
    ]
    usage = _ledger_usage(stage4_dir / "billable_budget_ledger.json")
    pack_statuses = {pack_id: "not_attempted" for pack_id in planned_ids}
    for pack_id, rows in (checkpoint.get("attempt_history") or {}).items():
        if rows and rows[-1].get("status") == "failed":
            pack_statuses[str(pack_id)] = "provider_failed_validation"
    for pack_id, row in (checkpoint.get("blocked_packs") or {}).items():
        pack_statuses[str(pack_id)] = str(row["status"])
    for row in results:
        pack_statuses[str(row["pack_id"])] = str(row["status"])
    raw_attempts = [
        row
        for rows in (checkpoint.get("attempt_history") or {}).values()
        for row in rows
        if (row.get("raw_capture") or {}).get("artifact_path")
    ]
    report = {
        "version": "stage3b-r4-execution-report-v1",
        "document_id": DOCUMENT_ID,
        "status": status,
        "pack_count": 43,
        "completed_count": len(results),
        "completed_pack_ids": sorted(str(row["pack_id"]) for row in results),
        "pack_statuses": pack_statuses,
        "raw_capture_count": len(raw_attempts),
        "provider_attempts_with_final_content": len(raw_attempts),
        "raw_capture_coverage": (
            f"{len(raw_attempts)}/"
            f"{sum(len(rows) for rows in (checkpoint.get('attempt_history') or {}).values())}"
        ),
        "cache_hits": int(checkpoint.get("cache_hits") or 0),
        "transport_retry_pool": checkpoint["transport_retry_pool"],
        "transport_retry_v2_pool": checkpoint.get(
            "transport_retry_v2_pool",
            {"used": 0, "limit": 20, "remaining": 20},
        ),
        "attempt_count": sum(
            len(rows) for rows in (checkpoint.get("attempt_history") or {}).values()
        ),
        "cumulative_usage": usage,
        "usage_delta": {
            key: usage[key] - APPROVED_BASELINE[key]
            for key in ("provider_calls", "input_tokens", "output_tokens")
        },
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "failure": failure,
        "provider_reconciliation_started": False,
        "stage3c_started": False,
        "review_started": False,
        "workbook_started": False,
    }
    _write_json(run_dir / EXECUTION_REPORT_FILENAME, report)
    return report


def write_output_contract_repair_proposal(
    *,
    settings: Settings,
    document_id: str,
) -> dict[str, Any]:
    """Diagnose the first fail-closed response without making a provider call."""

    if document_id != DOCUMENT_ID:
        raise Stage3BR4ExecutionError("repair proposal is document-specific")
    root = settings.literature_v2_stage3b_root / "real" / document_id / "revisions"
    plan_dir = root / PLAN_REVISION
    run_dir = root / RUN_REVISION
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / document_id
    )
    checkpoint = _read_json(run_dir / CHECKPOINT_FILENAME)
    attempts = checkpoint.get("attempt_history") or {}
    if list(attempts) != ["RPACK-76C574FFFAFA9B2C"]:
        raise Stage3BR4ExecutionError("unexpected failure set for repair proposal")
    [attempt] = attempts["RPACK-76C574FFFAFA9B2C"]
    capture = attempt.get("raw_capture") or {}
    capture_path = Path(str(capture.get("artifact_path") or ""))
    raw = load_verified_raw_capture(capture_path)
    packs = _read_jsonl(plan_dir / "stage3b_relation_packs.jsonl")
    pack = next(
        row for row in packs if row["pack_id"] == "RPACK-76C574FFFAFA9B2C"
    )
    response = RelationPackResponse.model_validate_json(raw["raw_final_content"])
    target_ids = {str(value) for value in pack["target_candidate_ids"]}
    source_ids = {row.source_candidate_id for row in response.suggestions}
    response_target_ids = {
        str(row.target_candidate_id)
        for row in response.suggestions
        if row.target_candidate_id
    }
    node_coverage = source_ids | response_target_ids
    allowed_candidates = {str(value) for value in pack["candidate_ids"]}
    allowed_evidence = {str(value) for value in pack["allowed_evidence_ids"]}
    pair_keys = [
        tuple(sorted((row.source_candidate_id, str(row.target_candidate_id))))
        for row in response.suggestions
        if row.target_candidate_id
    ]
    whitelist_valid = all(
        row.source_candidate_id in allowed_candidates
        and row.target_candidate_id in allowed_candidates
        and bool(row.evidence_ids)
        and set(row.evidence_ids).issubset(allowed_evidence)
        for row in response.suggestions
    )
    proposal = {
        "version": "stage3b-r4-output-contract-repair-proposal-v1",
        "document_id": DOCUMENT_ID,
        "status": "awaiting_explicit_approval",
        "failure_pack_id": pack["pack_id"],
        "lineage": {
            "stage3b_proposal_sha256": APPROVED_SHA256[
                "stage3b_zero_call_proposal.json"
            ],
            "canonical_request_sha256": attempt["canonical_request_sha256"],
            "cache_key": attempt["cache_key"],
            "raw_capture_artifact_sha256": capture["artifact_sha256"],
            "raw_content_sha256": capture["raw_content_sha256"],
            "checkpoint_sha256": _sha256_file(run_dir / CHECKPOINT_FILENAME),
        },
        "diagnosis": {
            "pydantic_response_schema_valid": True,
            "whitelist_valid": whitelist_valid,
            "suggestion_count": len(response.suggestions),
            "target_count": len(target_ids),
            "source_position_coverage": sorted(source_ids & target_ids),
            "source_position_missing": sorted(target_ids - source_ids),
            "relation_graph_node_coverage": sorted(node_coverage & target_ids),
            "relation_graph_node_missing": sorted(target_ids - node_coverage),
            "unique_pair_count": len(set(pair_keys)),
            "duplicate_pair_count": len(pair_keys) - len(set(pair_keys)),
            "decisions": dict(
                Counter(row.decision for row in response.suggestions)
            ),
            "failure_reason": "validator_required_every_target_as_source",
            "provider_finish_reason": raw.get("finish_reason"),
            "provider_usage": raw.get("provider_usage"),
        },
        "proposed_policy": {
            "name": "pairwise-relation-coverage-policy-v1",
            "scope": ["sample_identity", "sample_relation"],
            "zero_call_revalidation_only": True,
            "requirements": [
                "response schema remains valid",
                "every relation endpoint is in the frozen candidate whitelist",
                "every non-unresolved relation has pack-bound evidence",
                "all target candidates appear in the source-or-target node union",
                "unordered same_sample/distinct_sample pairs are unique",
                "directed alias/variant/control relations retain orientation",
                "no unknown, missing, or self relation endpoint",
            ],
            "does_not_change_provider_content": True,
            "does_not_change_semantic_decisions": True,
            "current_response_eligible": (
                whitelist_valid
                and node_coverage.issuperset(target_ids)
                and len(pair_keys) == len(set(pair_keys))
                and all(
                    row.decision == "distinct_sample"
                    for row in response.suggestions
                )
            ),
        },
        "conditional_resume_plan": {
            "current_pack_provider_replay_required": False,
            "remaining_frozen_pack_count": 42,
            "remaining_request_sha_and_cache_keys_unchanged": True,
            "transport_retry_pool": checkpoint["transport_retry_pool"],
            "provider_calls_authorized_now": 0,
        },
        "current_usage": _ledger_usage(
            stage4_dir / "billable_budget_ledger.json"
        ),
        "approved_caps": APPROVED_CAPS,
        "stage3b_valid": False,
        "stage3b_reconciliation_started": False,
        "stage3c_started": False,
    }
    _write_once(run_dir / OUTPUT_CONTRACT_REPAIR_FILENAME, proposal)
    _execution_report(
        status="failed_closed_repair_proposal_required",
        run_dir=run_dir,
        checkpoint=checkpoint,
        stage4_dir=stage4_dir,
        failure={
            "pack_id": pack["pack_id"],
            "error_type": "Stage3BPlanningError",
            "error": "relation response target coverage changed",
            "repair_proposal": (
                run_dir / OUTPUT_CONTRACT_REPAIR_FILENAME
            ).as_posix(),
        },
    )
    return {
        "status": proposal["status"],
        "proposal_path": (
            run_dir / OUTPUT_CONTRACT_REPAIR_FILENAME
        ).as_posix(),
        "proposal_sha256": _sha256_file(
            run_dir / OUTPUT_CONTRACT_REPAIR_FILENAME
        ),
        "current_response_eligible": proposal["proposed_policy"][
            "current_response_eligible"
        ],
        "provider_calls": 0,
    }


def apply_pairwise_relation_coverage_policy(
    *,
    settings: Settings,
    document_id: str,
) -> dict[str, Any]:
    """Revalidate the approved pairwise response without a provider call."""

    if document_id != DOCUMENT_ID:
        raise Stage3BR4ExecutionError("pairwise policy is document-specific")
    root = settings.literature_v2_stage3b_root / "real" / document_id / "revisions"
    plan_dir = root / PLAN_REVISION
    run_dir = root / RUN_REVISION
    stage3a_dir = settings.literature_v2_stage3a_root / "real" / document_id
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / document_id
    )
    if _sha256_file(run_dir / OUTPUT_CONTRACT_REPAIR_FILENAME) != (
        APPROVED_REPAIR_PROPOSAL_SHA256
    ):
        raise Stage3BR4ExecutionError("approved contract repair proposal changed")
    usage_before = _ledger_usage(stage4_dir / "billable_budget_ledger.json")
    expected_usage = {
        "provider_calls": 448,
        "input_tokens": 7_196_503,
        "output_tokens": 1_806_141,
        "cache_hits": 170,
    }
    if usage_before != expected_usage:
        raise Stage3BR4ExecutionError("pairwise revalidation ledger baseline changed")
    packs, contracts, preflight = _preflight(
        settings=settings,
        plan_dir=plan_dir,
        run_dir=run_dir,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
        require_initial_ledger=False,
    )
    sidecar = _read_json(run_dir / COVERAGE_SIDECAR_FILENAME)
    pack_index = next(
        index
        for index, pack in enumerate(packs)
        if pack["pack_id"] == PAIRWISE_PACK_ID
    )
    pack = packs[pack_index]
    contract = contracts[pack_index]
    coverage = _coverage_contract_for(
        sidecar=sidecar,
        pack_id=PAIRWISE_PACK_ID,
    )
    if (
        contract["canonical_request_sha256"] != PAIRWISE_REQUEST_SHA256
        or contract["cache_key"] != PAIRWISE_CACHE_KEY
        or coverage["coverage_mode"] != "unordered_pair_exact"
        or len(coverage["expected_unordered_pairs"]) != 3
    ):
        raise Stage3BR4ExecutionError("approved pairwise request/coverage changed")
    checkpoint_path = run_dir / CHECKPOINT_FILENAME
    checkpoint = _read_json(checkpoint_path)
    attempts = checkpoint.get("attempt_history") or {}
    if list(attempts) != [PAIRWISE_PACK_ID] or len(attempts[PAIRWISE_PACK_ID]) != 1:
        raise Stage3BR4ExecutionError("pairwise failure lineage changed")
    [failed_attempt] = attempts[PAIRWISE_PACK_ID]
    if failed_attempt.get("status") != "failed":
        raise Stage3BR4ExecutionError("pairwise failed attempt status changed")
    capture = cast(dict[str, Any], failed_attempt.get("raw_capture") or {})
    capture_path = Path(str(capture.get("artifact_path") or ""))
    if (
        capture.get("artifact_sha256") != PAIRWISE_RAW_ARTIFACT_SHA256
        or capture.get("raw_content_sha256") != PAIRWISE_RAW_CONTENT_SHA256
        or _sha256_file(capture_path) != PAIRWISE_RAW_ARTIFACT_SHA256
    ):
        raise Stage3BR4ExecutionError("approved pairwise raw capture changed")
    raw = load_verified_raw_capture(capture_path)
    if (
        raw.get("raw_content_sha256") != PAIRWISE_RAW_CONTENT_SHA256
        or raw.get("canonical_request_sha256") != PAIRWISE_REQUEST_SHA256
        or raw.get("cache_key") != PAIRWISE_CACHE_KEY
    ):
        raise Stage3BR4ExecutionError("pairwise raw response identity changed")
    response = RelationPackResponse.model_validate_json(
        str(raw["raw_final_content"])
    )
    stable_runs: list[dict[str, Any]] = []
    for run_number in range(1, 4):
        canonical_edges = validate_relation_response_with_coverage(
            response=response,
            payload=pack,
            coverage=coverage,
        )
        validation_payload = {
            "status": "valid",
            "pack_id": PAIRWISE_PACK_ID,
            "coverage_mode": "unordered_pair_exact",
            "expected_pairs": coverage["expected_unordered_pairs"],
            "canonical_relation_edges": canonical_edges,
            "raw_content_sha256": PAIRWISE_RAW_CONTENT_SHA256,
        }
        stable_runs.append(
            {
                "run": run_number,
                "validation_result_sha256": _canonical_json_hash(
                    validation_payload
                ),
                "canonical_relation_edge_sha256": _canonical_json_hash(
                    canonical_edges
                ),
                "raw_content_sha256": PAIRWISE_RAW_CONTENT_SHA256,
                "provider_calls": 0,
            }
        )
    if (
        len({row["validation_result_sha256"] for row in stable_runs}) != 1
        or len({row["canonical_relation_edge_sha256"] for row in stable_runs})
        != 1
    ):
        raise Stage3BR4ExecutionError("pairwise zero-call validation was unstable")
    result_artifact = {
        "version": "stage3b-r4-pairwise-response-revalidation-v1",
        "document_id": DOCUMENT_ID,
        "pack_id": PAIRWISE_PACK_ID,
        "status": "provider_completed_with_pairwise_coverage_v1",
        "coverage_policy_version": PAIRWISE_POLICY_VERSION,
        "symmetry_registry_version": SYMMETRY_REGISTRY_VERSION,
        "request_sha256": PAIRWISE_REQUEST_SHA256,
        "cache_key": PAIRWISE_CACHE_KEY,
        "raw_content_sha256": PAIRWISE_RAW_CONTENT_SHA256,
        "raw_artifact_sha256": PAIRWISE_RAW_ARTIFACT_SHA256,
        "expected_pairs": coverage["expected_unordered_pairs"],
        "canonical_relation_edges": canonical_edges,
        "canonical_relation_edge_sha256": stable_runs[0][
            "canonical_relation_edge_sha256"
        ],
        "stability_runs": stable_runs,
        "provider_calls": 0,
        "ledger_before": usage_before,
        "ledger_after": _ledger_usage(
            stage4_dir / "billable_budget_ledger.json"
        ),
        "prior_validation_failure_preserved": True,
    }
    _write_once(run_dir / PAIRWISE_REVALIDATION_FILENAME, result_artifact)
    if result_artifact["ledger_after"] != usage_before:
        raise Stage3BR4ExecutionError("ledger changed during pairwise revalidation")
    envelope = {
        "version": "stage3b-r4-relation-result-v1",
        "document_id": DOCUMENT_ID,
        "pack_id": PAIRWISE_PACK_ID,
        "pack_kind": pack["pack_kind"],
        "status": "provider_completed_with_pairwise_coverage_v1",
        "canonical_request_sha256": contract["canonical_request_sha256"],
        "cache_key": contract["cache_key"],
        "dependency_hash": _canonical_json_hash(pack),
        "prompt_version": contract["prompt_version"],
        "schema_version": contract["schema_version"],
        "routing_policy_version": contract["routing_policy_version"],
        "model_name": contract["model_name"],
        "model_tier": contract["model_tier"],
        "thinking_mode": contract["thinking_mode"],
        "base_validator_version": contract["validator_version"],
        "validator_version": (
            f"{contract['validator_version']}+{PAIRWISE_POLICY_VERSION}"
        ),
        "coverage_policy_version": PAIRWISE_POLICY_VERSION,
        "symmetry_registry_version": SYMMETRY_REGISTRY_VERSION,
        "coverage_mode": coverage["coverage_mode"],
        "normalization_policy": None,
        "semantic_fields_changed": False,
        "response": response.model_dump(mode="json"),
        "response_sha256": _canonical_json_hash(response.model_dump(mode="json")),
        "canonical_relation_edges": canonical_edges,
        "raw_capture": capture,
        "attempts": 1,
        "completed_at": raw["received_timestamp"],
        "prior_validation_failure_preserved": True,
        "pairwise_revalidation_sha256": _sha256_file(
            run_dir / PAIRWISE_REVALIDATION_FILENAME
        ),
    }
    _write_once(_result_path(run_dir, PAIRWISE_PACK_ID), envelope)
    routed = _execution_settings(settings, plan_dir)
    cache_payload = {
        "version": "stage3b-r4-success-cache-v1",
        "content": raw["raw_final_content"],
        "parsed_result": response.model_dump(mode="json"),
        "provider_provenance": [],
        "canonical_request_sha256": PAIRWISE_REQUEST_SHA256,
        "cache_key": PAIRWISE_CACHE_KEY,
        "prompt_version": contract["prompt_version"],
        "schema_version": contract["schema_version"],
        "routing_policy_version": contract["routing_policy_version"],
        "model_name": contract["model_name"],
        "model_tier": contract["model_tier"],
        "thinking_mode": contract["thinking_mode"],
        "base_validator_version": contract["validator_version"],
        "validator_version": (
            f"{contract['validator_version']}+{PAIRWISE_POLICY_VERSION}"
        ),
        "coverage_policy_version": PAIRWISE_POLICY_VERSION,
        "symmetry_registry_version": SYMMETRY_REGISTRY_VERSION,
        "coverage_mode": coverage["coverage_mode"],
        "canonical_relation_edges": canonical_edges,
        "normalization_policy": None,
        "raw_capture": capture,
    }
    _write_once(
        routed.deepseek_routing_cache_dir / f"{PAIRWISE_CACHE_KEY}.json",
        cache_payload,
    )
    completed = list(checkpoint.get("completed_pack_ids") or [])
    if PAIRWISE_PACK_ID not in completed:
        completed.append(PAIRWISE_PACK_ID)
    checkpoint["completed_pack_ids"] = completed
    checkpoint["last_completed_pack_id"] = PAIRWISE_PACK_ID
    checkpoint["last_completed_index"] = pack_index + 1
    checkpoint["pairwise_revalidation"] = {
        "status": "provider_completed_with_pairwise_coverage_v1",
        "artifact_sha256": _sha256_file(
            run_dir / PAIRWISE_REVALIDATION_FILENAME
        ),
        "coverage_sidecar_sha256": preflight["coverage_sidecar_sha256"],
        "provider_calls": 0,
    }
    checkpoint["cumulative_usage"] = usage_before
    _atomic_write_json(checkpoint_path, checkpoint)
    return {
        "status": "provider_completed_with_pairwise_coverage_v1",
        "pack_id": PAIRWISE_PACK_ID,
        "coverage_mode": coverage["coverage_mode"],
        "expected_pair_count": len(coverage["expected_unordered_pairs"]),
        "canonical_relation_edge_sha256": stable_runs[0][
            "canonical_relation_edge_sha256"
        ],
        "revalidation_sha256": _sha256_file(
            run_dir / PAIRWISE_REVALIDATION_FILENAME
        ),
        "coverage_sidecar_sha256": preflight["coverage_sidecar_sha256"],
        "coverage_mode_counts": preflight["coverage_mode_counts"],
        "provider_calls": 0,
        "ledger": usage_before,
    }


def write_pairwise_duplicate_repair_proposal(
    *,
    settings: Settings,
    document_id: str,
) -> dict[str, Any]:
    """Diagnose a reverse-duplicate response without changing its disposition."""

    if document_id != DOCUMENT_ID:
        raise Stage3BR4ExecutionError("pairwise repair is document-specific")
    root = settings.literature_v2_stage3b_root / "real" / document_id / "revisions"
    plan_dir = root / PLAN_REVISION
    run_dir = root / RUN_REVISION
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / document_id
    )
    checkpoint = _read_json(run_dir / CHECKPOINT_FILENAME)
    failed_pack_id = "RPACK-7914F8B602ADA637"
    [attempt] = (checkpoint.get("attempt_history") or {})[failed_pack_id]
    capture = cast(dict[str, Any], attempt["raw_capture"])
    raw_path = Path(str(capture["artifact_path"]))
    raw = load_verified_raw_capture(raw_path)
    response = RelationPackResponse.model_validate_json(
        str(raw["raw_final_content"])
    )
    packs = _read_jsonl(plan_dir / "stage3b_relation_packs.jsonl")
    pack = next(row for row in packs if row["pack_id"] == failed_pack_id)
    sidecar = _read_json(run_dir / COVERAGE_SIDECAR_FILENAME)
    coverage = _coverage_contract_for(sidecar=sidecar, pack_id=failed_pack_id)
    allowed_candidates = {str(value) for value in pack["candidate_ids"]}
    allowed_evidence = {str(value) for value in pack["allowed_evidence_ids"]}
    whitelist_valid = all(
        suggestion.source_candidate_id in allowed_candidates
        and suggestion.target_candidate_id in allowed_candidates
        and bool(suggestion.evidence_ids)
        and set(suggestion.evidence_ids).issubset(allowed_evidence)
        for suggestion in response.suggestions
    )
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for suggestion in response.suggestions:
        target = str(suggestion.target_candidate_id)
        key = (
            (suggestion.source_candidate_id, target)
            if suggestion.source_candidate_id < target
            else (target, suggestion.source_candidate_id)
        )
        grouped.setdefault(key, []).append(suggestion.model_dump(mode="json"))
    comparisons: list[dict[str, Any]] = []
    semantic_conflicts = 0
    for pair, rows in sorted(grouped.items()):
        decisions = sorted({str(row["decision"]) for row in rows})
        evidence_sets = {
            tuple(sorted(str(value) for value in row["evidence_ids"]))
            for row in rows
        }
        conflict = len(decisions) != 1 or len(evidence_sets) != 1
        semantic_conflicts += int(conflict)
        comparisons.append(
            {
                "candidate_a": pair[0],
                "candidate_b": pair[1],
                "directional_record_count": len(rows),
                "directions": [
                    [row["source_candidate_id"], row["target_candidate_id"]]
                    for row in rows
                ],
                "decisions": decisions,
                "evidence_sets": [list(values) for values in sorted(evidence_sets)],
                "semantic_conflict": conflict,
            }
        )
    proposal = {
        "version": "stage3b-r4-pairwise-reverse-duplicate-repair-proposal-v1",
        "document_id": DOCUMENT_ID,
        "status": "awaiting_explicit_approval",
        "failed_pack_id": failed_pack_id,
        "failure": "unordered pair duplicated/reversed",
        "coverage_policy_version": PAIRWISE_POLICY_VERSION,
        "symmetry_registry_version": SYMMETRY_REGISTRY_VERSION,
        "coverage_mode": coverage["coverage_mode"],
        "lineage": {
            "request_sha256": attempt["canonical_request_sha256"],
            "cache_key": attempt["cache_key"],
            "raw_content_sha256": capture["raw_content_sha256"],
            "raw_artifact_sha256": capture["artifact_sha256"],
            "coverage_sidecar_sha256": _sha256_file(
                run_dir / COVERAGE_SIDECAR_FILENAME
            ),
            "pairwise_first_pack_revalidation_sha256": _sha256_file(
                run_dir / PAIRWISE_REVALIDATION_FILENAME
            ),
        },
        "expected_unordered_pairs": coverage["expected_unordered_pairs"],
        "provider_directional_record_count": len(response.suggestions),
        "unique_unordered_pair_count": len(grouped),
        "reverse_duplicate_record_count": len(response.suggestions) - len(grouped),
        "semantic_conflict_count": semantic_conflicts,
        "candidate_evidence_whitelist_valid": whitelist_valid,
        "pair_comparisons": comparisons,
        "current_policy_disposition": "provider_failed_validation",
        "proposed_zero_call_option": {
            "policy_revision_required": True,
            "name": "symmetric-reverse-duplicate-collapse-policy-v1",
            "eligible_only_when": [
                "coverage mode is unordered_pair_exact",
                "relation is explicitly symmetric in frozen registry",
                "both directions have the same relation enum",
                "both directions have identical normalized evidence sets",
                "all endpoints and evidence remain pack-bound",
                "expected unordered pair set is exact after collapse",
            ],
            "action": (
                "preserve both provider records, emit one canonical symmetric "
                "edge per unordered pair, and record reverse-direction aliases"
            ),
            "provider_replay_required": False,
            "authorized_now": False,
        },
        "remaining_frozen_pack_count": 41,
        "provider_calls_during_diagnosis": 0,
        "current_usage": _ledger_usage(
            stage4_dir / "billable_budget_ledger.json"
        ),
        "transport_retry_pool": checkpoint["transport_retry_pool"],
        "stage3b_valid": False,
        "stage3b_reconciliation_started": False,
        "downstream_started": False,
    }
    _write_once(run_dir / PAIRWISE_DUPLICATE_REPAIR_FILENAME, proposal)
    return {
        "status": proposal["status"],
        "proposal_path": (
            run_dir / PAIRWISE_DUPLICATE_REPAIR_FILENAME
        ).as_posix(),
        "proposal_sha256": _sha256_file(
            run_dir / PAIRWISE_DUPLICATE_REPAIR_FILENAME
        ),
        "failed_pack_id": failed_pack_id,
        "reverse_duplicate_record_count": proposal[
            "reverse_duplicate_record_count"
        ],
        "semantic_conflict_count": semantic_conflicts,
        "provider_calls": 0,
        "ledger": proposal["current_usage"],
    }


def apply_symmetric_reverse_duplicate_fold(
    *,
    settings: Settings,
    document_id: str,
) -> dict[str, Any]:
    """Apply the approved strict fold gate, stopping on semantic differences."""

    if document_id != DOCUMENT_ID:
        raise Stage3BR4ExecutionError("symmetric fold is document-specific")
    root = settings.literature_v2_stage3b_root / "real" / document_id / "revisions"
    plan_dir = root / PLAN_REVISION
    run_dir = root / RUN_REVISION
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / document_id
    )
    bound_hashes = {
        run_dir / PAIRWISE_DUPLICATE_REPAIR_FILENAME: (
            APPROVED_REVERSE_DUPLICATE_PROPOSAL_SHA256
        ),
        run_dir / COVERAGE_SIDECAR_FILENAME: (
            APPROVED_COVERAGE_SIDECAR_SHA256
        ),
    }
    for path, expected in bound_hashes.items():
        if _sha256_file(path) != expected:
            raise Stage3BR4ExecutionError(f"approved fold lineage changed: {path.name}")
    first_revalidation = _read_json(run_dir / PAIRWISE_REVALIDATION_FILENAME)
    if (
        first_revalidation.get("canonical_relation_edge_sha256")
        != APPROVED_FIRST_CANONICAL_EDGE_SHA256
    ):
        raise Stage3BR4ExecutionError("first canonical edge lineage changed")
    for filename, expected in APPROVED_SHA256.items():
        if _sha256_file(plan_dir / filename) != expected:
            raise Stage3BR4ExecutionError(f"approved Stage3B plan changed: {filename}")
    proposal = _read_json(run_dir / PAIRWISE_DUPLICATE_REPAIR_FILENAME)
    failed_pack_id = "RPACK-7914F8B602ADA637"
    if proposal.get("failed_pack_id") != failed_pack_id:
        raise Stage3BR4ExecutionError("approved reverse-duplicate pack changed")
    ledger_before = _ledger_usage(stage4_dir / "billable_budget_ledger.json")
    expected_ledger = {
        "provider_calls": 449,
        "input_tokens": 7_230_085,
        "output_tokens": 1_807_051,
        "cache_hits": 170,
    }
    if ledger_before != expected_ledger:
        raise Stage3BR4ExecutionError("approved symmetric fold ledger changed")
    checkpoint = _read_json(run_dir / CHECKPOINT_FILENAME)
    [attempt] = (checkpoint.get("attempt_history") or {})[failed_pack_id]
    capture = cast(dict[str, Any], attempt["raw_capture"])
    if (
        capture["raw_content_sha256"]
        != proposal["lineage"]["raw_content_sha256"]
        or capture["artifact_sha256"]
        != proposal["lineage"]["raw_artifact_sha256"]
        or attempt["canonical_request_sha256"]
        != proposal["lineage"]["request_sha256"]
        or attempt["cache_key"] != proposal["lineage"]["cache_key"]
    ):
        raise Stage3BR4ExecutionError("reverse-duplicate raw/request lineage changed")
    raw = load_verified_raw_capture(Path(str(capture["artifact_path"])))
    response = RelationPackResponse.model_validate_json(
        str(raw["raw_final_content"])
    )
    packs = _read_jsonl(plan_dir / "stage3b_relation_packs.jsonl")
    pack = next(row for row in packs if row["pack_id"] == failed_pack_id)
    sidecar = _read_json(run_dir / COVERAGE_SIDECAR_FILENAME)
    coverage = _coverage_contract_for(sidecar=sidecar, pack_id=failed_pack_id)
    stability_runs: list[dict[str, Any]] = []
    evaluations: list[dict[str, Any]] = []
    for run_number in range(1, 4):
        evaluation = evaluate_symmetric_reverse_duplicate_fold(
            response=response,
            payload=pack,
            coverage=coverage,
        )
        evaluations.append(evaluation)
        stability_runs.append(
            {
                "run": run_number,
                "evaluation_sha256": _canonical_json_hash(evaluation),
                "canonical_edge_sha256": evaluation["canonical_edge_sha256"],
                "raw_content_sha256": capture["raw_content_sha256"],
                "request_sha256": attempt["canonical_request_sha256"],
                "cache_key": attempt["cache_key"],
                "provider_calls": 0,
            }
        )
    if len({row["evaluation_sha256"] for row in stability_runs}) != 1:
        raise Stage3BR4ExecutionError("symmetric fold evaluation was unstable")
    [evaluation, _, _] = evaluations
    status = (
        "provider_completed_with_symmetric_reverse_fold_v1"
        if evaluation["eligible"]
        else "semantic_conflict_fail_closed"
    )
    artifact = {
        "version": "stage3b-r4-symmetric-reverse-fold-adjudication-v1",
        "document_id": DOCUMENT_ID,
        "pack_id": failed_pack_id,
        "status": status,
        "normalization_policy": SYMMETRIC_FOLD_POLICY_VERSION,
        "coverage_policy_version": PAIRWISE_POLICY_VERSION,
        "symmetry_registry_version": SYMMETRY_REGISTRY_VERSION,
        "raw_response_sha256": capture["raw_content_sha256"],
        "request_sha256": attempt["canonical_request_sha256"],
        "cache_key": attempt["cache_key"],
        "raw_response_unchanged": True,
        "evaluation": evaluation,
        "stability_runs": stability_runs,
        "provider_calls": 0,
        "ledger_before": ledger_before,
        "ledger_after": _ledger_usage(
            stage4_dir / "billable_budget_ledger.json"
        ),
        "old_validation_failure_preserved": True,
        "checkpoint_modified": False,
        "remaining_provider_packs_executed": 0,
        "stage3b_reconciliation_started": False,
        "downstream_started": False,
    }
    _write_once(run_dir / SYMMETRIC_FOLD_ADJUDICATION_FILENAME, artifact)
    if artifact["ledger_after"] != ledger_before:
        raise Stage3BR4ExecutionError("ledger changed during symmetric fold gate")
    return {
        "status": status,
        "pack_id": failed_pack_id,
        "eligible": evaluation["eligible"],
        "pair_comparisons": evaluation["pair_comparisons"],
        "canonical_edge_sha256": evaluation["canonical_edge_sha256"],
        "adjudication_sha256": _sha256_file(
            run_dir / SYMMETRIC_FOLD_ADJUDICATION_FILENAME
        ),
        "provider_calls": 0,
        "remaining_packs_executed": 0,
        "ledger": ledger_before,
    }


def apply_symmetric_reason_variant_fold(
    *,
    settings: Settings,
    document_id: str,
) -> dict[str, Any]:
    """Apply the approved reason-variant fold without any provider call."""

    if document_id != DOCUMENT_ID:
        raise Stage3BR4ExecutionError("reason variant fold is document-specific")
    root = settings.literature_v2_stage3b_root / "real" / document_id / "revisions"
    plan_dir = root / PLAN_REVISION
    run_dir = root / RUN_REVISION
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / document_id
    )
    bound_hashes = {
        run_dir / PAIRWISE_DUPLICATE_REPAIR_FILENAME: (
            APPROVED_REVERSE_DUPLICATE_PROPOSAL_SHA256
        ),
        run_dir / SYMMETRIC_FOLD_ADJUDICATION_FILENAME: (
            APPROVED_FOLD_ADJUDICATION_SHA256
        ),
        run_dir / COVERAGE_SIDECAR_FILENAME: (
            APPROVED_COVERAGE_SIDECAR_SHA256
        ),
    }
    for path, expected in bound_hashes.items():
        if _sha256_file(path) != expected:
            raise Stage3BR4ExecutionError(f"approved reason-fold lineage changed: {path.name}")
    if (
        (run_dir / SYMMETRIC_REASON_FOLD_FILENAME).is_file()
        and _sha256_file(run_dir / SYMMETRIC_REASON_FOLD_FILENAME)
        != SYMMETRIC_REASON_FOLD_LINEAGE_SHA256
    ):
        raise Stage3BR4ExecutionError("reason-fold initial adjudication lineage changed")
    for filename, expected in APPROVED_SHA256.items():
        if _sha256_file(plan_dir / filename) != expected:
            raise Stage3BR4ExecutionError(f"approved Stage3B plan changed: {filename}")
    ledger_before = _ledger_usage(stage4_dir / "billable_budget_ledger.json")
    expected_ledger = {
        "provider_calls": 449,
        "input_tokens": 7_230_085,
        "output_tokens": 1_807_051,
        "cache_hits": 170,
    }
    if ledger_before != expected_ledger:
        raise Stage3BR4ExecutionError("approved reason-fold ledger changed")
    failed_pack_id = "RPACK-7914F8B602ADA637"
    checkpoint = _read_json(run_dir / CHECKPOINT_FILENAME)
    [attempt] = (checkpoint.get("attempt_history") or {})[failed_pack_id]
    capture = cast(dict[str, Any], attempt["raw_capture"])
    raw = load_verified_raw_capture(Path(str(capture["artifact_path"])))
    response = RelationPackResponse.model_validate_json(
        str(raw["raw_final_content"])
    )
    packs = _read_jsonl(plan_dir / "stage3b_relation_packs.jsonl")
    pack = next(row for row in packs if row["pack_id"] == failed_pack_id)
    coverage = _coverage_contract_for(
        sidecar=_read_json(run_dir / COVERAGE_SIDECAR_FILENAME),
        pack_id=failed_pack_id,
    )
    evaluations = [
        evaluate_symmetric_reason_variant_fold(
            response=response,
            payload=pack,
            coverage=coverage,
        )
        for _ in range(3)
    ]
    evaluation_hashes = [
        _canonical_json_hash(evaluation) for evaluation in evaluations
    ]
    if len(set(evaluation_hashes)) != 1:
        raise Stage3BR4ExecutionError("reason-variant fold was unstable")
    evaluation = evaluations[0]
    status = (
        "provider_completed_with_symmetric_reason_variant_fold_v1"
        if evaluation["eligible"]
        else "reason_variant_not_proven_fail_closed"
    )
    stability_runs = [
        {
            "run": index,
            "evaluation_sha256": evaluation_hash,
            "canonical_edge_sha256": evaluation["canonical_edge_sha256"],
            "reason_variant_sha256": evaluation["reason_variant_sha256"],
            "raw_content_sha256": capture["raw_content_sha256"],
            "request_sha256": attempt["canonical_request_sha256"],
            "cache_key": attempt["cache_key"],
            "provider_calls": 0,
        }
        for index, evaluation_hash in enumerate(evaluation_hashes, start=1)
    ]
    artifact = {
        "version": "stage3b-r4-symmetric-reason-variant-adjudication-v1",
        "document_id": DOCUMENT_ID,
        "pack_id": failed_pack_id,
        "status": status,
        "normalization_policy": SYMMETRIC_REASON_FOLD_POLICY_VERSION,
        "coverage_policy_version": PAIRWISE_POLICY_VERSION,
        "symmetry_registry_version": SYMMETRY_REGISTRY_VERSION,
        "raw_response_sha256": capture["raw_content_sha256"],
        "request_sha256": attempt["canonical_request_sha256"],
        "cache_key": attempt["cache_key"],
        "raw_response_unchanged": True,
        "evaluation": evaluation,
        "stability_runs": stability_runs,
        "provider_calls": 0,
        "ledger_before": ledger_before,
        "ledger_after": _ledger_usage(
            stage4_dir / "billable_budget_ledger.json"
        ),
        "checkpoint_modified": False,
        "supersedes_diagnostic_sha256": (
            SYMMETRIC_REASON_FOLD_LINEAGE_SHA256
            if (run_dir / SYMMETRIC_REASON_FOLD_FILENAME).is_file()
            else None
        ),
        "remaining_provider_packs_executed": 0,
        "stage3b_reconciliation_started": False,
        "downstream_started": False,
    }
    _write_once(run_dir / SYMMETRIC_REASON_FOLD_REVISION_FILENAME, artifact)
    if artifact["ledger_after"] != ledger_before:
        raise Stage3BR4ExecutionError("ledger changed during reason-fold gate")
    return {
        "status": status,
        "pack_id": failed_pack_id,
        "eligible": evaluation["eligible"],
        "pair_comparisons": evaluation["pair_comparisons"],
        "canonical_edge_sha256": evaluation["canonical_edge_sha256"],
        "reason_variant_sha256": evaluation["reason_variant_sha256"],
        "adjudication_sha256": _sha256_file(
            run_dir / SYMMETRIC_REASON_FOLD_REVISION_FILENAME
        ),
        "provider_calls": 0,
        "remaining_packs_executed": 0,
        "ledger": ledger_before,
    }


def apply_symmetric_edge_multi_reason(
    *,
    settings: Settings,
    document_id: str,
) -> dict[str, Any]:
    """Adjudicate the current pair and persist a validated zero-call result."""

    if document_id != DOCUMENT_ID:
        raise Stage3BR4ExecutionError("multi-reason policy is document-specific")
    root = settings.literature_v2_stage3b_root / "real" / document_id / "revisions"
    plan_dir = root / PLAN_REVISION
    run_dir = root / RUN_REVISION
    stage3a_dir = settings.literature_v2_stage3a_root / "real" / document_id
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / document_id
    )
    bound_hashes = {
        run_dir / PAIRWISE_DUPLICATE_REPAIR_FILENAME: (
            APPROVED_REVERSE_DUPLICATE_PROPOSAL_SHA256
        ),
        run_dir / SYMMETRIC_REASON_FOLD_REVISION_FILENAME: (
            APPROVED_REASON_FOLD_R1_SHA256
        ),
        run_dir / COVERAGE_SIDECAR_FILENAME: (
            APPROVED_COVERAGE_SIDECAR_SHA256
        ),
    }
    for path, expected in bound_hashes.items():
        if _sha256_file(path) != expected:
            raise Stage3BR4ExecutionError(
                f"approved multi-reason lineage changed: {path.name}"
            )
    ledger_before = _ledger_usage(stage4_dir / "billable_budget_ledger.json")
    expected_ledger = {
        "provider_calls": 449,
        "input_tokens": 7_230_085,
        "output_tokens": 1_807_051,
        "cache_hits": 170,
    }
    if ledger_before != expected_ledger:
        raise Stage3BR4ExecutionError("approved multi-reason ledger changed")
    packs, contracts, preflight = _preflight(
        settings=settings,
        plan_dir=plan_dir,
        run_dir=run_dir,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
        require_initial_ledger=False,
    )
    pack_id = "RPACK-7914F8B602ADA637"
    pack_index = next(
        index for index, pack in enumerate(packs) if pack["pack_id"] == pack_id
    )
    pack = packs[pack_index]
    contract = contracts[pack_index]
    coverage_sidecar = _read_json(run_dir / COVERAGE_SIDECAR_FILENAME)
    coverage = _coverage_contract_for(
        sidecar=coverage_sidecar,
        pack_id=pack_id,
    )
    checkpoint_path = run_dir / CHECKPOINT_FILENAME
    checkpoint = _read_json(checkpoint_path)
    [attempt] = (checkpoint.get("attempt_history") or {})[pack_id]
    capture = cast(dict[str, Any], attempt["raw_capture"])
    raw = load_verified_raw_capture(Path(str(capture["artifact_path"])))
    if (
        attempt["canonical_request_sha256"]
        != contract["canonical_request_sha256"]
        or attempt["cache_key"] != contract["cache_key"]
        or raw["raw_content_sha256"] != capture["raw_content_sha256"]
    ):
        raise Stage3BR4ExecutionError("multi-reason request/raw identity changed")
    response = RelationPackResponse.model_validate_json(
        str(raw["raw_final_content"])
    )
    evaluations = [
        evaluate_symmetric_multi_reason_fold(
            response=response,
            payload=pack,
            coverage=coverage,
        )
        for _ in range(3)
    ]
    evaluation_hashes = [
        _canonical_json_hash(evaluation) for evaluation in evaluations
    ]
    if len(set(evaluation_hashes)) != 1:
        raise Stage3BR4ExecutionError("multi-reason evaluation was unstable")
    evaluation = evaluations[0]
    if (
        not evaluation["eligible"]
        or evaluation["covered_pair_count"] != 3
        or len(evaluation["canonical_edges"]) != 3
        or evaluation["multiple_reason_variant_edge_count"] != 3
    ):
        artifact = {
            "version": "stage3b-r4-symmetric-edge-multi-reason-v1",
            "document_id": DOCUMENT_ID,
            "pack_id": pack_id,
            "status": "multi_reason_fold_fail_closed",
            "evaluation": evaluation,
            "provider_calls": 0,
            "ledger_before": ledger_before,
            "ledger_after": _ledger_usage(
                stage4_dir / "billable_budget_ledger.json"
            ),
        }
        _write_once(run_dir / SYMMETRIC_MULTI_REASON_FILENAME, artifact)
        return {
            "status": artifact["status"],
            "provider_calls": 0,
            "adjudication_sha256": _sha256_file(
                run_dir / SYMMETRIC_MULTI_REASON_FILENAME
            ),
        }
    stability_runs = [
        {
            "run": index,
            "evaluation_sha256": evaluation_hash,
            "canonical_edge_identity_sha256": evaluation[
                "canonical_edge_identity_sha256"
            ],
            "reason_variant_sha256": evaluation["reason_variant_sha256"],
            "raw_content_sha256": capture["raw_content_sha256"],
            "provider_calls": 0,
        }
        for index, evaluation_hash in enumerate(evaluation_hashes, start=1)
    ]
    adjudication = {
        "version": "stage3b-r4-symmetric-edge-multi-reason-v1",
        "document_id": DOCUMENT_ID,
        "pack_id": pack_id,
        "status": "provider_completed_with_symmetric_multi_reason_v1",
        "normalization_policy": SYMMETRIC_MULTI_REASON_POLICY_VERSION,
        "coverage_policy_version": PAIRWISE_POLICY_VERSION,
        "symmetry_registry_version": SYMMETRY_REGISTRY_VERSION,
        "raw_response_sha256": capture["raw_content_sha256"],
        "request_sha256": contract["canonical_request_sha256"],
        "cache_key": contract["cache_key"],
        "evaluation": evaluation,
        "stability_runs": stability_runs,
        "non_blocking_review_flag": {
            "code": "multiple_reason_variants",
            "count": 3,
            "blocking": False,
        },
        "provider_calls": 0,
        "ledger_before": ledger_before,
        "ledger_after": _ledger_usage(
            stage4_dir / "billable_budget_ledger.json"
        ),
        "prior_failures_preserved": True,
    }
    _write_once(run_dir / SYMMETRIC_MULTI_REASON_FILENAME, adjudication)
    envelope = {
        "version": "stage3b-r4-relation-result-v1",
        "document_id": DOCUMENT_ID,
        "pack_id": pack_id,
        "pack_kind": pack["pack_kind"],
        "status": "provider_completed_with_symmetric_multi_reason_v1",
        "canonical_request_sha256": contract["canonical_request_sha256"],
        "cache_key": contract["cache_key"],
        "dependency_hash": _canonical_json_hash(pack),
        "prompt_version": contract["prompt_version"],
        "schema_version": contract["schema_version"],
        "routing_policy_version": contract["routing_policy_version"],
        "model_name": contract["model_name"],
        "model_tier": contract["model_tier"],
        "thinking_mode": contract["thinking_mode"],
        "base_validator_version": contract["validator_version"],
        "validator_version": (
            f"{contract['validator_version']}+{PAIRWISE_POLICY_VERSION}"
            f"+{SYMMETRIC_MULTI_REASON_POLICY_VERSION}"
        ),
        "coverage_policy_version": PAIRWISE_POLICY_VERSION,
        "symmetry_registry_version": SYMMETRY_REGISTRY_VERSION,
        "coverage_mode": coverage["coverage_mode"],
        "normalization_policy": SYMMETRIC_MULTI_REASON_POLICY_VERSION,
        "semantic_fields_changed": False,
        "semantic_relation_changed": False,
        "reason_information_dropped": False,
        "response": response.model_dump(mode="json"),
        "response_sha256": _canonical_json_hash(response.model_dump(mode="json")),
        "canonical_relation_edges": evaluation["canonical_edges"],
        "canonical_edge_identity_sha256": evaluation[
            "canonical_edge_identity_sha256"
        ],
        "reason_variant_sha256": evaluation["reason_variant_sha256"],
        "raw_capture": capture,
        "attempts": 1,
        "completed_at": raw["received_timestamp"],
        "multi_reason_adjudication_sha256": _sha256_file(
            run_dir / SYMMETRIC_MULTI_REASON_FILENAME
        ),
    }
    _write_once(_result_path(run_dir, pack_id), envelope)
    routed = _execution_settings(settings, plan_dir)
    cache_payload = {
        "version": "stage3b-r4-success-cache-v1",
        "content": raw["raw_final_content"],
        "parsed_result": response.model_dump(mode="json"),
        "provider_provenance": [],
        "canonical_request_sha256": contract["canonical_request_sha256"],
        "cache_key": contract["cache_key"],
        "prompt_version": contract["prompt_version"],
        "schema_version": contract["schema_version"],
        "routing_policy_version": contract["routing_policy_version"],
        "model_name": contract["model_name"],
        "model_tier": contract["model_tier"],
        "thinking_mode": contract["thinking_mode"],
        "base_validator_version": contract["validator_version"],
        "validator_version": envelope["validator_version"],
        "coverage_policy_version": PAIRWISE_POLICY_VERSION,
        "symmetry_registry_version": SYMMETRY_REGISTRY_VERSION,
        "coverage_mode": coverage["coverage_mode"],
        "normalization_policy": SYMMETRIC_MULTI_REASON_POLICY_VERSION,
        "canonical_relation_edges": evaluation["canonical_edges"],
        "canonical_edge_identity_sha256": evaluation[
            "canonical_edge_identity_sha256"
        ],
        "reason_variant_sha256": evaluation["reason_variant_sha256"],
        "raw_capture": capture,
    }
    _write_once(
        routed.deepseek_routing_cache_dir / f"{contract['cache_key']}.json",
        cache_payload,
    )
    completed = list(checkpoint.get("completed_pack_ids") or [])
    if pack_id not in completed:
        completed.append(pack_id)
    checkpoint["completed_pack_ids"] = completed
    checkpoint["last_completed_pack_id"] = pack_id
    checkpoint["last_completed_index"] = pack_index + 1
    checkpoint["symmetric_multi_reason_adjudication"] = {
        "status": adjudication["status"],
        "artifact_sha256": _sha256_file(
            run_dir / SYMMETRIC_MULTI_REASON_FILENAME
        ),
        "provider_calls": 0,
    }
    checkpoint["cumulative_usage"] = ledger_before
    _atomic_write_json(checkpoint_path, checkpoint)
    remaining_contracts = contracts[pack_index + 1 :]
    serialized_remaining = sum(
        int(row["serialized_request_token_count"])
        for row in remaining_contracts
    )
    retry_input_reserve = int(
        _read_json(plan_dir / "stage3b_zero_call_proposal.json")["budget"][
            "transport_retry_input_reserve_1_35x"
        ]
    )
    planned_input = (serialized_remaining * 135 + 99) // 100
    worst_output = sum(
        int(row["worst_case_json_tokens"]) for row in remaining_contracts
    )
    projected = {
        "provider_calls": ledger_before["provider_calls"]
        + len(remaining_contracts)
        + 3,
        "input_tokens": ledger_before["input_tokens"]
        + planned_input
        + retry_input_reserve,
        "output_tokens": ledger_before["output_tokens"]
        + worst_output
        + 15_285,
    }
    budget_passed = all(
        projected[key] <= APPROVED_CAPS[key]
        for key in ("provider_calls", "input_tokens", "output_tokens")
    )
    resume_preflight = {
        "version": "stage3b-r4-multi-reason-resume-preflight-v1",
        "document_id": DOCUMENT_ID,
        "status": "passed" if budget_passed else "budget_plan_exceeded",
        "remaining_pack_count": len(remaining_contracts),
        "remaining_unordered_pair_pack_count": sum(
            1
            for row in coverage_sidecar["contracts"][pack_index + 1 :]
            if row["coverage_mode"] == "unordered_pair_exact"
        ),
        "single_direction_or_strict_reverse_supported": True,
        "directional_packs_remain_ordered_target_once": True,
        "pending_request_identity_unchanged": True,
        "serialized_remaining_input": serialized_remaining,
        "planned_input_1_35x": planned_input,
        "transport_retry_input_reserve_1_35x": retry_input_reserve,
        "worst_case_output": worst_output,
        "projected_cumulative_usage": projected,
        "approved_caps": APPROVED_CAPS,
        "provider_calls": 0,
        "ledger": ledger_before,
        "coverage_sidecar_sha256": preflight["coverage_sidecar_sha256"],
    }
    _write_once(
        run_dir / SYMMETRIC_MULTI_REASON_PREFLIGHT_FILENAME,
        resume_preflight,
    )
    if not budget_passed:
        raise Stage3BR4ExecutionError("remaining Stage3B budget plan exceeded")
    return {
        "status": adjudication["status"],
        "pack_id": pack_id,
        "canonical_edge_identity_sha256": evaluation[
            "canonical_edge_identity_sha256"
        ],
        "reason_variant_sha256": evaluation["reason_variant_sha256"],
        "adjudication_sha256": _sha256_file(
            run_dir / SYMMETRIC_MULTI_REASON_FILENAME
        ),
        "resume_preflight_sha256": _sha256_file(
            run_dir / SYMMETRIC_MULTI_REASON_PREFLIGHT_FILENAME
        ),
        "remaining_pack_count": len(remaining_contracts),
        "provider_calls": 0,
        "ledger": ledger_before,
    }


def write_two_node_coverage_repair_proposal(
    *,
    settings: Settings,
    document_id: str,
) -> dict[str, Any]:
    """Diagnose the two-node sample identity coverage mismatch, zero-call."""

    if document_id != DOCUMENT_ID:
        raise Stage3BR4ExecutionError("two-node repair is document-specific")
    root = settings.literature_v2_stage3b_root / "real" / document_id / "revisions"
    plan_dir = root / PLAN_REVISION
    run_dir = root / RUN_REVISION
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / document_id
    )
    checkpoint = _read_json(run_dir / CHECKPOINT_FILENAME)
    pack_id = "RPACK-35FE9CCECA52E3A1"
    [attempt] = (checkpoint.get("attempt_history") or {})[pack_id]
    capture = cast(dict[str, Any], attempt["raw_capture"])
    raw = load_verified_raw_capture(Path(str(capture["artifact_path"])))
    response = RelationPackResponse.model_validate_json(
        str(raw["raw_final_content"])
    )
    packs = _read_jsonl(plan_dir / "stage3b_relation_packs.jsonl")
    pack = next(row for row in packs if row["pack_id"] == pack_id)
    coverage = _coverage_contract_for(
        sidecar=_read_json(run_dir / COVERAGE_SIDECAR_FILENAME),
        pack_id=pack_id,
    )
    target_ids = {str(value) for value in pack["target_candidate_ids"]}
    allowed_candidates = {str(value) for value in pack["candidate_ids"]}
    allowed_evidence = {str(value) for value in pack["allowed_evidence_ids"]}
    [suggestion] = response.suggestions
    nodes = {
        suggestion.source_candidate_id,
        str(suggestion.target_candidate_id),
    }
    whitelist_valid = (
        suggestion.source_candidate_id in allowed_candidates
        and suggestion.target_candidate_id in allowed_candidates
        and bool(suggestion.evidence_ids)
        and set(suggestion.evidence_ids).issubset(allowed_evidence)
    )
    proposed_pair = tuple(
        sorted(
            (
                suggestion.source_candidate_id,
                str(suggestion.target_candidate_id),
            )
        )
    )
    proposal = {
        "version": "stage3b-r4-two-node-coverage-repair-proposal-v1",
        "document_id": DOCUMENT_ID,
        "status": "awaiting_explicit_approval",
        "pack_id": pack_id,
        "failure": "relation response target coverage changed",
        "lineage": {
            "request_sha256": attempt["canonical_request_sha256"],
            "cache_key": attempt["cache_key"],
            "raw_content_sha256": capture["raw_content_sha256"],
            "raw_artifact_sha256": capture["artifact_sha256"],
            "coverage_sidecar_sha256": _sha256_file(
                run_dir / COVERAGE_SIDECAR_FILENAME
            ),
            "multi_reason_adjudication_sha256": _sha256_file(
                run_dir / SYMMETRIC_MULTI_REASON_FILENAME
            ),
            "checkpoint_sha256": _sha256_file(
                run_dir / CHECKPOINT_FILENAME
            ),
        },
        "diagnosis": {
            "pack_kind": pack["pack_kind"],
            "target_count": len(target_ids),
            "current_coverage_mode": coverage["coverage_mode"],
            "frozen_required_response_items": coverage[
                "required_response_items"
            ],
            "provider_suggestion_count": len(response.suggestions),
            "provider_relation": suggestion.decision,
            "provider_pair": list(proposed_pair),
            "node_coverage": sorted(nodes & target_ids),
            "node_coverage_complete": nodes == target_ids,
            "candidate_evidence_whitelist_valid": whitelist_valid,
            "schema_valid": True,
            "self_edge": (
                suggestion.source_candidate_id
                == suggestion.target_candidate_id
            ),
            "directional_relation": (
                RELATION_SYMMETRY_REGISTRY.get(suggestion.decision)
                != "symmetric"
            ),
        },
        "proposed_zero_call_policy": {
            "name": "two-node-symmetric-pair-coverage-v1",
            "authorized_now": False,
            "coverage_mode": "unordered_pair_exact",
            "expected_pair_count": 1,
            "expected_pairs": [sorted(target_ids)],
            "eligibility": [
                "pack_kind is sample_identity",
                "exactly two frozen target candidates",
                "relation is registry-declared symmetric",
                "one record covers the sole unordered pair",
                "candidate and evidence whitelist pass",
                "no self-edge or extra record",
            ],
            "request_sha_and_cache_key_unchanged": True,
            "provider_replay_required": False,
            "does_not_modify_raw_response": True,
        },
        "remaining_frozen_pack_count": 36,
        "provider_calls_during_diagnosis": 0,
        "current_usage": _ledger_usage(
            stage4_dir / "billable_budget_ledger.json"
        ),
        "approved_caps": APPROVED_CAPS,
        "transport_retry_pool": checkpoint["transport_retry_pool"],
        "stage3b_valid": False,
        "reconciliation_started": False,
        "downstream_started": False,
    }
    _write_once(run_dir / TWO_NODE_COVERAGE_REPAIR_FILENAME, proposal)
    return {
        "status": proposal["status"],
        "pack_id": pack_id,
        "proposal_path": (
            run_dir / TWO_NODE_COVERAGE_REPAIR_FILENAME
        ).as_posix(),
        "proposal_sha256": _sha256_file(
            run_dir / TWO_NODE_COVERAGE_REPAIR_FILENAME
        ),
        "provider_calls": 0,
        "ledger": proposal["current_usage"],
    }


def apply_two_node_symmetric_coverage(
    *,
    settings: Settings,
    document_id: str,
) -> dict[str, Any]:
    """Apply the approved append-only two-node coverage overlay."""

    if document_id != DOCUMENT_ID:
        raise Stage3BR4ExecutionError("two-node coverage is document-specific")
    root = settings.literature_v2_stage3b_root / "real" / document_id / "revisions"
    plan_dir = root / PLAN_REVISION
    run_dir = root / RUN_REVISION
    stage3a_dir = settings.literature_v2_stage3a_root / "real" / document_id
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / document_id
    )
    if (
        _sha256_file(run_dir / TWO_NODE_COVERAGE_REPAIR_FILENAME)
        != APPROVED_TWO_NODE_REPAIR_SHA256
        or _sha256_file(run_dir / SYMMETRIC_MULTI_REASON_FILENAME)
        != APPROVED_MULTI_REASON_ADJUDICATION_SHA256
    ):
        raise Stage3BR4ExecutionError("approved two-node lineage changed")
    ledger_before = _ledger_usage(stage4_dir / "billable_budget_ledger.json")
    expected_ledger = {
        "provider_calls": 454,
        "input_tokens": 7_265_472,
        "output_tokens": 1_809_023,
        "cache_hits": 170,
    }
    if ledger_before != expected_ledger:
        raise Stage3BR4ExecutionError("approved two-node ledger changed")
    packs, contracts, preflight = _preflight(
        settings=settings,
        plan_dir=plan_dir,
        run_dir=run_dir,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
        require_initial_ledger=False,
    )
    pack_id = "RPACK-35FE9CCECA52E3A1"
    pack_index = next(
        index for index, pack in enumerate(packs) if pack["pack_id"] == pack_id
    )
    pack = packs[pack_index]
    contract = contracts[pack_index]
    coverage = _coverage_contract_for(
        sidecar=_read_json(run_dir / COVERAGE_SIDECAR_FILENAME),
        pack_id=pack_id,
    )
    checkpoint_path = run_dir / CHECKPOINT_FILENAME
    checkpoint = _read_json(checkpoint_path)
    [attempt] = (checkpoint.get("attempt_history") or {})[pack_id]
    capture = cast(dict[str, Any], attempt["raw_capture"])
    raw = load_verified_raw_capture(Path(str(capture["artifact_path"])))
    if (
        attempt["canonical_request_sha256"]
        != contract["canonical_request_sha256"]
        or attempt["cache_key"] != contract["cache_key"]
        or raw["raw_content_sha256"] != capture["raw_content_sha256"]
    ):
        raise Stage3BR4ExecutionError("two-node request/raw identity changed")
    response = RelationPackResponse.model_validate_json(
        str(raw["raw_final_content"])
    )
    evaluations = [
        evaluate_two_node_symmetric_coverage(
            response=response,
            payload=pack,
            coverage=coverage,
        )
        for _ in range(3)
    ]
    hashes = [_canonical_json_hash(row) for row in evaluations]
    if len(set(hashes)) != 1 or not evaluations[0]["eligible"]:
        raise Stage3BR4ExecutionError("two-node zero-call validation failed")
    evaluation = evaluations[0]
    overlay = {
        "version": "stage3b-r4-coverage-overlay-v1",
        "document_id": DOCUMENT_ID,
        "pack_id": pack_id,
        "append_only": True,
        "original_sidecar_sha256": _sha256_file(
            run_dir / COVERAGE_SIDECAR_FILENAME
        ),
        "original_coverage_mode": coverage["coverage_mode"],
        "coverage_mode_applied": "unordered_pair_exact",
        "policy_version": TWO_NODE_COVERAGE_POLICY_VERSION,
        "reason": (
            "two frozen targets and one complete registry-symmetric "
            "distinct_sample edge"
        ),
        "repair_proposal_sha256": APPROVED_TWO_NODE_REPAIR_SHA256,
        "request_sha256": contract["canonical_request_sha256"],
        "cache_key": contract["cache_key"],
        "request_identity_changed": False,
        "provider_calls": 0,
    }
    _write_once(run_dir / TWO_NODE_COVERAGE_OVERLAY_FILENAME, overlay)
    stable_core = {
        "pack_id": pack_id,
        "status": "provider_completed_with_two_node_symmetric_coverage_v1",
        "evaluation": evaluation,
        "overlay_sha256": _sha256_file(
            run_dir / TWO_NODE_COVERAGE_OVERLAY_FILENAME
        ),
        "raw_content_sha256": capture["raw_content_sha256"],
        "request_sha256": contract["canonical_request_sha256"],
        "cache_key": contract["cache_key"],
    }
    stability_runs = [
        {
            "run": index,
            "adjudication_core_sha256": _canonical_json_hash(stable_core),
            "canonical_edge_sha256": evaluation["canonical_edge_sha256"],
            "coverage_sha256": evaluation["coverage_sha256"],
            "provider_calls": 0,
        }
        for index in range(1, 4)
    ]
    adjudication = {
        "version": "stage3b-r4-two-node-coverage-adjudication-v1",
        "document_id": DOCUMENT_ID,
        **stable_core,
        "stability_runs": stability_runs,
        "provider_calls": 0,
        "ledger_before": ledger_before,
        "ledger_after": _ledger_usage(
            stage4_dir / "billable_budget_ledger.json"
        ),
        "prior_failure_preserved": True,
    }
    _write_once(
        run_dir / TWO_NODE_COVERAGE_ADJUDICATION_FILENAME,
        adjudication,
    )
    envelope = {
        "version": "stage3b-r4-relation-result-v1",
        "document_id": DOCUMENT_ID,
        "pack_id": pack_id,
        "pack_kind": pack["pack_kind"],
        "status": "provider_completed_with_two_node_symmetric_coverage_v1",
        "canonical_request_sha256": contract["canonical_request_sha256"],
        "cache_key": contract["cache_key"],
        "dependency_hash": _canonical_json_hash(pack),
        "prompt_version": contract["prompt_version"],
        "schema_version": contract["schema_version"],
        "routing_policy_version": contract["routing_policy_version"],
        "model_name": contract["model_name"],
        "model_tier": contract["model_tier"],
        "thinking_mode": contract["thinking_mode"],
        "base_validator_version": contract["validator_version"],
        "validator_version": (
            f"{contract['validator_version']}+"
            f"{TWO_NODE_COVERAGE_POLICY_VERSION}"
        ),
        "coverage_policy_version": PAIRWISE_POLICY_VERSION,
        "symmetry_registry_version": SYMMETRY_REGISTRY_VERSION,
        "coverage_mode": coverage["coverage_mode"],
        "coverage_mode_applied": "unordered_pair_exact",
        "normalization_policy": TWO_NODE_COVERAGE_POLICY_VERSION,
        "semantic_fields_changed": False,
        "semantic_relation_changed": False,
        "reason_information_dropped": False,
        "response": response.model_dump(mode="json"),
        "response_sha256": _canonical_json_hash(response.model_dump(mode="json")),
        "canonical_relation_edges": evaluation["canonical_edges"],
        "canonical_edge_sha256": evaluation["canonical_edge_sha256"],
        "coverage_sha256": evaluation["coverage_sha256"],
        "raw_capture": capture,
        "attempts": 1,
        "completed_at": raw["received_timestamp"],
        "two_node_adjudication_sha256": _sha256_file(
            run_dir / TWO_NODE_COVERAGE_ADJUDICATION_FILENAME
        ),
    }
    _write_once(_result_path(run_dir, pack_id), envelope)
    routed = _execution_settings(settings, plan_dir)
    cache_payload = {
        "version": "stage3b-r4-success-cache-v1",
        "content": raw["raw_final_content"],
        "parsed_result": response.model_dump(mode="json"),
        "provider_provenance": [],
        "canonical_request_sha256": contract["canonical_request_sha256"],
        "cache_key": contract["cache_key"],
        "prompt_version": contract["prompt_version"],
        "schema_version": contract["schema_version"],
        "routing_policy_version": contract["routing_policy_version"],
        "model_name": contract["model_name"],
        "model_tier": contract["model_tier"],
        "thinking_mode": contract["thinking_mode"],
        "base_validator_version": contract["validator_version"],
        "validator_version": envelope["validator_version"],
        "coverage_policy_version": PAIRWISE_POLICY_VERSION,
        "symmetry_registry_version": SYMMETRY_REGISTRY_VERSION,
        "coverage_mode": coverage["coverage_mode"],
        "coverage_mode_applied": "unordered_pair_exact",
        "normalization_policy": TWO_NODE_COVERAGE_POLICY_VERSION,
        "canonical_relation_edges": evaluation["canonical_edges"],
        "raw_capture": capture,
    }
    _write_once(
        routed.deepseek_routing_cache_dir / f"{contract['cache_key']}.json",
        cache_payload,
    )
    completed = list(checkpoint.get("completed_pack_ids") or [])
    if pack_id not in completed:
        completed.append(pack_id)
    checkpoint["completed_pack_ids"] = completed
    checkpoint["last_completed_pack_id"] = pack_id
    checkpoint["last_completed_index"] = pack_index + 1
    checkpoint["two_node_coverage_adjudication"] = {
        "status": adjudication["status"],
        "artifact_sha256": _sha256_file(
            run_dir / TWO_NODE_COVERAGE_ADJUDICATION_FILENAME
        ),
        "overlay_sha256": _sha256_file(
            run_dir / TWO_NODE_COVERAGE_OVERLAY_FILENAME
        ),
        "provider_calls": 0,
    }
    checkpoint["cumulative_usage"] = ledger_before
    _atomic_write_json(checkpoint_path, checkpoint)
    remaining = contracts[pack_index + 1 :]
    serialized_input = sum(
        int(row["serialized_request_token_count"]) for row in remaining
    )
    planned_input = (serialized_input * 135 + 99) // 100
    retry_reserve = 142_700
    worst_output = sum(int(row["worst_case_json_tokens"]) for row in remaining)
    projected = {
        "provider_calls": ledger_before["provider_calls"] + len(remaining) + 3,
        "input_tokens": (
            ledger_before["input_tokens"] + planned_input + retry_reserve
        ),
        "output_tokens": (
            ledger_before["output_tokens"] + worst_output + 15_285
        ),
    }
    budget_passed = all(
        projected[key] <= APPROVED_CAPS[key]
        for key in ("provider_calls", "input_tokens", "output_tokens")
    )
    resume_preflight = {
        "version": "stage3b-r4-two-node-resume-preflight-v1",
        "document_id": DOCUMENT_ID,
        "status": "passed" if budget_passed else "budget_plan_exceeded",
        "remaining_pack_count": len(remaining),
        "remaining_request_set_sha256": _canonical_json_hash(
            [row["canonical_request_sha256"] for row in remaining]
        ),
        "remaining_cache_key_set_sha256": _canonical_json_hash(
            [row["cache_key"] for row in remaining]
        ),
        "request_route_thinking_unchanged": True,
        "stage3a_and_r4_plan_unchanged": True,
        "serialized_remaining_input": serialized_input,
        "planned_input_1_35x": planned_input,
        "transport_retry_input_reserve_1_35x": retry_reserve,
        "worst_case_output": worst_output,
        "projected_cumulative_usage": projected,
        "approved_caps": APPROVED_CAPS,
        "provider_calls": 0,
        "ledger": ledger_before,
        "preflight_request_set_sha256": preflight[
            "canonical_request_set_sha256"
        ],
    }
    _write_once(
        run_dir / TWO_NODE_COVERAGE_PREFLIGHT_FILENAME,
        resume_preflight,
    )
    if not budget_passed:
        raise Stage3BR4ExecutionError("remaining Stage3B budget plan exceeded")
    return {
        "status": adjudication["status"],
        "pack_id": pack_id,
        "canonical_edge_sha256": evaluation["canonical_edge_sha256"],
        "coverage_sha256": evaluation["coverage_sha256"],
        "overlay_sha256": _sha256_file(
            run_dir / TWO_NODE_COVERAGE_OVERLAY_FILENAME
        ),
        "adjudication_sha256": _sha256_file(
            run_dir / TWO_NODE_COVERAGE_ADJUDICATION_FILENAME
        ),
        "resume_preflight_sha256": _sha256_file(
            run_dir / TWO_NODE_COVERAGE_PREFLIGHT_FILENAME
        ),
        "remaining_pack_count": len(remaining),
        "provider_calls": 0,
        "ledger": ledger_before,
    }


def execute_stage3b_r4(
    *,
    settings: Settings,
    document_id: str,
    resume: bool = True,
    preflight_only: bool = False,
) -> dict[str, Any]:
    if document_id != DOCUMENT_ID:
        raise Stage3BR4ExecutionError("Stage 3B r4 approval is document-specific")
    stage3a_dir = settings.literature_v2_stage3a_root / "real" / document_id
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / document_id
    )
    root = settings.literature_v2_stage3b_root / "real" / document_id
    plan_dir = root / "revisions" / PLAN_REVISION
    run_dir = root / "revisions" / RUN_REVISION
    _write_fast_recovery_approval(run_dir)
    checkpoint_path = run_dir / CHECKPOINT_FILENAME
    checkpoint = _read_json(checkpoint_path) if checkpoint_path.is_file() else None
    if checkpoint and checkpoint.get("completed"):
        packs, contracts, _ = _preflight(
            settings=settings,
            plan_dir=plan_dir,
            run_dir=run_dir,
            stage3a_dir=stage3a_dir,
            stage4_dir=stage4_dir,
            require_initial_ledger=False,
        )
        coverage_sidecar = _read_json(run_dir / COVERAGE_SIDECAR_FILENAME)
        for pack, contract in zip(packs, contracts, strict=True):
            if _load_valid_result(
                path=_result_path(run_dir, str(pack["pack_id"])),
                pack=pack,
                contract=contract,
                coverage=_coverage_contract_for(
                    sidecar=coverage_sidecar,
                    pack_id=str(pack["pack_id"]),
                ),
            ) is None:
                raise Stage3BR4ExecutionError("completed checkpoint has missing result")
        return {
            **_execution_report(
                status="provider_execution_complete",
                run_dir=run_dir,
                checkpoint=checkpoint,
                stage4_dir=stage4_dir,
            ),
            "resumed": True,
            "new_billable_calls": 0,
        }
    packs, contracts, preflight = _preflight(
        settings=settings,
        plan_dir=plan_dir,
        run_dir=run_dir,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
        require_initial_ledger=checkpoint is None,
    )
    coverage_sidecar = _read_json(run_dir / COVERAGE_SIDECAR_FILENAME)
    if preflight_only:
        return {
            "status": "preflight_passed",
            "document_id": DOCUMENT_ID,
            "pack_count": len(packs),
            "dependency_graph_sha256": preflight["dependency_graph_sha256"],
            "same_wave_output_dependency_count": 0,
            "provider_calls": 0,
            "ledger": _ledger_usage(stage4_dir / "billable_budget_ledger.json"),
        }
    if checkpoint is None:
        checkpoint = {
            "version": "stage3b-r4-execution-checkpoint-v1",
            "document_id": DOCUMENT_ID,
            "completed": False,
            "approved_sha256": APPROVED_SHA256,
            "preflight_sha256": _sha256_file(run_dir / PREFLIGHT_FILENAME),
            "completed_pack_ids": [],
            "attempt_history": {},
            "transport_retry_pool": {"used": 0, "limit": 3, "remaining": 3},
            "transport_retry_v2_pool": {
                "used": 0,
                "limit": 20,
                "remaining": 20,
            },
            "blocked_packs": {},
            "cache_hits": 0,
            "cumulative_usage": APPROVED_BASELINE,
        }
        _atomic_write_json(checkpoint_path, checkpoint)
    elif _ledger_usage(stage4_dir / "billable_budget_ledger.json") != checkpoint.get(
        "cumulative_usage"
    ):
        raise Stage3BR4ExecutionError("checkpoint/ledger usage mismatch")
    run_baseline = _ledger_usage(stage4_dir / "billable_budget_ledger.json")
    remaining_budget = RealAPIBudget(
        max_billable_calls=APPROVED_CAPS["provider_calls"]
        - run_baseline["provider_calls"],
        max_input_tokens=APPROVED_CAPS["input_tokens"]
        - run_baseline["input_tokens"],
        max_output_tokens=APPROVED_CAPS["output_tokens"]
        - run_baseline["output_tokens"],
    )
    routed = _execution_settings(settings, plan_dir).model_copy(
        update={"aquapu_allow_real_api": True}
    )
    budgeted = BudgetedRoutedProvider(
        DeepSeekClient(routed, MockLLMClient()),
        remaining_budget,
    )
    capturing = RawCapturingRoutedProvider(
        budgeted,
        capture_root=run_dir / "raw_provider_responses",
        forbidden_secrets=(settings.deepseek_api_key or "",),
    )
    executor = create_routed_executor(routed, provider=capturing)
    legacy_retry_used = int(
        (checkpoint.get("transport_retry_pool") or {}).get("used") or 0
    )
    v2_retry_used = int(
        (checkpoint.get("transport_retry_v2_pool") or {}).get("used") or 0
    )
    pool = TransportRetryPool(
        limit=23,
        used=legacy_retry_used + v2_retry_used,
    )
    checkpoint.setdefault(
        "transport_retry_v2_pool",
        {"used": v2_retry_used, "limit": 20, "remaining": 20 - v2_retry_used},
    )
    checkpoint.setdefault("blocked_packs", {})

    def persist_attempt(pack_id: str, row: dict[str, Any]) -> None:
        if capturing.last_capture is not None:
            row = {**row, "raw_capture": capturing.last_capture}
        checkpoint["attempt_history"].setdefault(pack_id, []).append(row)
        checkpoint["transport_retry_pool"] = {
            "used": legacy_retry_used,
            "limit": 3,
            "remaining": max(0, 3 - legacy_retry_used),
        }
        current_v2_used = max(0, pool.used - legacy_retry_used)
        checkpoint["transport_retry_v2_pool"] = {
            "used": current_v2_used,
            "limit": 20,
            "remaining": max(0, 20 - current_v2_used),
        }
        checkpoint["cumulative_usage"] = _persist_cumulative_ledger(
            path=stage4_dir / "billable_budget_ledger.json",
            baseline=run_baseline,
            delta=budgeted.snapshot(),
        )
        _atomic_write_json(checkpoint_path, checkpoint)

    with RunLock(run_dir / "run.lock", "stage3b-r4-execution"):
        for index, (pack, contract) in enumerate(
            zip(packs, contracts, strict=True),
            start=1,
        ):
            pack_id = str(pack["pack_id"])
            saved = _load_valid_result(
                path=_result_path(run_dir, pack_id),
                pack=pack,
                contract=contract,
                coverage=_coverage_contract_for(
                    sidecar=coverage_sidecar,
                    pack_id=pack_id,
                ),
            )
            if saved is not None:
                if pack_id not in checkpoint["completed_pack_ids"]:
                    raise Stage3BR4ExecutionError(
                        f"{pack_id}: result/checkpoint completion mismatch"
                    )
                continue
            context, messages, request, cache_key = _runtime_request(
                executor=executor,
                settings=routed,
                pack=pack,
            )
            if (
                _payload_hash(request) != contract["canonical_request_sha256"]
                or cache_key != contract["cache_key"]
            ):
                raise Stage3BR4ExecutionError(
                    f"{pack_id}: request identity changed immediately before call"
                )
            frozen_identity = _identity(pack, contract)
            frozen_coverage = _coverage_contract_for(
                sidecar=coverage_sidecar,
                pack_id=pack_id,
            )

            def current_identity(
                frozen_pack: dict[str, Any] = pack,
                frozen_contract: dict[str, Any] = contract,
            ) -> RequestIdentity:
                _, _, current_request, current_cache_key = _runtime_request(
                    executor=executor,
                    settings=routed,
                    pack=frozen_pack,
                )
                if (
                    _payload_hash(current_request)
                    != frozen_contract["canonical_request_sha256"]
                    or current_cache_key != frozen_contract["cache_key"]
                ):
                    raise Stage3BR4ExecutionError(
                        f"{frozen_pack['pack_id']}: frozen identity changed"
                    )
                return _identity(frozen_pack, frozen_contract)

            def call_provider(
                frozen_pack: dict[str, Any] = pack,
                frozen_contract: dict[str, Any] = contract,
                frozen_context: TaskContext = context,
                frozen_messages: list[dict[str, str]] = messages,
                frozen_pack_id: str = pack_id,
                frozen_coverage_contract: dict[str, Any] = frozen_coverage,
            ) -> Any:
                attempt_number = (
                    len(checkpoint["attempt_history"].get(frozen_pack_id) or []) + 1
                )
                if attempt_number >= 4:
                    network_preflight = network_transport_preflight(
                        base_url=routed.deepseek_base_url,
                        attempts=3,
                    )
                    _write_once(
                        run_dir
                        / "network_preflights"
                        / (
                            f"{frozen_pack_id}-attempt-{attempt_number}.json"
                        ),
                        network_preflight,
                    )
                capturing.bind(
                    RawCaptureContext(
                        document_id=DOCUMENT_ID,
                        execution_unit_id=frozen_pack_id,
                        attempt_id=f"{frozen_pack_id}-attempt-{attempt_number}",
                        canonical_request_sha256=str(
                            frozen_contract["canonical_request_sha256"]
                        ),
                        cache_key=str(frozen_contract["cache_key"]),
                        provider="deepseek",
                        model=str(frozen_contract["model_name"]),
                        route={
                            "model_tier": frozen_contract["model_tier"],
                            "thinking_mode": frozen_contract["thinking_mode"],
                        },
                        thinking={
                            "mode": frozen_contract["thinking_mode"],
                            "reasoning_effort": frozen_contract.get(
                                "reasoning_effort"
                            ),
                            "max_tokens": frozen_contract[
                                "configured_max_output_tokens"
                            ],
                        },
                    )
                )

                def validate_response(parsed_response: RelationPackResponse) -> None:
                    validate_relation_response_with_coverage(
                        response=parsed_response,
                        payload=frozen_pack,
                        coverage=frozen_coverage_contract,
                    )

                result = executor.execute(
                    context=frozen_context,
                    messages=frozen_messages,
                    response_model=RelationPackResponse,
                    prompt_version=PROMPT_VERSION,
                    schema_version=SCHEMA_VERSION,
                    allow_model_fallback=False,
                    bypass_cache=True,
                    write_cache=False,
                    parsed_result_validator=validate_response,
                )
                if result.cache_hit or result.retry_count or result.fallback_used:
                    raise Stage3BR4ExecutionError(
                        f"{frozen_pack_id}: internal cache/retry/fallback prohibited"
                )
                return result

            def record_attempt(
                row: dict[str, Any],
                frozen_pack_id: str = pack_id,
            ) -> None:
                global_row = {
                    **row,
                    "attempt_number": (
                        len(
                            checkpoint["attempt_history"].get(
                                frozen_pack_id
                            )
                            or []
                        )
                        + 1
                    ),
                }
                persist_attempt(frozen_pack_id, global_row)

            prior_attempts = list(
                checkpoint["attempt_history"].get(pack_id) or []
            )
            resumed_transport_retry = bool(prior_attempts) and bool(
                prior_attempts[-1].get("retryable_transport_error")
            )
            if prior_attempts and not resumed_transport_retry:
                checkpoint["blocked_packs"][pack_id] = {
                    "status": "validation_blocked",
                    "reason": "prior_non_transport_failure",
                    "attempt_count": len(prior_attempts),
                }
                _atomic_write_json(checkpoint_path, checkpoint)
                continue
            if len(prior_attempts) >= 4:
                checkpoint["blocked_packs"][pack_id] = {
                    "status": "transport_blocked",
                    "reason": "unit_transport_attempt_limit_reached",
                    "attempt_count": len(prior_attempts),
                }
                _atomic_write_json(checkpoint_path, checkpoint)
                continue
            if resumed_transport_retry:
                if pool.remaining <= 0:
                    checkpoint["blocked_packs"][pack_id] = {
                        "status": "transport_blocked",
                        "reason": "document_transport_retry_pool_exhausted",
                        "attempt_count": len(prior_attempts),
                    }
                    _atomic_write_json(checkpoint_path, checkpoint)
                    continue
                pool.consume()
                checkpoint["transport_retry_pool"] = {
                    "used": legacy_retry_used,
                    "limit": 3,
                    "remaining": max(0, 3 - legacy_retry_used),
                }
                current_v2_used = max(0, pool.used - legacy_retry_used)
                checkpoint["transport_retry_v2_pool"] = {
                    "used": current_v2_used,
                    "limit": 20,
                    "remaining": max(0, 20 - current_v2_used),
                }
                checkpoint.setdefault(
                    "transport_resume_reservations", []
                ).append(
                    {
                        "pack_id": pack_id,
                        "request_sha256": contract[
                            "canonical_request_sha256"
                        ],
                        "cache_key": contract["cache_key"],
                        "retry_ordinal": current_v2_used,
                    }
                )
                _atomic_write_json(checkpoint_path, checkpoint)
            current_attempt_ordinal = len(prior_attempts) + 1
            max_unit_retries = max(0, 4 - current_attempt_ordinal)
            max_unit_retries = min(max_unit_retries, pool.remaining)
            try:
                execution: TransportExecutionResult = execute_with_transport_retry(
                    call=call_provider,
                    identity=frozen_identity,
                    current_identity=current_identity,
                    retry_pool=pool,
                    max_transport_retries=max_unit_retries,
                    usage_snapshot=budgeted.snapshot,
                    on_attempt=record_attempt,
                    delays=(3.0, 10.0, 30.0),
                )
            except TransportRetryStopped as exc:
                retryable = bool(exc.attempts) and bool(
                    exc.attempts[-1].get("retryable_transport_error")
                )
                failure = {
                    "pack_id": pack_id,
                    "pack_index": index,
                    "error_type": type(exc.cause).__name__,
                    "error": str(exc.cause),
                    "attempts": exc.attempts,
                }
                if isinstance(exc.cause, ProviderBudgetExceeded):
                    return _execution_report(
                        status="budget_limit_reached",
                        run_dir=run_dir,
                        checkpoint=checkpoint,
                        stage4_dir=stage4_dir,
                        failure=failure,
                    )
                checkpoint["blocked_packs"][pack_id] = {
                    "status": (
                        "transport_blocked"
                        if retryable
                        else "validation_blocked"
                    ),
                    "reason": failure["error"],
                    "error_type": failure["error_type"],
                    "attempt_count": len(
                        checkpoint["attempt_history"].get(pack_id) or []
                    ),
                    "request_sha256": contract[
                        "canonical_request_sha256"
                    ],
                    "cache_key": contract["cache_key"],
                }
                _atomic_write_json(checkpoint_path, checkpoint)
                continue
            result = execution.value
            if result.parsed_result is None or capturing.last_capture is None:
                raise Stage3BR4ExecutionError(f"{pack_id}: validated result/capture missing")
            response = RelationPackResponse.model_validate(result.parsed_result)
            canonical_edges = validate_relation_response_with_coverage(
                response=response,
                payload=pack,
                coverage=frozen_coverage,
            )
            multi_reason_folded = any(
                edge.get("normalization_policy")
                == SYMMETRIC_MULTI_REASON_POLICY_VERSION
                for edge in canonical_edges
            )
            two_node_coverage_applied = any(
                edge.get("policy_version") == TWO_NODE_COVERAGE_POLICY_VERSION
                for edge in canonical_edges
            )
            capture = capturing.last_capture
            envelope = {
                "version": "stage3b-r4-relation-result-v1",
                "document_id": DOCUMENT_ID,
                "pack_id": pack_id,
                "pack_kind": pack["pack_kind"],
                "status": (
                    "provider_completed_with_symmetric_multi_reason_v1"
                    if multi_reason_folded
                    else (
                        "provider_completed_with_two_node_symmetric_coverage_v1"
                        if two_node_coverage_applied
                        else "provider_completed"
                    )
                ),
                "canonical_request_sha256": contract["canonical_request_sha256"],
                "cache_key": contract["cache_key"],
                "dependency_hash": _canonical_json_hash(pack),
                "prompt_version": contract["prompt_version"],
                "schema_version": contract["schema_version"],
                "routing_policy_version": contract["routing_policy_version"],
                "model_name": contract["model_name"],
                "model_tier": contract["model_tier"],
                "thinking_mode": contract["thinking_mode"],
                "base_validator_version": contract["validator_version"],
                "validator_version": (
                    f"{contract['validator_version']}+{PAIRWISE_POLICY_VERSION}"
                    + (
                        f"+{SYMMETRIC_MULTI_REASON_POLICY_VERSION}"
                        if multi_reason_folded
                        else (
                            f"+{TWO_NODE_COVERAGE_POLICY_VERSION}"
                            if two_node_coverage_applied
                            else ""
                        )
                    )
                ),
                "coverage_policy_version": PAIRWISE_POLICY_VERSION,
                "symmetry_registry_version": SYMMETRY_REGISTRY_VERSION,
                "coverage_mode": frozen_coverage["coverage_mode"],
                "normalization_policy": (
                    SYMMETRIC_MULTI_REASON_POLICY_VERSION
                    if multi_reason_folded
                    else (
                        TWO_NODE_COVERAGE_POLICY_VERSION
                        if two_node_coverage_applied
                        else None
                    )
                ),
                "semantic_fields_changed": False,
                "response": response.model_dump(mode="json"),
                "canonical_relation_edges": canonical_edges,
                "response_sha256": _canonical_json_hash(
                    response.model_dump(mode="json")
                ),
                "raw_capture": capture,
                "attempts": execution.attempts,
                "completed_at": datetime.now(UTC).isoformat(),
            }
            _write_json(_result_path(run_dir, pack_id), envelope)
            _write_success_cache(
                path=routed.deepseek_routing_cache_dir
                / f"{contract['cache_key']}.json",
                content=str(result.content),
                response=response,
                result=result,
                contract=contract,
                capture=capture,
                coverage=frozen_coverage,
                canonical_edges=canonical_edges,
            )
            checkpoint["blocked_packs"].pop(pack_id, None)
            checkpoint["completed_pack_ids"].append(pack_id)
            checkpoint["completed_pack_ids"] = list(
                dict.fromkeys(checkpoint["completed_pack_ids"])
            )
            checkpoint["last_completed_pack_id"] = pack_id
            checkpoint["last_completed_index"] = index
            checkpoint["cumulative_usage"] = _persist_cumulative_ledger(
                path=stage4_dir / "billable_budget_ledger.json",
                baseline=run_baseline,
                delta=budgeted.snapshot(),
            )
            _atomic_write_json(checkpoint_path, checkpoint)
        if checkpoint["blocked_packs"]:
            planned_ids = [str(pack["pack_id"]) for pack in packs]
            completed_ids = set(checkpoint["completed_pack_ids"])
            blocked_ids = set(checkpoint["blocked_packs"])
            unaccounted = sorted(
                set(planned_ids) - completed_ids - blocked_ids
            )
            matrix = {
                "version": "stage3b-r4-blocked-pack-matrix-v1",
                "document_id": DOCUMENT_ID,
                "status": "blocked_packs_pending_decision",
                "completed_count": len(completed_ids),
                "blocked_count": len(blocked_ids),
                "unaccounted_pack_ids": unaccounted,
                "blocked_packs": [
                    {
                        "pack_id": pack_id,
                        **cast(
                            dict[str, Any],
                            checkpoint["blocked_packs"][pack_id],
                        ),
                        "attempts": checkpoint["attempt_history"].get(
                            pack_id, []
                        ),
                    }
                    for pack_id in sorted(blocked_ids)
                ],
                "transport_retry_legacy": checkpoint[
                    "transport_retry_pool"
                ],
                "transport_retry_v2": checkpoint[
                    "transport_retry_v2_pool"
                ],
                "cumulative_usage": checkpoint["cumulative_usage"],
                "provider_calls_during_matrix_generation": 0,
            }
            _write_json(
                run_dir / FAST_RECOVERY_BLOCKED_MATRIX_FILENAME,
                matrix,
            )
            repair = {
                "version": "stage3b-r4-consolidated-repair-proposal-v1",
                "document_id": DOCUMENT_ID,
                "status": "awaiting_consolidated_decision",
                "blocked_matrix_sha256": _sha256_file(
                    run_dir / FAST_RECOVERY_BLOCKED_MATRIX_FILENAME
                ),
                "blocked_pack_count": len(blocked_ids),
                "blocked_status_counts": dict(
                    Counter(
                        str(row["status"])
                        for row in checkpoint["blocked_packs"].values()
                    )
                ),
                "completed_pack_count": len(completed_ids),
                "all_independent_nonblocked_packs_processed": not unaccounted,
                "provider_calls_authorized_now": 0,
                "stage3b_reconciliation_started": False,
                "stage3c_started": False,
            }
            _write_json(
                run_dir / FAST_RECOVERY_REPAIR_FILENAME,
                repair,
            )
            checkpoint["completed"] = False
            checkpoint["blocked_matrix_sha256"] = _sha256_file(
                run_dir / FAST_RECOVERY_BLOCKED_MATRIX_FILENAME
            )
            checkpoint["consolidated_repair_sha256"] = _sha256_file(
                run_dir / FAST_RECOVERY_REPAIR_FILENAME
            )
            _atomic_write_json(checkpoint_path, checkpoint)
            return _execution_report(
                status="blocked_packs_pending_decision",
                run_dir=run_dir,
                checkpoint=checkpoint,
                stage4_dir=stage4_dir,
                failure={
                    "blocked_pack_count": len(blocked_ids),
                    "blocked_matrix": (
                        run_dir / FAST_RECOVERY_BLOCKED_MATRIX_FILENAME
                    ).as_posix(),
                    "consolidated_repair": (
                        run_dir / FAST_RECOVERY_REPAIR_FILENAME
                    ).as_posix(),
                },
            )
        checkpoint["completed"] = True
        checkpoint["completed_pack_count"] = 43
        checkpoint["result_set_sha256"] = _canonical_json_hash(
            {
                path.stem: _sha256_file(path)
                for path in sorted((run_dir / "relation_results").glob("*.json"))
            }
        )
        checkpoint["completed_at"] = datetime.now(UTC).isoformat()
        _atomic_write_json(checkpoint_path, checkpoint)
    return _execution_report(
        status="provider_execution_complete",
        run_dir=run_dir,
        checkpoint=checkpoint,
        stage4_dir=stage4_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--diagnose-failure", action="store_true")
    parser.add_argument("--apply-pairwise-policy", action="store_true")
    parser.add_argument("--diagnose-pairwise-duplicate", action="store_true")
    parser.add_argument("--apply-symmetric-reverse-fold", action="store_true")
    parser.add_argument("--apply-symmetric-reason-fold", action="store_true")
    parser.add_argument("--apply-symmetric-multi-reason", action="store_true")
    parser.add_argument("--diagnose-two-node-coverage", action="store_true")
    parser.add_argument("--apply-two-node-coverage", action="store_true")
    args = parser.parse_args()
    try:
        if args.diagnose_failure:
            result = write_output_contract_repair_proposal(
                settings=Settings(),
                document_id=args.document_id,
            )
        elif args.apply_pairwise_policy:
            result = apply_pairwise_relation_coverage_policy(
                settings=Settings(),
                document_id=args.document_id,
            )
        elif args.diagnose_pairwise_duplicate:
            result = write_pairwise_duplicate_repair_proposal(
                settings=Settings(),
                document_id=args.document_id,
            )
        elif args.apply_symmetric_reverse_fold:
            result = apply_symmetric_reverse_duplicate_fold(
                settings=Settings(),
                document_id=args.document_id,
            )
        elif args.apply_symmetric_reason_fold:
            result = apply_symmetric_reason_variant_fold(
                settings=Settings(),
                document_id=args.document_id,
            )
        elif args.apply_symmetric_multi_reason:
            result = apply_symmetric_edge_multi_reason(
                settings=Settings(),
                document_id=args.document_id,
            )
        elif args.diagnose_two_node_coverage:
            result = write_two_node_coverage_repair_proposal(
                settings=Settings(),
                document_id=args.document_id,
            )
        elif args.apply_two_node_coverage:
            result = apply_two_node_symmetric_coverage(
                settings=Settings(),
                document_id=args.document_id,
            )
        else:
            result = execute_stage3b_r4(
                settings=Settings(),
                document_id=args.document_id,
                resume=args.resume,
                preflight_only=args.preflight_only,
            )
    except Stage3BR4ExecutionError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
