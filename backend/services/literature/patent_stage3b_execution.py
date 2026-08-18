"""Execute the frozen PAT-666252D84970 Stage 3B relation plan."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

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
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.domain.unified_extraction_schemas import (
    FormulationFact,
    SampleRelationType,
    SampleRole,
    SynthesisProcedure,
    ValueBasis,
    canonical_document_package_payload,
)
from backend.llm.budget import BudgetedRoutedProvider, ProviderBudgetExceeded
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing import create_routed_executor
from backend.llm.routing.executor import _payload_hash
from backend.llm.routing.models import ThinkingMode
from backend.llm.routing.policies import load_routing_policy
from backend.services.artifact_manifest import ArtifactManifestService
from backend.services.literature.parsers.base import sha256_file
from backend.services.literature.patent_stage3b_zero_call_planner import (
    BASELINE_LEDGER,
    DOCUMENT_ID,
    PROMPT_VERSION,
    REVISION_NAME,
    SCHEMA_VERSION,
    SOURCE_SHA256,
    STAGE3A_FILES,
    _canonical_hash,
    _ledger,
    _paths,
    _read_json,
    _read_jsonl,
    _request_contract,
    _runtime_request_components,
)
from backend.services.literature.provider_raw_capture import (
    RawCaptureContext,
    RawCapturingRoutedProvider,
    load_verified_raw_capture,
)
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_execution_r1_runner import (
    _execution_settings,
)
from backend.services.literature.stage3a_pipeline import (
    _build_validation_context,
    _load_stage2_artifacts,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3b_pipeline import (
    STAGE3B_PROMPT_VERSIONS,
    Stage3BPipelineService,
    _State,
    validate_stage3b_artifact_set,
)
from backend.services.literature.stage3b_validation import stable_id
from backend.services.literature.stage3b_zero_call_planner import (
    RelationPackResponse,
)
from backend.services.literature.transport_retry import (
    RequestIdentity,
    TransportRetryPool,
    TransportRetryStopped,
    execute_with_transport_retry,
)

PLAN_HASHES = {
    "stage3b_input_snapshot.jsonl": (
        "c02c24a269b782022f9affcebc5ec3e42dfffeca3d326a5d7ba5ac82c1d8ee98"
    ),
    "stage3b_input_snapshot_manifest.json": (
        "b9c9d7f20a497983457072ce1fef3d4c5b9e952cc138cf87462ab5b0c670f4eb"
    ),
    "stage3b_deterministic_preresolution.json": (
        "a1ad119f96c0f9bd45812391ab30b1fa5fa469740186ce3368bc10636fdb90b9"
    ),
    "stage3b_inheritance_materialization_plan.json": (
        "aaf736ee68f1ceab206b810f10eaef5fc9bf5425e925bfdbc4e03b2e85694d5a"
    ),
    "stage3b_measurement_linkage_matrix.json": (
        "ca33b99e5c725bba346d59d11c99dcd48165edc423c4b6b0033b715d9a791b0f"
    ),
    "stage3b_relation_packs.jsonl": (
        "6d1bb66da032d214f1cb63cb34fa9210d138f68cdab2c21dc91ffcda1b959da8"
    ),
    "stage3b_output_feasibility.json": (
        "70101c5fa669161b06d8db8dc4de963f95e2964c8da85875dbe37ab828c62bee"
    ),
    "stage3b_budget_proposal.json": (
        "d8a7bb501eaf5ece2ad618b5603533e46539b28846731e8a38a9fd8b96fd43de"
    ),
    "stage3b_stability_proof.json": (
        "d88d88f37e9950fae728a54bdfdcd99eafa289c7d30c2810c3ad1336935ae4b5"
    ),
}
STAGE3A_HASHES = {
    "extraction_candidates.jsonl": (
        "4968d59085ce8fa0df3fb160744a576b59e4d046772e8e9da806f9314d59999c"
    ),
    "patent_stage3a_evidence_dispositions.jsonl": (
        "8e03c29773755945e691a4e1acc60a5b129c710d488f30bc3722576ab12cada6"
    ),
}
HARD_LIMITS = {
    "provider_calls": 52,
    "input_tokens": 582_921,
    "output_tokens": 251_356,
}
ACTIVE_REVISION = "patent-stage3b-execution-r1"
TERMINAL_STATUSES = {
    "validated_canonical_relation",
    "validated_distinct_relation",
    "unresolved_for_review",
    "quarantined_dependency",
    "excluded_invalid",
}
SYMMETRIC_DECISIONS = {"same_sample", "distinct_sample"}


class PatentStage3BExecutionError(RuntimeError):
    """Frozen Stage 3B execution failed closed."""


class RelaxedRelationSuggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_candidate_id: str = Field(min_length=1, max_length=96)
    target_candidate_id: str | None = Field(default=None, max_length=96)
    target_canonical_id: str | None = Field(default=None, max_length=96)
    decision: Literal[
        "same_sample",
        "alias_of",
        "variant_of",
        "control_for",
        "member_of_series",
        "supports_existing_method",
        "distinct_sample",
        "unresolved",
    ]
    evidence_ids: list[str] = Field(default_factory=list, max_length=24)
    reason: str = Field(min_length=1, max_length=2048)
    confidence: float = Field(ge=0, le=1)


class RelaxedRelationPackResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pack_id: str = Field(min_length=1, max_length=96)
    suggestions: list[RelaxedRelationSuggestion] = Field(
        default_factory=list,
        max_length=10,
    )


class _FrozenRouter:
    def __init__(self, base: Any) -> None:
        self._base = base

    def route(self, context: Any) -> Any:
        decision = self._base.route(context)
        return decision.model_copy(
            update={
                "thinking_mode": ThinkingMode.DISABLED,
                "reasoning_effort": None,
                "max_output_tokens": 6000,
                "max_retries": 0,
                "route_override": True,
                "override_reason": "frozen_patent_stage3b_local_pack",
            }
        )


def _canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _canonical_jsonl(rows: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _write_once(path: Path, data: bytes) -> None:
    if path.is_file():
        if path.read_bytes() != data:
            raise PatentStage3BExecutionError(f"write-once artifact changed: {path}")
        return
    _atomic_write(path, data)


def _write_jsonl(path: Path, rows: list[Any]) -> None:
    payload = [row.model_dump(mode="json") if hasattr(row, "model_dump") else row for row in rows]
    _atomic_write(path, _canonical_jsonl(cast(list[dict[str, Any]], payload)))


def _execution_paths(settings: Settings) -> dict[str, Path]:
    paths = _paths(settings)
    active = paths["stage3b_root"] / "revisions" / ACTIVE_REVISION
    return {
        **paths,
        "active": active,
        "results": active / "relation_results",
        "checkpoint": active / "stage3b_execution_checkpoint.json",
        "pointer": paths["stage3b_root"] / "stage3b_active_revision.json",
    }


def _cumulative_usage(
    *,
    baseline: dict[str, int],
    budgeted: BudgetedRoutedProvider,
) -> dict[str, int]:
    delta = budgeted.snapshot()
    value = {
        "provider_calls": baseline["provider_calls"] + delta["billable_calls"],
        "input_tokens": baseline["input_tokens"] + delta["input_tokens"],
        "output_tokens": baseline["output_tokens"] + delta["output_tokens"],
        "cache_hits": baseline["cache_hits"],
    }
    for key in ("provider_calls", "input_tokens", "output_tokens"):
        if value[key] > HARD_LIMITS[key]:
            raise PatentStage3BExecutionError(f"cumulative {key} limit exceeded")
    return value


def _preflight(
    settings: Settings,
    paths: dict[str, Path],
    *,
    require_baseline: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    for filename, expected in PLAN_HASHES.items():
        if sha256_file(paths["revision"] / filename) != expected:
            raise PatentStage3BExecutionError(f"frozen plan changed: {filename}")
    if sha256_file(paths["source"]) != SOURCE_SHA256:
        raise PatentStage3BExecutionError("source SHA changed")
    if not validate_stage3a_artifact_set(paths["stage3a"]).get("valid"):
        raise PatentStage3BExecutionError("active Stage 3A is invalid")
    for filename, expected in STAGE3A_HASHES.items():
        if sha256_file(paths["stage3a"] / filename) != expected:
            raise PatentStage3BExecutionError(f"Stage 3A changed: {filename}")
    if require_baseline and _ledger(paths["ledger"]) != BASELINE_LEDGER:
        raise PatentStage3BExecutionError("ledger baseline changed")
    packs = _read_jsonl(paths["revision"] / "stage3b_relation_packs.jsonl")
    feasibility = _read_json(paths["revision"] / "stage3b_output_feasibility.json")
    contracts = cast(list[dict[str, Any]], feasibility["contracts"])
    if len(packs) != 7 or len(contracts) != 7:
        raise PatentStage3BExecutionError("frozen pack count changed")
    if Counter(str(row["pack_kind"]) for row in packs) != {
        "sample_identity": 2,
        "procedure_assignment": 5,
    }:
        raise PatentStage3BExecutionError("frozen pack kind distribution changed")
    rebuilt = [_request_contract(settings, paths["revision"], pack) for pack in packs]
    for planned, current in zip(contracts, rebuilt, strict=True):
        keys = (
            "canonical_request_sha256",
            "cache_key",
            "model_name",
            "model_tier",
            "thinking_mode",
            "configured_max_output_tokens",
            "serialized_request_token_count",
        )
        if any(planned[key] != current[key] for key in keys):
            raise PatentStage3BExecutionError(
                f"{planned['pack_id']}: frozen request identity changed"
            )
        if planned["model_tier"] != "pro" or planned["thinking_mode"] != "disabled":
            raise PatentStage3BExecutionError("route/thinking changed")
    target_ids = [str(target) for pack in packs for target in pack["target_candidate_ids"]]
    if len(target_ids) != len(set(target_ids)):
        raise PatentStage3BExecutionError("same-wave target overlap")
    if any(pack.get("same_wave_dependencies") for pack in packs):
        raise PatentStage3BExecutionError("same-wave dependency appeared")
    inheritance = _read_json(paths["revision"] / "stage3b_inheritance_materialization_plan.json")
    relation = inheritance["relation"]
    if (
        relation["source_sample_id"] != "SMP-B3AB2E10516FBF2B"
        or relation["target_sample_id"] != "SMP-E5F98F16FFE62B05"
        or relation["evidence_ids"] != ["EVD-8A6EF611E8FD2DDBA6B9"]
        or inheritance["measurement_inherited_count"] != 0
        or inheritance["test_method_inherited_count"] != 0
    ):
        raise PatentStage3BExecutionError("inheritance contract changed")
    return packs, contracts, inheritance


def _identity(pack: dict[str, Any], contract: dict[str, Any]) -> RequestIdentity:
    return RequestIdentity(
        canonical_request_sha256=str(contract["canonical_request_sha256"]),
        cache_key=str(contract["cache_key"]),
        dependency_hash=_canonical_hash(pack),
        model_name=str(contract["model_name"]),
        model_tier=str(contract["model_tier"]),
        thinking_mode=str(contract["thinking_mode"]),
        reasoning_effort=contract.get("reasoning_effort"),
        configured_max_output_tokens=int(contract["configured_max_output_tokens"]),
    )


def _validate_response(
    raw: dict[str, Any],
    pack: dict[str, Any],
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    response = RelaxedRelationPackResponse.model_validate(raw)
    if response.pack_id != pack["pack_id"]:
        raise PatentStage3BExecutionError("response pack ID changed")
    targets = {str(value) for value in pack["target_candidate_ids"]}
    candidates = {str(value) for value in pack["candidate_ids"]}
    evidence = {str(value) for value in pack["allowed_evidence_ids"]}
    canonical = {
        str(value)
        for value in (
            list(pack["allowed_canonical_sample_ids"])
            + list(pack["allowed_canonical_test_method_ids"])
        )
    }
    rows = [row.model_dump(mode="json") for row in response.suggestions]
    for row in rows:
        if row["source_candidate_id"] not in candidates:
            raise PatentStage3BExecutionError("response source outside pack")
        if row["target_candidate_id"] not in {None, ""} and (
            row["target_candidate_id"] not in candidates
        ):
            raise PatentStage3BExecutionError("response target outside pack")
        if row["target_canonical_id"] not in {None, ""} and (
            row["target_canonical_id"] not in canonical
        ):
            raise PatentStage3BExecutionError("response canonical ID outside pack")
        if row["decision"] != "unresolved" and (
            not row["evidence_ids"] or not set(row["evidence_ids"]).issubset(evidence)
        ):
            raise PatentStage3BExecutionError("response evidence outside pack")
        if row["decision"] == "unresolved" and not set(row["evidence_ids"]).issubset(evidence):
            raise PatentStage3BExecutionError("unresolved evidence outside pack")

    source_ids = [str(row["source_candidate_id"]) for row in rows]
    if len(source_ids) == len(set(source_ids)) and set(source_ids) == targets:
        terminal = (
            "unresolved_for_review"
            if all(row["decision"] == "unresolved" for row in rows)
            else (
                "validated_distinct_relation"
                if all(row["decision"] == "distinct_sample" for row in rows)
                else "validated_canonical_relation"
            )
        )
        return (
            terminal,
            rows,
            {
                "coverage_mode": "node_set_exact",
                "target_count": len(targets),
                "covered_count": len(source_ids),
            },
        )

    if pack["pack_kind"] != "sample_identity":
        raise PatentStage3BExecutionError("procedure target coverage changed")
    expected = {tuple(sorted(pair)) for pair in combinations(sorted(targets), 2)}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        source = str(row["source_candidate_id"])
        target = str(row["target_candidate_id"] or "")
        if (
            source == target
            or source not in targets
            or target not in targets
            or row["decision"] not in SYMMETRIC_DECISIONS
        ):
            raise PatentStage3BExecutionError("invalid symmetric sample edge")
        pair = tuple(sorted((source, target)))
        grouped[cast(tuple[str, str], pair)].append(row)
    if set(grouped) != expected:
        raise PatentStage3BExecutionError("unordered pair coverage changed")
    canonical_edges: list[dict[str, Any]] = []
    for pair, variants in sorted(grouped.items()):
        semantic = {
            (
                row["decision"],
                tuple(sorted(row["evidence_ids"])),
                row["confidence"],
            )
            for row in variants
        }
        if len(semantic) != 1 or len(variants) > 2:
            raise PatentStage3BExecutionError("symmetric pair semantic conflict")
        canonical_edges.append(
            {
                "source_candidate_id": pair[0],
                "target_candidate_id": pair[1],
                "decision": variants[0]["decision"],
                "evidence_ids": sorted(set(variants[0]["evidence_ids"])),
                "confidence": variants[0]["confidence"],
                "reason_variants": [
                    {
                        "source_candidate_id": row["source_candidate_id"],
                        "target_candidate_id": row["target_candidate_id"],
                        "reason": row["reason"],
                        "raw_record_index": rows.index(row),
                    }
                    for row in variants
                ],
                "semantic_relation_changed": False,
                "reason_information_dropped": False,
            }
        )
    terminal = (
        "validated_distinct_relation"
        if all(row["decision"] == "distinct_sample" for row in canonical_edges)
        else "validated_canonical_relation"
    )
    return (
        terminal,
        canonical_edges,
        {
            "coverage_mode": "unordered_pair_exact",
            "expected_pair_count": len(expected),
            "covered_pair_count": len(canonical_edges),
        },
    )


def _terminal_from_failure(pack: dict[str, Any], message: str) -> str:
    if pack["pack_kind"] == "procedure_assignment":
        return "quarantined_dependency"
    if "conflict" in message.lower():
        return "excluded_invalid"
    return "unresolved_for_review"


def _sample_state(
    *,
    preresolution: dict[str, Any],
    terminal_results: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> tuple[_State, dict[str, str], dict[str, str]]:
    state = _State()
    candidate_by_id = {str(row["candidate_id"]): row for row in candidates}
    candidate_to_sample: dict[str, str] = {}
    for row in preresolution["sample_identity"]["canonical_sample_candidates"]:
        candidate_ids = [str(value) for value in row["candidate_ids"]]
        candidate = candidate_by_id[candidate_ids[0]]
        payload = candidate.get("raw_payload") or {}
        label = str(
            payload.get("sample_code_raw")
            or payload.get("local_ref")
            or row.get("example_scope")
            or row["canonical_sample_id"]
        )
        role_raw = str(payload.get("sample_role") or "unknown")
        try:
            role = SampleRole(role_raw)
        except ValueError:
            role = SampleRole.UNKNOWN
        entry = SampleRegistryEntry(
            sample_id=str(row["canonical_sample_id"]),
            document_id=DOCUMENT_ID,
            sample_code=label,
            normalized_sample_code=label.strip().casefold(),
            aliases=[],
            sample_role=role,
            # The extractor's stable local_ref is an explicit document-local code.
            # Preserve the planner rule separately in result lineage; the formal
            # Sample contract accepts only its canonical creation-basis vocabulary.
            creation_basis="exact_sample_code",
            source_candidate_ids=candidate_ids,
            identity_evidence_ids=[str(value) for value in row["evidence_ids"]],
        )
        state.samples.append(entry)
        for candidate_id in candidate_ids:
            candidate_to_sample[candidate_id] = entry.sample_id
        state.code_to_sample[label] = entry.sample_id
        local_ref = payload.get("local_ref")
        if local_ref:
            state.code_to_sample[str(local_ref)] = entry.sample_id

    procedure_links: dict[str, str] = {}
    for result in terminal_results:
        if result["terminal_status"] not in {
            "validated_canonical_relation",
            "validated_distinct_relation",
        }:
            continue
        for suggestion in result["canonical_suggestions"]:
            source = str(suggestion["source_candidate_id"])
            target_canonical = suggestion.get("target_canonical_id")
            target_candidate = suggestion.get("target_candidate_id")
            if result["pack_kind"] == "sample_identity":
                chosen = (
                    str(target_canonical)
                    if target_canonical
                    else candidate_to_sample.get(str(target_candidate))
                )
                if suggestion["decision"] in {"same_sample", "alias_of"} and chosen:
                    candidate_to_sample[source] = chosen
            elif target_canonical and suggestion["decision"] != "unresolved":
                procedure_links[source] = str(target_canonical)
    return state, candidate_to_sample, procedure_links


def _reconcile(
    *,
    settings: Settings,
    paths: dict[str, Path],
    terminal_results: list[dict[str, Any]],
    inheritance: dict[str, Any],
    cumulative: dict[str, int],
    checkpoint: dict[str, Any],
) -> dict[str, Any]:
    candidates = _read_jsonl(paths["stage3a"] / STAGE3A_FILES["candidate"])
    candidate_by_id = {str(row["candidate_id"]): row for row in candidates}
    preresolution = _read_json(paths["revision"] / "stage3b_deterministic_preresolution.json")
    state, candidate_to_sample, procedure_links = _sample_state(
        preresolution=preresolution,
        terminal_results=terminal_results,
        candidates=candidates,
    )
    relation = inheritance["relation"]
    state.relations.append(
        SampleRelationEdge(
            relation_id=str(relation["relation_id"]),
            document_id=DOCUMENT_ID,
            source_sample_id=str(relation["target_sample_id"]),
            target_sample_id=str(relation["source_sample_id"]),
            relation_type=SampleRelationType.MODIFIED_FROM,
            evidence_ids=[str(value) for value in relation["evidence_ids"]],
            source_candidate_ids=[],
            notes="Comparative Example 2 inherits unchanged fields from Example 1.",
        )
    )
    for sample in state.samples:
        if sample.sample_id == str(relation["target_sample_id"]):
            sample.identity_evidence_ids = sorted(
                {
                    *sample.identity_evidence_ids,
                    *[str(value) for value in relation["evidence_ids"]],
                }
            )
    state.series.append(
        ExperimentSeriesRecord(
            series_id=stable_id("SERIES", DOCUMENT_ID, "examples"),
            document_id=DOCUMENT_ID,
            name="Patent executed examples and comparative examples",
            sample_ids=sorted(sample.sample_id for sample in state.samples),
            evidence_ids=[str(value) for value in relation["evidence_ids"]],
        )
    )
    for sample in state.samples:
        sample.series_id = state.series[0].series_id
    artifacts = _load_stage2_artifacts(paths["stage2"])
    ctx = _build_validation_context(DOCUMENT_ID, artifacts)
    package = Stage3BPipelineService(settings)._build_document_package(  # noqa: SLF001
        document_id=DOCUMENT_ID,
        source_hash=SOURCE_SHA256,
        artifacts=artifacts,
        candidates=candidates,
        ctx=ctx,
        state=state,
    )
    package.measurements = []
    package.aggregate_statistics = []

    # Procedure linkage must follow the validated per-candidate assignment.
    steps_by_sample: dict[str, list[Any]] = defaultdict(list)
    all_steps = [step for procedure in package.procedures for step in procedure.steps]
    for step in all_steps:
        candidate_id = next(
            (
                str(row["candidate_id"])
                for row in candidates
                if stable_id("STEP", str(row["candidate_id"])) == step.step_id
            ),
            None,
        )
        if candidate_id and candidate_id in procedure_links:
            steps_by_sample[procedure_links[candidate_id]].append(step)
    package.procedures = [
        SynthesisProcedure(
            procedure_id=stable_id("PROC", DOCUMENT_ID, sample_id),
            document_id=DOCUMENT_ID,
            name=f"resolved procedure for {sample_id}",
            sample_ids=[sample_id],
            steps=[
                step.model_copy(
                    update={
                        "procedure_id": stable_id("PROC", DOCUMENT_ID, sample_id),
                        "sequence": index,
                    }
                )
                for index, step in enumerate(steps, start=1)
            ],
        )
        for sample_id, steps in sorted(steps_by_sample.items())
        if steps
    ]

    # Materialize the four approved inherited facts in addition to their sources.
    existing_fact_ids = {fact.fact_id for fact in package.formulation_facts}
    inherited_rows: list[dict[str, Any]] = []
    for row in inheritance["effective_formulation_procedure_view"]:
        source_id = str(row["source_entity_id"])
        source = candidate_by_id[source_id]
        payload = source["raw_payload"]
        source_fact_id = stable_id("FACT", source_id)
        if source_fact_id not in existing_fact_ids:
            package.formulation_facts.append(
                FormulationFact(
                    fact_id=source_fact_id,
                    document_id=DOCUMENT_ID,
                    sample_id=str(relation["source_sample_id"]),
                    canonical_field_code=str(payload["canonical_field_code"]),
                    material_name_raw=payload.get("material_name_raw"),
                    raw_value=payload.get("raw_value"),
                    raw_unit=payload.get("raw_unit"),
                    value_basis=ValueBasis(str(payload.get("value_basis") or "as_reported")),
                    evidence_ids=[str(value) for value in source["evidence_ids"]],
                )
            )
            existing_fact_ids.add(source_fact_id)
        inherited_fact = FormulationFact(
            fact_id=str(row["derived_entity_id"]),
            document_id=DOCUMENT_ID,
            sample_id=str(row["target_sample_id"]),
            canonical_field_code=str(payload["canonical_field_code"]),
            material_name_raw=payload.get("material_name_raw"),
            raw_value=payload.get("raw_value"),
            raw_unit=payload.get("raw_unit"),
            value_basis=ValueBasis(str(payload.get("value_basis") or "as_reported")),
            evidence_ids=sorted(
                {
                    *[str(value) for value in row["source_fact_evidence_ids"]],
                    *[str(value) for value in row["inheritance_evidence_ids"]],
                }
            ),
        )
        package.formulation_facts.append(inherited_fact)
        inherited_rows.append(
            {
                **row,
                "source_fact_id": source_fact_id,
                "target_fact_id": inherited_fact.fact_id,
                "materialized": True,
            }
        )

    override_candidate = candidate_by_id[str(inheritance["override"]["source_entity_ids"][0])]
    override_valid = (
        override_candidate["candidate_type"] == "formulation_fact"
        and (override_candidate.get("raw_payload") or {}).get("material_name_raw")
        == inheritance["override"]["replaced_material"]
    )
    override_disposition = (
        "materialized"
        if override_valid
        else "unresolved_for_review_source_candidate_is_not_formulation_fact"
    )

    formal_ids = {
        "sample": {row.sample_id for row in package.samples},
        "formulation_fact": {row.fact_id for row in package.formulation_facts},
        "procedure_step": {
            step.step_id for procedure in package.procedures for step in procedure.steps
        },
        "test_method": {row.test_method_id for row in package.test_methods},
    }
    resolutions: list[CandidateResolutionRecord] = []
    unresolved = quarantined = dropped = duplicate = 0
    provider_targets = {
        target for result in terminal_results for target in result["target_candidate_ids"]
    }
    terminal_by_target = {
        target: result["terminal_status"]
        for result in terminal_results
        for target in result["target_candidate_ids"]
    }
    inherited_source = set(inheritance["inherited_source_entity_ids"])
    for candidate in candidates:
        candidate_id = str(candidate["candidate_id"])
        candidate_type = str(candidate["candidate_type"])
        status = str(candidate["validation_status"])
        resolution_status = ResolutionStatus.QUARANTINED
        disposition = f"preserve_stage3a_{status}"
        formal_type = formal_id = sample_id = method_id = None
        issue_codes: list[Stage3BIssueCode] = []
        if status == "dropped":
            resolution_status = ResolutionStatus.DROPPED
            disposition = "excluded_stage3a_dropped"
            dropped += 1
        elif status == "duplicate":
            resolution_status = ResolutionStatus.RESOLVED
            disposition = "canonical_alias_not_materialized"
            duplicate += 1
        elif candidate_type == "sample_mention" and candidate_id in candidate_to_sample:
            resolution_status = ResolutionStatus.PROMOTED
            disposition = "canonical_sample"
            formal_type = "sample"
            formal_id = sample_id = candidate_to_sample[candidate_id]
        elif candidate_id in inherited_source:
            resolution_status = ResolutionStatus.PROMOTED
            disposition = "source_and_inherited_formulation_materialized"
            formal_type = "formulation_fact"
            formal_id = stable_id("FACT", candidate_id)
            sample_id = str(relation["source_sample_id"])
        elif candidate_type == "procedure_step":
            expected = stable_id("STEP", candidate_id)
            if expected in formal_ids["procedure_step"]:
                resolution_status = ResolutionStatus.PROMOTED
                disposition = "procedure_assignment_validated"
                formal_type = "procedure_step"
                formal_id = expected
                sample_id = procedure_links.get(candidate_id)
            else:
                terminal = terminal_by_target.get(candidate_id)
                resolution_status = (
                    ResolutionStatus.UNRESOLVED
                    if terminal == "unresolved_for_review"
                    else ResolutionStatus.QUARANTINED
                )
                disposition = terminal or "procedure_not_formal"
                issue_codes = [Stage3BIssueCode.PROCEDURE_UNMAPPED_RETAINED]
        elif candidate_type == "test_method" and status == "validated":
            matching = [
                method_id
                for method_id in formal_ids["test_method"]
                if any(
                    candidate_id in row["candidate_ids"]
                    and row["canonical_test_method_id"] == method_id
                    for row in preresolution["test_method_identity"]["canonical_methods"]
                )
            ]
            if len(matching) == 1:
                resolution_status = ResolutionStatus.PROMOTED
                disposition = "canonical_test_method"
                formal_type = "test_method"
                formal_id = method_id = matching[0]
            else:
                resolution_status = ResolutionStatus.QUARANTINED
                disposition = "test_method_not_canonical"
        elif candidate_type == "measurement":
            resolution_status = ResolutionStatus.QUARANTINED
            disposition = next(
                (
                    str(row["classification"])
                    for row in _read_json(
                        paths["revision"] / "stage3b_measurement_linkage_matrix.json"
                    )["rows"]
                    if row["candidate_id"] == candidate_id
                ),
                "measurement_excluded",
            )
            quarantined += 1
            issue_codes = [Stage3BIssueCode.MEASUREMENT_LINK_MISSING]
        elif candidate_id in provider_targets:
            terminal = terminal_by_target[candidate_id]
            resolution_status = (
                ResolutionStatus.UNRESOLVED
                if terminal == "unresolved_for_review"
                else ResolutionStatus.QUARANTINED
            )
            disposition = terminal
        elif status == "unmapped":
            resolution_status = ResolutionStatus.UNRESOLVED
            unresolved += 1
        else:
            quarantined += 1
        resolutions.append(
            CandidateResolutionRecord(
                resolution_id=stable_id("RES", candidate_id, ACTIVE_REVISION),
                document_id=DOCUMENT_ID,
                candidate_id=candidate_id,
                candidate_type=candidate_type,
                status=resolution_status,
                disposition=disposition,
                formal_entity_type=formal_type,
                formal_entity_id=formal_id,
                sample_id=sample_id,
                test_method_id=method_id,
                issue_codes=issue_codes,
                evidence_ids=[str(value) for value in candidate.get("evidence_ids") or []],
                details={
                    "stage3a_validation_status": status,
                    "provider_target": candidate_id in provider_targets,
                    "dropped_dependency_revived": False,
                },
            )
        )
    state.resolutions = resolutions
    state.issues = [
        ResolutionIssue(
            issue_id=stable_id("ISSUE", DOCUMENT_ID, "override"),
            document_id=DOCUMENT_ID,
            issue_code=Stage3BIssueCode.CROSS_PACK_AMBIGUOUS,
            severity="warning",
            message="S7 override source candidate is a Sample mention, not a FormulationFact.",
            candidate_id=str(override_candidate["candidate_id"]),
            evidence_ids=[str(value) for value in inheritance["override"]["evidence_ids"]],
            details={"disposition": override_disposition},
        )
    ]
    active_artifacts = paths["active"] / "active_artifacts"
    metadata = Stage3BArtifactMetadata(
        document_id=DOCUMENT_ID,
        source_hash=SOURCE_SHA256,
        stage2_artifact_version=str(
            artifacts["stage2_report"].get("artifact_version") or "unknown"
        ),
        stage3a_artifact_version=str(
            _read_json(paths["stage3a"] / "stage3a_report.json").get("artifact_version")
            or "unknown"
        ),
        prompt_versions={**STAGE3B_PROMPT_VERSIONS, "relation_pack": PROMPT_VERSION},
        routing_policy_version=load_routing_policy(settings).version,
        provider_provenance=ArtifactExecutionProvenance.DEEPSEEK,
        patent_inheritance_status="materialized_with_override_unresolved",
    )
    usage = Stage3BUsageReport(
        **metadata.model_dump(),
        provider_calls=cumulative["provider_calls"],
        real_provider_calls=cumulative["provider_calls"],
        cache_hits=cumulative["cache_hits"],
        input_tokens=cumulative["input_tokens"],
        output_tokens=cumulative["output_tokens"],
        routes=["literature_stage3b_relation_resolution:pro:disabled"],
        mock_calls=0,
        fallback_calls=0,
    )
    status_counts = Counter(row.status.value for row in resolutions)
    report = Stage3BReport(
        **metadata.model_dump(),
        status="resolved",
        sample_count_before_merge=31,
        sample_count_after_merge=len(package.samples),
        experiment_series_count=len(package.experiment_series),
        relation_counts=Counter(edge.relation_type.value for edge in state.relations),
        formal_counts={
            "samples": len(package.samples),
            "formulation_facts": len(package.formulation_facts),
            "procedure_steps": sum(len(row.steps) for row in package.procedures),
            "test_methods": len(package.test_methods),
            "measurements": 0,
            "aggregate_statistics": 0,
        },
        unresolved_count=status_counts[ResolutionStatus.UNRESOLVED.value],
        quarantined_count=status_counts[ResolutionStatus.QUARANTINED.value],
        conflict_count=status_counts[ResolutionStatus.CONFLICT.value],
        orphan_measurement_count=0,
        warnings=[
            "Formal Measurement count is zero by evidence/linkage gate.",
            "S7 override remains unresolved because its source candidate is not a FormulationFact.",
        ],
        errors=[],
    )
    _write_jsonl(active_artifacts / "experiment_series.jsonl", state.series)
    _write_jsonl(active_artifacts / "sample_registry.jsonl", state.samples)
    _write_jsonl(active_artifacts / "sample_relations.jsonl", state.relations)
    _write_jsonl(active_artifacts / "candidate_resolution.jsonl", resolutions)
    _write_jsonl(active_artifacts / "resolution_issues.jsonl", state.issues)
    _write_jsonl(active_artifacts / "measurement_value_audit.jsonl", [])
    _atomic_write(
        active_artifacts / "resolved_document_package.json",
        _canonical_bytes(canonical_document_package_payload(package)),
    )
    _atomic_write(
        active_artifacts / "usage_report.json",
        _canonical_bytes(usage.model_dump(mode="json")),
    )
    _atomic_write(
        active_artifacts / "stage3b_report.json",
        _canonical_bytes(report.model_dump(mode="json")),
    )
    validation = validate_stage3b_artifact_set(active_artifacts)
    if not validation["valid"]:
        raise PatentStage3BExecutionError(
            "active artifact validation failed: " + "; ".join(validation["issues"])
        )
    active_hashes = {
        path.name: sha256_file(path)
        for path in sorted(active_artifacts.iterdir())
        if path.is_file()
    }
    reconciliation = {
        "version": "patent-stage3b-reconciliation-v1",
        "document_id": DOCUMENT_ID,
        "status": "valid",
        "canonical_sample_count": len(package.samples),
        "sample_cluster_count": len(package.samples),
        "examples_comparatives_kept_distinct": True,
        "experiment_series_count": len(package.experiment_series),
        "canonical_test_method_count": len(package.test_methods),
        "procedure_step_count": sum(len(row.steps) for row in package.procedures),
        "inherited_formulation_facts": inherited_rows,
        "inherited_formulation_fact_count": len(inherited_rows),
        "override_disposition": override_disposition,
        "formal_measurement_count": 0,
        "formal_measurement_orphan_count": 0,
        "claims_promoted": 0,
        "unresolved_table_cell_promoted": 0,
        "dropped_dependency_revived": 0,
        "duplicate_entity_materialized": 0,
        "status_counts": dict(sorted(status_counts.items())),
        "pack_terminal_counts": dict(
            sorted(Counter(row["terminal_status"] for row in terminal_results).items())
        ),
        "active_artifact_hashes": active_hashes,
        "checkpoint_sha256": sha256_file(paths["checkpoint"]),
        "artifact_validation": validation,
    }
    _write_once(
        paths["active"] / "stage3b_reconciliation_report.json",
        _canonical_bytes(reconciliation),
    )
    pointer = {
        "version": "stage3b-active-revision-pointer-v1",
        "document_id": DOCUMENT_ID,
        "revision": ACTIVE_REVISION,
        "active_artifact_dir": "active_artifacts",
        "stage3a_candidate_sha256": STAGE3A_HASHES["extraction_candidates.jsonl"],
        "active_artifact_hashes": active_hashes,
    }
    _atomic_write(paths["pointer"], _canonical_bytes(pointer))
    return reconciliation


def execute_patent_stage3b(
    *,
    settings: Settings,
    resume: bool,
    preflight_only: bool = False,
) -> dict[str, Any]:
    paths = _execution_paths(settings)
    checkpoint = _read_json(paths["checkpoint"]) if paths["checkpoint"].is_file() else None
    packs, contracts, inheritance = _preflight(
        settings,
        paths,
        require_baseline=checkpoint is None,
    )
    if checkpoint and checkpoint.get("completed"):
        before = _ledger(paths["ledger"])
        artifact_hashes = cast(dict[str, str], checkpoint["active_artifact_hashes"])
        for filename, expected in artifact_hashes.items():
            if sha256_file(paths["active"] / "active_artifacts" / filename) != expected:
                raise PatentStage3BExecutionError("active artifact changed on resume")
        return {
            "status": "valid",
            "resumed": True,
            "new_billable_calls": 0,
            "ledger": before,
            "active_revision": ACTIVE_REVISION,
            "active_artifact_hashes": artifact_hashes,
        }
    if preflight_only:
        return {
            "status": "preflight_passed",
            "provider_calls": 0,
            "pack_count": 7,
            "ledger": _ledger(paths["ledger"]),
        }
    paths["active"].mkdir(parents=True, exist_ok=True)
    if checkpoint is None:
        checkpoint = {
            "version": "patent-stage3b-execution-checkpoint-v1",
            "document_id": DOCUMENT_ID,
            "completed": False,
            "plan_revision": REVISION_NAME,
            "plan_hashes": PLAN_HASHES,
            "completed_pack_ids": [],
            "terminal_results": {},
            "attempt_history": {},
            "transport_retry_pool": {"used": 0, "limit": 3, "remaining": 3},
            "cumulative_usage": BASELINE_LEDGER,
        }
        _atomic_write(paths["checkpoint"], _canonical_bytes(checkpoint))
    elif _ledger(paths["ledger"]) != checkpoint["cumulative_usage"]:
        raise PatentStage3BExecutionError("checkpoint/ledger mismatch")
    baseline = _ledger(paths["ledger"])
    remaining = RealAPIBudget(
        max_billable_calls=HARD_LIMITS["provider_calls"] - baseline["provider_calls"],
        max_input_tokens=HARD_LIMITS["input_tokens"] - baseline["input_tokens"],
        max_output_tokens=HARD_LIMITS["output_tokens"] - baseline["output_tokens"],
    )
    routed = _execution_settings(settings, paths["revision"]).model_copy(
        update={"aquapu_allow_real_api": True}
    )
    budgeted = BudgetedRoutedProvider(DeepSeekClient(routed, MockLLMClient()), remaining)
    capturing = RawCapturingRoutedProvider(
        budgeted,
        capture_root=paths["active"] / "raw_provider_responses",
        forbidden_secrets=(settings.deepseek_api_key or "",),
    )
    executor = create_routed_executor(routed, provider=capturing)
    cast(Any, executor)._router = _FrozenRouter(executor.router)
    pool = TransportRetryPool(
        limit=3,
        used=int(checkpoint["transport_retry_pool"]["used"]),
    )

    def persist_attempt(pack_id: str, row: dict[str, Any]) -> None:
        if capturing.last_capture is not None:
            row = {**row, "raw_capture": capturing.last_capture}
        checkpoint["attempt_history"].setdefault(pack_id, []).append(row)
        checkpoint["transport_retry_pool"] = {
            "used": pool.used,
            "limit": 3,
            "remaining": pool.remaining,
        }
        checkpoint["cumulative_usage"] = _cumulative_usage(
            baseline=baseline,
            budgeted=budgeted,
        )
        _atomic_write(paths["ledger"], _canonical_bytes(checkpoint["cumulative_usage"]))
        _atomic_write(paths["checkpoint"], _canonical_bytes(checkpoint))

    with RunLock(paths["active"] / "run.lock", "patent-stage3b-execution"):
        for pack, contract in zip(packs, contracts, strict=True):
            pack_id = str(pack["pack_id"])
            if pack_id in checkpoint["terminal_results"]:
                continue
            context, messages, decision, request, cache_key = _runtime_request_components(
                settings=routed,
                executor=executor,
                payload=pack,
            )
            if (
                _payload_hash(request) != contract["canonical_request_sha256"]
                or cache_key != contract["cache_key"]
                or decision.model_tier.value != "pro"
                or decision.thinking_mode.value != "disabled"
            ):
                raise PatentStage3BExecutionError(
                    f"{pack_id}: request identity changed before call"
                )
            identity = _identity(pack, contract)
            attempt_base = len(checkpoint["attempt_history"].get(pack_id) or [])

            def current_identity(
                frozen_pack: dict[str, Any] = pack,
                frozen_contract: dict[str, Any] = contract,
            ) -> RequestIdentity:
                _, _, current_decision, current_request, current_key = _runtime_request_components(
                    settings=routed,
                    executor=executor,
                    payload=frozen_pack,
                )
                if (
                    _payload_hash(current_request) != frozen_contract["canonical_request_sha256"]
                    or current_key != frozen_contract["cache_key"]
                    or current_decision.model_tier.value != "pro"
                ):
                    raise PatentStage3BExecutionError("frozen request changed")
                return _identity(frozen_pack, frozen_contract)

            def call(
                frozen_pack_id: str = pack_id,
                frozen_contract: dict[str, Any] = contract,
                frozen_context: Any = context,
                frozen_messages: list[dict[str, str]] = messages,
            ) -> Any:
                attempt_number = len(checkpoint["attempt_history"].get(frozen_pack_id) or []) + 1
                capturing.bind(
                    RawCaptureContext(
                        document_id=DOCUMENT_ID,
                        execution_unit_id=frozen_pack_id,
                        attempt_id=f"{frozen_pack_id}-attempt-{attempt_number}",
                        canonical_request_sha256=str(frozen_contract["canonical_request_sha256"]),
                        cache_key=str(frozen_contract["cache_key"]),
                        provider="deepseek",
                        model=str(frozen_contract["model_name"]),
                        route={"model_tier": "pro", "thinking_mode": "disabled"},
                        thinking={
                            "mode": "disabled",
                            "reasoning_effort": None,
                            "max_tokens": 6000,
                        },
                    )
                )
                return executor.execute(
                    context=frozen_context,
                    messages=frozen_messages,
                    response_model=RelationPackResponse,
                    prompt_version=PROMPT_VERSION,
                    schema_version=SCHEMA_VERSION,
                    allow_model_fallback=False,
                    bypass_cache=True,
                    write_cache=False,
                )

            try:
                def record_attempt(
                    row: dict[str, Any],
                    current_pack_id: str = pack_id,
                ) -> None:
                    persist_attempt(current_pack_id, row)

                execution = execute_with_transport_retry(
                    call=call,
                    identity=identity,
                    current_identity=current_identity,
                    retry_pool=pool,
                    max_transport_retries=min(3, pool.remaining),
                    usage_snapshot=budgeted.snapshot,
                    on_attempt=record_attempt,
                    delays=(3.0, 10.0, 30.0),
                )
                result = execution.value
                raw_payload = (
                    result.parsed_result.model_dump(mode="json")
                    if result.parsed_result is not None
                    else None
                )
            except TransportRetryStopped as exc:
                if isinstance(exc.cause, ProviderBudgetExceeded):
                    raise PatentStage3BExecutionError("budget limit reached") from exc
                raw_payload = None
                if capturing.last_capture is not None:
                    capture_path = Path(str(capturing.last_capture["artifact_path"]))
                    captured = load_verified_raw_capture(capture_path)
                    try:
                        raw_payload = json.loads(captured["raw_final_content"])
                    except (TypeError, ValueError):
                        raw_payload = None
                if raw_payload is None:
                    terminal = _terminal_from_failure(pack, str(exc.cause))
                    envelope = {
                        "version": "patent-stage3b-relation-result-v1",
                        "pack_id": pack_id,
                        "pack_kind": pack["pack_kind"],
                        "target_candidate_ids": pack["target_candidate_ids"],
                        "terminal_status": terminal,
                        "canonical_suggestions": [],
                        "validation_error": str(exc.cause),
                        "request_sha256": contract["canonical_request_sha256"],
                        "cache_key": contract["cache_key"],
                        "raw_capture": capturing.last_capture,
                    }
                    _write_once(
                        paths["results"] / f"{pack_id}.json",
                        _canonical_bytes(envelope),
                    )
                    checkpoint["terminal_results"][pack_id] = envelope
                    _atomic_write(paths["checkpoint"], _canonical_bytes(checkpoint))
                    continue
            try:
                terminal, suggestions, coverage = _validate_response(
                    cast(dict[str, Any], raw_payload),
                    pack,
                )
                validation_error = None
            except Exception as exc:  # noqa: BLE001
                terminal = _terminal_from_failure(pack, str(exc))
                suggestions = []
                coverage = {"status": "invalid", "reason": str(exc)}
                validation_error = f"{type(exc).__name__}: {exc}"
            envelope = {
                "version": "patent-stage3b-relation-result-v1",
                "document_id": DOCUMENT_ID,
                "pack_id": pack_id,
                "pack_kind": pack["pack_kind"],
                "target_candidate_ids": pack["target_candidate_ids"],
                "terminal_status": terminal,
                "canonical_suggestions": suggestions,
                "coverage": coverage,
                "validation_error": validation_error,
                "request_sha256": contract["canonical_request_sha256"],
                "cache_key": contract["cache_key"],
                "route": "pro",
                "thinking": "disabled",
                "raw_capture": capturing.last_capture,
                "attempt_count": len(checkpoint["attempt_history"].get(pack_id) or [])
                - attempt_base,
            }
            _write_once(
                paths["results"] / f"{pack_id}.json",
                _canonical_bytes(envelope),
            )
            checkpoint["terminal_results"][pack_id] = envelope
            checkpoint["completed_pack_ids"].append(pack_id)
            _atomic_write(paths["checkpoint"], _canonical_bytes(checkpoint))
        if set(checkpoint["terminal_results"]) != {str(pack["pack_id"]) for pack in packs}:
            raise PatentStage3BExecutionError("not all packs reached a terminal state")
        if any(
            row["terminal_status"] not in TERMINAL_STATUSES
            for row in checkpoint["terminal_results"].values()
        ):
            raise PatentStage3BExecutionError("invalid terminal pack status")
        cumulative = _cumulative_usage(baseline=baseline, budgeted=budgeted)
        checkpoint["cumulative_usage"] = cumulative
        _atomic_write(paths["ledger"], _canonical_bytes(cumulative))
        terminal_results = [checkpoint["terminal_results"][str(pack["pack_id"])] for pack in packs]
        reconciliation = _reconcile(
            settings=settings,
            paths=paths,
            terminal_results=terminal_results,
            inheritance=inheritance,
            cumulative=cumulative,
            checkpoint=checkpoint,
        )
        checkpoint["completed"] = True
        checkpoint["completed_at"] = datetime.now(UTC).isoformat()
        checkpoint["active_artifact_hashes"] = reconciliation["active_artifact_hashes"]
        _atomic_write(paths["checkpoint"], _canonical_bytes(checkpoint))
        # Refresh reconciliation once so it binds the final checkpoint.
        reconciliation["checkpoint_sha256"] = sha256_file(paths["checkpoint"])
        _atomic_write(
            paths["active"] / "stage3b_reconciliation_report.json",
            _canonical_bytes(reconciliation),
        )
    global_validation = ArtifactManifestService(settings).validate()
    return {
        "status": "valid",
        "resumed": False,
        "new_billable_calls": cumulative["provider_calls"] - BASELINE_LEDGER["provider_calls"],
        "ledger": cumulative,
        "pack_results": terminal_results,
        "reconciliation": reconciliation,
        "global_artifacts_validation": global_validation,
        "active_revision": ACTIVE_REVISION,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.document_id != DOCUMENT_ID:
        raise SystemExit("approval is document-specific")
    settings = Settings(project_root=args.project_root.resolve())
    try:
        result = execute_patent_stage3b(
            settings=settings,
            resume=args.resume,
            preflight_only=args.preflight_only,
        )
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
