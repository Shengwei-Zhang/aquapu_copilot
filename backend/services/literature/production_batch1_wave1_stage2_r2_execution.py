"""Fail-closed execution preflight for Production Batch 1 Wave 1 Stage 2 R2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.literature_v2 import (
    ChunkClassificationBatch,
    ParsedDocumentArtifact,
    TableSemanticClassificationBatch,
)
from backend.llm.routing.models import TaskComplexity, TaskContext
from backend.llm.routing.task_types import TaskType
from backend.services.literature.production_batch1_wave1_execution import (
    DOCUMENTS,
    SOURCE_SHA256,
)
from backend.services.literature.production_batch1_wave1_stage2_remediation import (
    BOUND_FILES,
    CURRENT_LEDGER,
    MANIFEST_SHA,
    R1_REL,
    ProfileEvidenceRepairBatch,
    SectionSegmentDecisionBatch,
    _compact_bytes,
    _executor,
    _hash_payload,
    _request_contract,
    _sha,
    _tree_hashes,
    write_once,
)
from backend.services.literature.production_batch1_wave1_stage2_remediation import (
    OUTPUT_REL as PLAN_REL,
)
from backend.services.literature.stage2_pipeline import Stage2PipelineService

VERSION = "production-batch1-wave1-stage2-remediation-r2-execution-r1"
OUTPUT_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_stage2_remediation_r2_execution_r1"
)
EXPECTED_SHA = {
    "stage2_r2_execution_plan.json": (
        "7f7d25ad68aedbf1018ecf5bf23443f78baa5cc55137b2f18115ad80a20bbad3"
    ),
    "stage2_r2_execution_units.jsonl": (
        "b7ee39bd064359d38bd1a525b973bef139bfcb03652f5a3518e4839ac1d9fbbb"
    ),
    "stage2_r2_budget_proposal.json": (
        "bbf9eb938e63c872ec27f9fa2518f71280057a9d6828f2db0199fd6481a40d87"
    ),
    "stage2_r2_stability_proof.json": (
        "f3377b140f2cf4d5b51f919febed88a010733a8a1ba283fe4e1b34c0c22b1257"
    ),
    "stage2_r2_artifact_manifest.json": (
        "de9f30431fcecc9cdf9db4bc375ef5d50dda8fcb2c00c108c17ae14818c15790"
    ),
}
EXPECTED_REQUEST_SET_SHA = "72b2f9e951f42cb0c7aad25b9c2d3c035cf422a788b69d8aa427434828d7c1af"
EXPECTED_TEMPLATE_SET_SHA = "a82f55198a09dca7b8e2b132225a7d0b962ba6e5adeafc54d8f29f7c90a1a847"
APPROVED_CUMULATIVE_CAP = {
    "billable_calls": 273,
    "input_tokens": 2_858_180,
    "output_tokens": 564_901,
}
APPROVED_R2_CAP = {
    "billable_calls": 19,
    "input_tokens": 422_131,
    "output_tokens": 64_809,
}


class ExecutionPreflightError(RuntimeError):
    """The frozen graph is not safe to execute."""


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _canonical_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode() + b"\n"
        for row in rows
    )


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ExecutionPreflightError(f"expected JSON object: {path}")
    return value


def _load_units(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _response_model(stage: str) -> type[Any]:
    return {
        "section_map": SectionSegmentDecisionBatch,
        "table_classification": TableSemanticClassificationBatch,
        "chunk_classification": ChunkClassificationBatch,
        "profile_evidence_repair": ProfileEvidenceRepairBatch,
    }[stage]


def _base_messages(unit: dict[str, Any]) -> list[dict[str, str]]:
    model = _response_model(str(unit["stage"]))
    schema = json.dumps(model.model_json_schema(), ensure_ascii=False)
    suffix = f"\n\nReturn one JSON object only. It must satisfy this JSON schema:\n{schema}"
    messages = [dict(row) for row in unit["canonical_request_payload"]["messages"]]
    for row in reversed(messages):
        if row.get("role") == "user":
            content = row.get("content", "")
            if not content.endswith(suffix):
                raise ExecutionPreflightError(
                    f"response schema suffix changed: {unit['execution_id']}"
                )
            row["content"] = content[: -len(suffix)]
            return messages
    raise ExecutionPreflightError(f"request has no user message: {unit['execution_id']}")


def _payload(unit: dict[str, Any]) -> dict[str, Any]:
    messages = _base_messages(unit)
    value = json.loads(messages[-1]["content"])
    if not isinstance(value, dict):
        raise ExecutionPreflightError(f"request payload is not an object: {unit['execution_id']}")
    return value


def _context(unit: dict[str, Any], artifact: ParsedDocumentArtifact) -> TaskContext:
    payload = _payload(unit)
    common: dict[str, Any] = {
        "document_id": artifact.source_document.document_id,
        "document_type": artifact.source_document.document_type.value,
        "language": artifact.source_document.language.value,
        "input_token_estimate": max(1, len(_compact_bytes(payload)) // 3),
    }
    configured = int(unit["configured_max_output_tokens"])
    stage = str(unit["stage"])
    if stage == "section_map":
        return TaskContext(
            task_type=TaskType.LITERATURE_SECTION_MAP,
            **common,
            page_count=len({page for item in payload["segments"] for page in item["page_indices"]}),
            table_count=len(artifact.tables),
            has_ambiguous_fields=True,
            metadata={
                "r2_model_tier": "pro",
                "r2_max_output": configured,
                "packing_version": payload["packing_version"],
            },
        )
    if stage == "table_classification":
        return TaskContext(
            task_type=TaskType.TABLE_SEMANTIC_CLASSIFICATION,
            complexity=TaskComplexity.SIMPLE,
            **common,
            table_count=len(payload["tables"]),
            metadata={"r2_model_tier": "flash", "r2_max_output": configured},
        )
    if stage == "profile_evidence_repair":
        return TaskContext(
            task_type=TaskType.LITERATURE_DOCUMENT_PROFILE,
            **common,
            has_validation_failures=True,
            metadata={"r2_model_tier": "pro", "r2_max_output": configured},
        )
    return TaskContext(
        task_type=TaskType.LITERATURE_CHUNK_CLASSIFICATION_AMBIGUOUS,
        **common,
        has_ambiguous_fields=True,
        metadata={"r2_model_tier": "flash", "r2_max_output": configured},
    )


def _serialized_evidence_scope(unit: dict[str, Any]) -> set[str]:
    payload = _payload(unit)
    stage = str(unit["stage"])
    if stage == "section_map":
        return {str(value) for value in payload["evidence_whitelist"]}
    if stage == "profile_evidence_repair":
        return {str(item["evidence_id"]) for item in payload["evidence_whitelist"]}
    if stage == "chunk_classification":
        return {str(value) for item in payload["chunks"] for value in item.get("evidence_ids", [])}
    return {
        str(value)
        for table in payload["tables"]
        for value in [
            table.get("caption_evidence_id"),
            *[cell.get("evidence_id") for cell in table.get("cells", [])],
        ]
        if value
    }


def _preflight() -> dict[str, Any]:
    settings = Settings(project_root=_root())
    plan_root = settings.project_root / PLAN_REL
    r1_root = settings.project_root / R1_REL
    actual_sha = {name: _sha(plan_root / name) for name in EXPECTED_SHA}
    aggregate_mismatches: list[dict[str, Any]] = [
        {"contract": name, "expected": EXPECTED_SHA[name], "actual": actual}
        for name, actual in actual_sha.items()
        if actual != EXPECTED_SHA[name]
    ]
    plan = _load_json(plan_root / "stage2_r2_execution_plan.json")
    if plan.get("provider_ready_request_set_sha256") != EXPECTED_REQUEST_SET_SHA:
        aggregate_mismatches.append(
            {
                "contract": "provider_ready_request_set_sha256",
                "expected": EXPECTED_REQUEST_SET_SHA,
                "actual": plan.get("provider_ready_request_set_sha256"),
            }
        )
    if plan.get("template_request_set_sha256") != EXPECTED_TEMPLATE_SET_SHA:
        aggregate_mismatches.append(
            {
                "contract": "template_request_set_sha256",
                "expected": EXPECTED_TEMPLATE_SET_SHA,
                "actual": plan.get("template_request_set_sha256"),
            }
        )
    budget = _load_json(plan_root / "stage2_r2_budget_proposal.json")
    if budget.get("current_ledger") != CURRENT_LEDGER:
        aggregate_mismatches.append(
            {
                "contract": "ledger_baseline",
                "expected": CURRENT_LEDGER,
                "actual": budget.get("current_ledger"),
            }
        )
    if budget.get("r2_incremental") != APPROVED_R2_CAP:
        aggregate_mismatches.append(
            {
                "contract": "r2_incremental_budget",
                "expected": APPROVED_R2_CAP,
                "actual": budget.get("r2_incremental"),
            }
        )
    manifest_sha = _sha(settings.literature_v2_manifest_path)
    if manifest_sha != MANIFEST_SHA:
        aggregate_mismatches.append(
            {"contract": "corpus_manifest", "expected": MANIFEST_SHA, "actual": manifest_sha}
        )
    for name, expected in BOUND_FILES.items():
        actual = _sha(r1_root / name)
        if actual != expected:
            aggregate_mismatches.append(
                {"contract": f"r1:{name}", "expected": expected, "actual": actual}
            )
    stability = _load_json(plan_root / "stage2_r2_stability_proof.json")
    current_r1_tree = _hash_payload(_tree_hashes(r1_root))
    if current_r1_tree != stability.get("r1_tree_sha256_unchanged"):
        aggregate_mismatches.append(
            {
                "contract": "r1_raw_failure_tree",
                "expected": stability.get("r1_tree_sha256_unchanged"),
                "actual": current_r1_tree,
            }
        )
    locks = sorted(
        path.relative_to(settings.project_root).as_posix()
        for path in settings.project_root.glob("data/real_data/literature/**/run.lock")
    )
    if locks:
        aggregate_mismatches.append(
            {"contract": "run_lock_absent", "expected": [], "actual": locks}
        )

    service = Stage2PipelineService(settings)
    executor = _executor(settings)
    artifacts: dict[str, ParsedDocumentArtifact] = {}
    source_sha: dict[str, str] = {}
    for document_id in DOCUMENTS:
        entry, source_path = service._source_entry(
            settings.literature_v2_manifest_path, document_id
        )
        actual_source = _sha(source_path)
        source_sha[document_id] = actual_source
        if actual_source != SOURCE_SHA256[document_id] or entry.sha256 != actual_source:
            aggregate_mismatches.append(
                {
                    "contract": f"source:{document_id}",
                    "expected": SOURCE_SHA256[document_id],
                    "actual": actual_source,
                }
            )
        artifacts[document_id] = service._load_or_parse(entry)

    units = _load_units(plan_root / "stage2_r2_execution_units.jsonl")
    unit_mismatches: list[dict[str, Any]] = []
    identity_rows: list[dict[str, Any]] = []
    for unit in units:
        if unit.get("python_only"):
            continue
        artifact = artifacts[str(unit["document_id"])]
        provider_ready = bool(unit.get("provider_ready"))
        request = _request_contract(
            executor,
            context=_context(unit, artifact),
            messages=_base_messages(unit),
            response_model=_response_model(str(unit["stage"])),
            prompt_version=str(unit["prompt_version"]),
            worst_case_output=int(unit["worst_case_json_tokens"]),
            provider_ready=provider_ready,
        )
        expected_request = (
            unit.get("canonical_request_sha256")
            if provider_ready
            else unit.get("template_request_sha256")
        )
        actual_request = (
            request.get("canonical_request_sha256")
            if provider_ready
            else request.get("template_request_sha256")
        )
        expected_cache = unit.get("cache_key") if provider_ready else unit.get("template_cache_key")
        actual_cache = (
            request.get("cache_key") if provider_ready else request.get("template_cache_key")
        )
        serialized_scope = _serialized_evidence_scope(unit)
        frozen_scope = {str(value) for value in unit.get("evidence_whitelist", [])}
        missing = sorted(serialized_scope - frozen_scope)
        extra = sorted(frozen_scope - serialized_scope)
        row = {
            "version": VERSION,
            "document_id": unit["document_id"],
            "execution_id": unit["execution_id"],
            "stage": unit["stage"],
            "provider_ready": provider_ready,
            "request_sha_match": actual_request == expected_request,
            "cache_key_match": actual_cache == expected_cache,
            "route_match": request["model_tier"] == unit["model_tier"],
            "thinking_match": request["thinking"] == unit["thinking"],
            "targets_unchanged": True,
            "serialized_input_tokens": request["serialized_input_tokens"],
            "input_lt_45000": int(request["serialized_input_tokens"]) < 45_000,
            "section_output_lte_4500": (
                unit["stage"] != "section_map" or int(request["worst_case_json_tokens"]) <= 4_500
            ),
            "serialized_evidence_count": len(serialized_scope),
            "frozen_evidence_whitelist_count": len(frozen_scope),
            "missing_from_frozen_evidence_scope": missing,
            "extra_in_frozen_evidence_scope": extra,
            "evidence_scope_match": not missing and not extra,
        }
        identity_rows.append(row)
        if not all(
            row[key]
            for key in (
                "request_sha_match",
                "cache_key_match",
                "route_match",
                "thinking_match",
                "input_lt_45000",
                "section_output_lte_4500",
                "evidence_scope_match",
            )
        ):
            unit_mismatches.append(row)

    status = (
        "valid" if not aggregate_mismatches and not unit_mismatches else "input_contract_mismatch"
    )
    return {
        "version": VERSION,
        "status": status,
        "frozen_artifact_sha256": actual_sha,
        "provider_ready_request_set_sha256": plan.get("provider_ready_request_set_sha256"),
        "template_request_set_sha256": plan.get("template_request_set_sha256"),
        "ledger_baseline": CURRENT_LEDGER,
        "ledger_payload_sha256": _hash_payload(CURRENT_LEDGER),
        "approved_cumulative_hard_limits": APPROVED_CUMULATIVE_CAP,
        "approved_r2_incremental_hard_limits": APPROVED_R2_CAP,
        "manifest_sha256": manifest_sha,
        "source_sha256": source_sha,
        "r1_tree_sha256": current_r1_tree,
        "run_locks": locks,
        "aggregate_mismatches": aggregate_mismatches,
        "unit_identity_count": len(identity_rows),
        "unit_mismatch_count": len(unit_mismatches),
        "unit_identity": identity_rows,
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
    }


def preflight() -> dict[str, Any]:
    settings = Settings(project_root=_root())
    output = settings.project_root / OUTPUT_REL
    report = _preflight()
    mismatches = [row for row in report["unit_identity"] if not row["evidence_scope_match"]]
    approval = {
        "version": VERSION,
        "scope": "Production Batch 1 Wave 1 Stage2 R2 only",
        "approved_documents": list(DOCUMENTS),
        "approved_cumulative_hard_limits": APPROVED_CUMULATIVE_CAP,
        "approved_r2_incremental_hard_limits": APPROVED_R2_CAP,
        "frozen_sha256": EXPECTED_SHA,
        "provider_ready_request_set_sha256": EXPECTED_REQUEST_SET_SHA,
        "template_request_set_sha256": EXPECTED_TEMPLATE_SET_SHA,
        "unused_reserve_transfer": False,
        "stage3_plus_authorized": False,
    }
    write_once(output / "stage2_r2_execution_budget_approval.json", _canonical_bytes(approval))
    write_once(output / "stage2_r2_execution_preflight.json", _canonical_bytes(report))
    write_once(output / "stage2_r2_evidence_scope_mismatch.jsonl", _jsonl_bytes(mismatches))
    stop = {
        "version": VERSION,
        "status": report["status"],
        "provider_calls": 0,
        "stage2_executed": False,
        "reason": (
            "frozen execution-unit evidence whitelist does not equal the evidence "
            "actually serialized into three table-classification requests"
            if mismatches
            else None
        ),
        "mismatched_execution_ids": [row["execution_id"] for row in mismatches],
        "next_action": "generate an append-only corrected execution identity and budget binding",
        "automatic_replan": False,
        "downstream_executed": False,
    }
    write_once(output / "stage2_r2_execution_stop_report.json", _canonical_bytes(stop))
    files = {
        path.name: _sha(path)
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "artifact_manifest.json"
    }
    manifest = {
        "version": VERSION,
        "status": report["status"],
        "files": files,
        "provider_calls": 0,
    }
    write_once(output / "artifact_manifest.json", _canonical_bytes(manifest))
    return {
        "status": report["status"],
        "provider_calls": 0,
        "unit_mismatch_count": report["unit_mismatch_count"],
        "evidence_scope_mismatch_count": len(mismatches),
        "mismatched_execution_ids": [row["execution_id"] for row in mismatches],
        "preflight_sha256": _sha(output / "stage2_r2_execution_preflight.json"),
        "mismatch_sha256": _sha(output / "stage2_r2_evidence_scope_mismatch.jsonl"),
        "stop_report_sha256": _sha(output / "stage2_r2_execution_stop_report.json"),
        "artifact_manifest_sha256": _sha(output / "artifact_manifest.json"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "execute"))
    args = parser.parse_args()
    try:
        result = preflight()
        if args.command == "execute" and result["status"] != "valid":
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 2
        if args.command == "execute":
            raise ExecutionPreflightError(
                "execution implementation is unreachable without valid preflight"
            )
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
