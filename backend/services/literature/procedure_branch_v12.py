"""Compact formal response contract for procedure-branch reconstruction."""

import json
from pathlib import Path
from typing import Any

from backend.domain.audit_schemas import (
    CompactProcedureBranchResult,
    RawLLMResponse,
)

COMPACT_PROCEDURE_FIELDS = set(CompactProcedureBranchResult.model_fields)
PROCEDURE_OUTPUT_TOKEN_TARGET = 8192


def normalize_compact_procedure_branches(
    raw: RawLLMResponse,
) -> tuple[list[CompactProcedureBranchResult], list[str]]:
    payload = raw.task_result
    if isinstance(payload, dict):
        candidates = payload.get("branches", [payload])
    elif isinstance(payload, list):
        candidates = payload
    else:
        return [], ["task_result_not_object_or_array"]
    results: list[CompactProcedureBranchResult] = []
    unsupported: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            unsupported.add("non_object_branch")
            continue
        unsupported.update(set(candidate) - COMPACT_PROCEDURE_FIELDS)
        compact = {
            key: value
            for key, value in candidate.items()
            if key in COMPACT_PROCEDURE_FIELDS
        }
        results.append(CompactProcedureBranchResult.model_validate(compact))
    return results, sorted(unsupported)


def persist_procedure_debug_and_formal(
    *,
    raw: RawLLMResponse,
    normalized: list[CompactProcedureBranchResult],
    request_id: str,
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / f"{request_id}.raw.json"
    formal_path = output_dir / f"{request_id}.formal.json"
    raw_path.write_text(raw.model_dump_json(indent=2), encoding="utf-8")
    formal_path.write_text(
        json.dumps(
            [item.model_dump(mode="json") for item in normalized],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return raw_path, formal_path


def compact_output_reduction_ratio(previous_limit: int = 24576) -> float:
    return 1 - (PROCEDURE_OUTPUT_TOKEN_TARGET / previous_limit)


def compact_prompt_schema() -> dict[str, Any]:
    return CompactProcedureBranchResult.model_json_schema()
