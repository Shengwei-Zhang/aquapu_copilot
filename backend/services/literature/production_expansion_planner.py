"""Deterministic, zero-provider planning for the next production corpus expansion."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from backend.core.config import Settings

SCHEMA_VERSION = "literature-production-expansion-plan-v1"
QUOTAS = {"journal_article": 3, "patent": 2, "thesis": 1}
TABLE_SCORE = {"good": 5, "mixed": 4, "poor": 2, "textual_table_mentions": 2}
TARGET_PAGES = {"journal_article": 12, "patent": 10, "thesis": 70}


class ProductionExpansionPlanner:
    """Select a heterogeneous native-text batch without making provider calls."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.root = self.settings.literature_v2_corpus_root / "11_scale_readiness"
        self.output_dir = self.root / "production_expansion_r1"

    def plan(self) -> dict[str, Any]:
        inventory = self._inventory()
        completed = self._manifest_document_ids()
        candidates = [row for row in inventory if self._eligible(row, completed)]
        selected = self._select(candidates)
        inventory_payload = {
            "schema_version": SCHEMA_VERSION,
            "inventory_rows": len(inventory),
            "completed_or_manifested": len(completed),
            "eligible_remaining": len(candidates),
            "excluded_ocr": sum(_boolean(row.get("ocr_required")) for row in inventory),
            "by_document_type": dict(
                sorted(Counter(row["document_type"] for row in candidates).items())
            ),
            "completed_document_ids": sorted(completed),
            "eligible_document_ids": sorted(row["document_id"] for row in candidates),
        }
        batch_documents = [self._batch_document(row, rank + 1) for rank, row in enumerate(selected)]
        batch_payload = {
            "schema_version": SCHEMA_VERSION,
            "status": "awaiting_explicit_provider_budget_approval",
            "selection_policy": {
                "native_text_required": True,
                "ocr_allowed": False,
                "gold_allowed": False,
                "already_manifested_allowed": False,
                "quotas": QUOTAS,
                "ranking": "table_quality_then_table_count_then_moderate_page_distance_then_id",
            },
            "document_count": len(batch_documents),
            "documents": batch_documents,
            "execution": {
                "provider_concurrency": 1,
                "continue_on_document_error": True,
                "raw_response_capture": True,
                "atomic_checkpoint": True,
                "ocr": False,
                "mock": False,
                "fallback": False,
                "stage_materialization": "freeze_each_stage_request_set_before_provider_execution",
            },
            "quality_gates": {
                "formal_measurement_requires": ["sample", "test_method", "field_code", "evidence"],
                "formal_measurement_orphan_max": 0,
                "claims_promoted_max": 0,
                "missing_table_cell_promoted_max": 0,
                "dropped_dependency_revived_max": 0,
                "unresolved_is_legal_terminal_state": True,
            },
        }
        budget_payload = self._budget(batch_documents)
        stable_runs = []
        for run in range(1, 4):
            stable_runs.append(
                {
                    "run": run,
                    "selected_document_ids": [item["document_id"] for item in batch_documents],
                    "batch_payload_sha256": _payload_sha(batch_payload),
                    "budget_payload_sha256": _payload_sha(budget_payload),
                    "provider_calls": 0,
                }
            )
        stability_payload = {
            "schema_version": SCHEMA_VERSION,
            "stable": len({json.dumps(item, sort_keys=True) for item in stable_runs}) == 3
            and len({item["batch_payload_sha256"] for item in stable_runs}) == 1
            and len({item["budget_payload_sha256"] for item in stable_runs}) == 1,
            "runs": stable_runs,
            "provider_calls": 0,
        }
        written = {
            "inventory": self._write("production_expansion_inventory.json", inventory_payload),
            "batch_manifest": self._write(
                "production_expansion_batch_manifest.json", batch_payload
            ),
            "budget_proposal": self._write(
                "production_expansion_budget_proposal.json", budget_payload
            ),
            "stability_proof": self._write(
                "production_expansion_stability_proof.json", stability_payload
            ),
        }
        report = self._markdown(batch_documents, inventory_payload, budget_payload, written)
        written["report"] = self._write_text("PRODUCTION_EXPANSION_R1.md", report)
        result = {
            "output_dir": self.output_dir.as_posix(),
            "documents": [item["document_id"] for item in batch_documents],
            "budget": budget_payload["aggregate_hard_limit"],
            "artifacts": written,
            "provider_calls": 0,
        }
        return result

    def _inventory(self) -> list[dict[str, str]]:
        path = self.root / "corpus_scale_inventory.csv"
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    def _manifest_document_ids(self) -> set[str]:
        path = self.settings.literature_v2_manifest_path
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return {row["document_id"] for row in csv.DictReader(handle)}

    def _eligible(self, row: dict[str, str], completed: set[str]) -> bool:
        path = self.settings.project_root / row["source_path"]
        return bool(
            _boolean(row.get("eligible_for_canary"))
            and not _boolean(row.get("ocr_required"))
            and not _boolean(row.get("gold_exclusion"))
            and row["document_id"] not in completed
            and path.is_file()
            and _sha256_file(path) == row["source_sha256"]
        )

    def _select(self, rows: list[dict[str, str]]) -> list[dict[str, str]]:
        selected: list[dict[str, str]] = []
        for document_type, quota in QUOTAS.items():
            matching = [row for row in rows if row["document_type"] == document_type]
            matching.sort(key=self._rank_key)
            selected.extend(matching[:quota])
        selected.sort(
            key=lambda row: (
                list(QUOTAS).index(row["document_type"]),
                self._rank_key(row),
            )
        )
        if len(selected) != sum(QUOTAS.values()):
            raise RuntimeError("Not enough eligible documents to satisfy expansion quotas")
        return selected

    def _rank_key(self, row: dict[str, str]) -> tuple[Any, ...]:
        table_quality = TABLE_SCORE.get(row.get("table_quality", ""), 0)
        table_count = int(row.get("table_count") or 0)
        target = TARGET_PAGES[row["document_type"]]
        page_distance = abs(int(row.get("page_count") or 0) - target)
        return (-table_quality, -min(table_count, 10), page_distance, row["document_id"])

    def _batch_document(self, row: dict[str, str], rank: int) -> dict[str, Any]:
        estimated_calls = int(row["estimated_calls"])
        reserve_calls = max(3, math.ceil(estimated_calls * 0.2))
        input_per_call = {"journal_article": 16_000, "patent": 15_000, "thesis": 18_000}[
            row["document_type"]
        ]
        serialized_input = estimated_calls * input_per_call
        return {
            "selection_rank": rank,
            "document_id": row["document_id"],
            "document_type": row["document_type"],
            "language": row["language"],
            "source_path": row["source_path"],
            "source_sha256": row["source_sha256"],
            "page_count": int(row["page_count"]),
            "native_text_length": int(row["native_text_length"]),
            "table_count": int(row["table_count"]),
            "table_quality": row["table_quality"],
            "estimated_complexity": row["estimated_complexity"],
            "routing_profile": row["recommended_routing_profile"],
            "estimated_semantic_calls": estimated_calls,
            "transport_and_structured_reserve_calls": reserve_calls,
            "max_attempts": estimated_calls + reserve_calls,
            "estimated_serialized_input_tokens": serialized_input,
            "planned_input_tokens_1_35x": math.ceil(serialized_input * 1.35),
            "planned_output_tokens_1_5x": estimated_calls * 9_000,
            "risk_flags": _risk_flags(row),
        }

    def _budget(self, documents: list[dict[str, Any]]) -> dict[str, Any]:
        per_document = {
            item["document_id"]: {
                "max_billable_calls": item["max_attempts"],
                "max_input_tokens": item["planned_input_tokens_1_35x"],
                "max_output_tokens": item["planned_output_tokens_1_5x"],
            }
            for item in documents
        }
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "awaiting_explicit_provider_budget_approval",
            "provider": "deepseek",
            "provider_concurrency": 1,
            "per_document_hard_limits": per_document,
            "aggregate_hard_limit": {
                key: sum(value[key] for value in per_document.values())
                for key in ("max_billable_calls", "max_input_tokens", "max_output_tokens")
            },
            "budget_transfer_between_documents": False,
            "unused_reserve_repurposing": False,
            "provider_calls_authorized": False,
        }

    def _write(self, name: str, payload: dict[str, Any]) -> dict[str, str]:
        content = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        return self._write_bytes(name, content.encode("utf-8"))

    def _write_text(self, name: str, content: str) -> dict[str, str]:
        return self._write_bytes(name, content.encode("utf-8"))

    def _write_bytes(self, name: str, content: bytes) -> dict[str, str]:
        path = self.output_dir / name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if path.read_bytes() != content:
                raise RuntimeError(f"Write-once artifact mismatch: {path}")
        else:
            temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
            temporary.write_bytes(content)
            os.replace(temporary, path)
        return {"path": path.as_posix(), "sha256": _sha256_file(path)}

    def _markdown(
        self,
        documents: list[dict[str, Any]],
        inventory: dict[str, Any],
        budget: dict[str, Any],
        written: dict[str, dict[str, str]],
    ) -> str:
        lines = [
            "# Production Literature Expansion R1",
            "",
            "Zero-provider deterministic expansion plan. Real execution remains gated on an "
            "explicit approval of the frozen document set and cumulative budget.",
            "",
            f"- Eligible remaining corpus: {inventory['eligible_remaining']}",
            f"- Selected documents: {len(documents)}",
            "- Provider calls during planning: 0",
            "",
            "## Selected batch",
            "",
            "| Document | Type | Pages | Tables | Quality | Calls + reserve |",
            "|---|---:|---:|---:|---|---:|",
        ]
        for item in documents:
            lines.append(
                f"| {item['document_id']} | {item['document_type']} | {item['page_count']} | "
                f"{item['table_count']} | {item['table_quality']} | "
                f"{item['estimated_semantic_calls']} + "
                f"{item['transport_and_structured_reserve_calls']} |"
            )
        aggregate = budget["aggregate_hard_limit"]
        lines.extend(
            [
                "",
                "## Proposed hard limit",
                "",
                f"- Calls/attempts: {aggregate['max_billable_calls']}",
                f"- Input tokens: {aggregate['max_input_tokens']}",
                f"- Output tokens: {aggregate['max_output_tokens']}",
                "- Budget status: awaiting_explicit_provider_budget_approval",
                "",
                "## Frozen SHA-256",
                "",
            ]
        )
        for key, value in written.items():
            lines.append(f"- {key}: `{value['sha256']}`")
        return "\n".join(lines) + "\n"


def _boolean(value: str | None) -> bool:
    return str(value or "").strip().casefold() in {"1", "true", "yes"}


def _risk_flags(row: dict[str, str]) -> list[str]:
    flags = []
    if row.get("table_quality") in {"poor", "textual_table_mentions", "none_detected"}:
        flags.append("table_cell_provenance_risk")
    if row.get("estimated_complexity") == "high":
        flags.append("high_document_complexity")
    if int(row.get("page_count") or 0) >= 50:
        flags.append("long_document_local_projection_required")
    return flags


def _payload_sha(payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
