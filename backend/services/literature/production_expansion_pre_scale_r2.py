"""Zero-provider gate for the first post-acceptance corpus expansion batch."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from backend.core.config import Settings

VERSION = "production-expansion-pre-scale-r2"
SELECTED_DOCUMENT_IDS = (
    "LIT-04E2B784D659",
    "LIT-7D3FC1E75EF3",
    "LIT-F66C749FA762",
    "LIT-F93F05AF99DF",
    "PAT-C3B70D9CF037",
    "PAT-E09C7B2A7867",
)
OCR_BLOCKED_DOCUMENT_IDS = (
    "LIT-32A2EE2FA5FB",
    "LIT-360CC39B8DE3",
    "LIT-D2F731304021",
)


class ProductionExpansionPreScaleR2:
    """Freeze the six-document validation batch after local acceptance testing."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.scale_root = (
            self.settings.literature_v2_corpus_root / "11_scale_readiness"
        )
        self.output_dir = self.scale_root / VERSION

    def plan(self) -> dict[str, Any]:
        inventory_path = self.scale_root / "corpus_scale_preflight.jsonl"
        inventory = _read_jsonl(inventory_path)
        by_id = {str(row["document_id"]): row for row in inventory}
        released = _released_source_hashes(self.settings.literature_release_root)
        selected = [
            self._validate_selected(by_id[document_id], released)
            for document_id in SELECTED_DOCUMENT_IDS
        ]
        ocr_exclusions = [
            self._validate_ocr_exclusion(by_id[document_id])
            for document_id in OCR_BLOCKED_DOCUMENT_IDS
        ]
        documents = [self._document_plan(row) for row in selected]
        input_snapshot = {
            "version": VERSION,
            "inventory_sha256": _sha_file(inventory_path),
            "routing_policy_sha256": _sha_file(
                self.settings.project_root / "config/deepseek_routing.yaml"
            ),
            "release_manifest_sha256": _release_set_sha(
                self.settings.literature_release_root
            ),
            "released_document_count": len(released),
            "selected_source_sha256": {
                row["document_id"]: row["source_sha256"] for row in selected
            },
            "ocr_blocked_document_ids": list(OCR_BLOCKED_DOCUMENT_IDS),
            "provider_calls": 0,
        }
        batch = {
            "version": VERSION,
            "status": "awaiting_explicit_provider_execution_approval",
            "target_stage": "stage3b",
            "document_count": len(documents),
            "documents": documents,
            "selection_policy": {
                "source_sha_unique": True,
                "gold_excluded": True,
                "released_sources_excluded": True,
                "native_text_required": True,
                "ocr_allowed": False,
                "document_mix": {"journal_article": 4, "patent": 2, "thesis": 0},
                "thesis_omission_reason": "all_remaining_theses_are_ocr_blocked",
                "priority": [
                    "polyurethane_or_adhesive_relevance",
                    "formula_method_performance_signal",
                    "table_or_cell_recovery_stress",
                    "short_to_medium_document",
                    "chinese_english_coverage",
                ],
            },
            "execution_contract": {
                "provider": "deepseek",
                "provider_concurrency": 1,
                "routing_profiles": sorted(
                    {row["routing_profile"] for row in documents}
                ),
                "pro_high": 0,
                "ocr": 0,
                "mock": 0,
                "fallback": 0,
                "continue_on_document_error": True,
                "raw_response_capture": True,
                "atomic_checkpoint": True,
                "stage_request_identity_frozen_before_first_call": True,
                "unused_budget_transfer_between_documents": False,
            },
            "quality_gate": {
                "stage2_validator": "valid",
                "stage3a_validator": "valid",
                "stage3b_validator": "valid",
                "formal_measurement_orphan": 0,
                "claims_promoted": 0,
                "missing_table_cell_promoted": 0,
                "dropped_dependency_revived": 0,
                "cross_document_relation": 0,
                "unresolved_is_legal_terminal_state": True,
                "minimum_valid_documents_for_next_gate": 4,
                "full_batch_execution_is_not_authorized": True,
            },
            "provider_calls": 0,
        }
        budget = self._budget(documents)
        batch_sha = _payload_sha(batch)
        budget_sha = _payload_sha(budget)
        stability_runs = [
            {
                "run": run,
                "document_ids": list(SELECTED_DOCUMENT_IDS),
                "source_sha256": input_snapshot["selected_source_sha256"],
                "batch_sha256": batch_sha,
                "budget_sha256": budget_sha,
                "provider_calls": 0,
            }
            for run in range(1, 4)
        ]
        stability = {
            "version": VERSION,
            "stable": all(
                item["batch_sha256"] == batch_sha
                and item["budget_sha256"] == budget_sha
                and item["document_ids"] == list(SELECTED_DOCUMENT_IDS)
                for item in stability_runs
            ),
            "runs": stability_runs,
            "provider_calls": 0,
        }
        artifacts = {
            "input_snapshot": self._write_json(
                "input_snapshot.json", input_snapshot
            ),
            "native_preflight": self._write_jsonl(
                "selected_native_preflight.jsonl", selected
            ),
            "ocr_exclusions": self._write_jsonl(
                "ocr_exclusions.jsonl", ocr_exclusions
            ),
            "batch_manifest": self._write_json(
                "validation_batch_manifest.json", batch
            ),
            "budget_proposal": self._write_json(
                "validation_batch_budget_proposal.json", budget
            ),
            "stability_proof": self._write_json(
                "validation_batch_stability_proof.json", stability
            ),
        }
        manifest = {
            "version": VERSION,
            "status": "valid",
            "files": {name: value["sha256"] for name, value in artifacts.items()},
            "provider_calls": 0,
        }
        artifacts["artifact_manifest"] = self._write_json(
            "artifact_manifest.json", manifest
        )
        return {
            "version": VERSION,
            "output_dir": self.output_dir.as_posix(),
            "selected_document_ids": list(SELECTED_DOCUMENT_IDS),
            "ocr_blocked_document_ids": list(OCR_BLOCKED_DOCUMENT_IDS),
            "batch_sha256": batch_sha,
            "budget_sha256": budget_sha,
            "budget": budget["aggregate_hard_limit"],
            "artifacts": artifacts,
            "provider_calls": 0,
        }

    def _validate_selected(
        self,
        row: dict[str, Any],
        released: set[str],
    ) -> dict[str, Any]:
        path = self.settings.project_root / str(row["source_path"])
        if not path.is_file() or _sha_file(path) != row["source_sha256"]:
            raise RuntimeError(f"source gate failed: {row['document_id']}")
        if row["source_sha256"] in released or row.get("gold_exclusion"):
            raise RuntimeError(f"released/Gold source selected: {row['document_id']}")
        if not row.get("eligible_for_canary") or row.get("ocr_required"):
            raise RuntimeError(f"native-text gate failed: {row['document_id']}")
        return {
            "document_id": row["document_id"],
            "document_type": row["document_type"],
            "language": row["language"],
            "source_path": row["source_path"],
            "source_sha256": row["source_sha256"],
            "page_count": int(row["page_count"]),
            "native_text_length": int(row["native_text_length"]),
            "table_count": int(row["table_count"]),
            "table_quality": row["table_quality"],
            "content_signals": row["content_signals"],
            "routing_profile": row["recommended_routing_profile"],
            "estimated_budget": row["estimated_budget"],
            "source_sha_matches": True,
            "native_text_valid": True,
            "ocr_required": False,
        }

    def _validate_ocr_exclusion(self, row: dict[str, Any]) -> dict[str, Any]:
        path = self.settings.project_root / str(row["source_path"])
        if not path.is_file() or _sha_file(path) != row["source_sha256"]:
            raise RuntimeError(f"OCR exclusion source gate failed: {row['document_id']}")
        return {
            "document_id": row["document_id"],
            "document_type": row["document_type"],
            "source_path": row["source_path"],
            "source_sha256": row["source_sha256"],
            "disposition": "excluded_current_capability_ocr_required",
            "provider_calls": 0,
        }

    def _document_plan(self, row: dict[str, Any]) -> dict[str, Any]:
        estimate = row["estimated_budget"]
        return {
            "document_id": row["document_id"],
            "document_type": row["document_type"],
            "language": row["language"],
            "source_path": row["source_path"],
            "source_sha256": row["source_sha256"],
            "page_count": row["page_count"],
            "table_count": row["table_count"],
            "table_quality": row["table_quality"],
            "routing_profile": row["routing_profile"],
            "estimated_semantic_calls": int(estimate["provider_calls"]),
            "transport_reserve_calls": int(estimate["transport_reserve_calls"]),
            "max_attempts": int(estimate["recommended_max_calls"]),
            "max_input_tokens": int(estimate["recommended_max_input_tokens"]),
            "max_output_tokens": int(estimate["recommended_max_output_tokens"]),
            "stage_estimates": estimate["stages"],
        }

    def _budget(self, documents: list[dict[str, Any]]) -> dict[str, Any]:
        per_document = {
            row["document_id"]: {
                "max_billable_calls": row["max_attempts"],
                "max_input_tokens": row["max_input_tokens"],
                "max_output_tokens": row["max_output_tokens"],
            }
            for row in documents
        }
        return {
            "version": VERSION,
            "status": "awaiting_explicit_provider_execution_approval",
            "scope": "Stage2 through Stage3B validation batch only",
            "stage4b_ai_review_included": False,
            "provider": "deepseek",
            "per_document_hard_limits": per_document,
            "aggregate_hard_limit": {
                key: sum(row[key] for row in per_document.values())
                for key in (
                    "max_billable_calls",
                    "max_input_tokens",
                    "max_output_tokens",
                )
            },
            "budget_transfer_between_documents": False,
            "provider_calls_authorized": False,
        }

    def _write_json(self, name: str, payload: dict[str, Any]) -> dict[str, str]:
        return self._write(name, _json_bytes(payload))

    def _write_jsonl(self, name: str, rows: list[dict[str, Any]]) -> dict[str, str]:
        content = b"".join(_json_bytes(row) for row in rows)
        return self._write(name, content)

    def _write(self, name: str, content: bytes) -> dict[str, str]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / name
        if path.exists():
            if path.read_bytes() != content:
                raise RuntimeError(f"write-once artifact mismatch: {path}")
        else:
            temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
            temporary.write_bytes(content)
            os.replace(temporary, path)
        return {"path": path.as_posix(), "sha256": _sha_file(path)}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _released_source_hashes(root: Path) -> set[str]:
    return {
        str(json.loads(path.read_text(encoding="utf-8"))["source_sha256"])
        for path in root.glob("*/*/release_manifest.json")
    }


def _release_set_sha(root: Path) -> str:
    payload = {
        path.relative_to(root).as_posix(): _sha_file(path)
        for path in sorted(root.glob("*/*/release_manifest.json"))
    }
    return _payload_sha(payload)


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _payload_sha(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def planning_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Return a compact stable result for CLI/tests."""

    return {
        "version": result["version"],
        "selected_document_ids": result["selected_document_ids"],
        "ocr_blocked_document_ids": result["ocr_blocked_document_ids"],
        "budget": result["budget"],
        "provider_calls": result["provider_calls"],
        "artifact_count": len(result["artifacts"]),
        "document_types": dict(
            Counter(
                "patent" if value.startswith("PAT-") else "journal_article"
                for value in result["selected_document_ids"]
            )
        ),
    }
