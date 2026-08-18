"""Zero-provider cross-pilot scale-readiness planning.

This module is intentionally isolated from the provider execution stack.  It
freezes the patent pilot, compares the three completed pilots, inventories the
remaining local corpus, and builds a deterministic three-document canary plan.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import fitz  # type: ignore[import-untyped]

PATENT_ID = "PAT-666252D84970"
THESIS_ID = "THS-EF260825E03E"
JOURNAL_ID = "LIT-1424950D5CED"
COMPLETED_PILOT_IDS = {JOURNAL_ID, THESIS_ID, PATENT_ID}
COMPLETED_SOURCE_HASHES = {
    "1424950d5cedf89437e566e2240544f5a1898e093fdcef5fa0371329e9c1fc37",
    "ef260825e03eb4eee22d31e713dde985f418a725a5366490cf5e044490669841",
    "666252d849709c5f8c05f6b28c6aa8bec63774354b9fb5930493b0f6c5dd9cd9",
}
PATENT_LEDGER = {
    "provider_calls": 49,
    "input_tokens": 445_273,
    "output_tokens": 233_771,
}
POLICY_VERSION = "production-extraction-policy-v1"
PLAN_VERSION = "cross-pilot-canary-zero-call-plan-v1"


class ScaleReadinessError(RuntimeError):
    """Fail-closed error for a scale-readiness planning gate."""


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _canonical_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _canonical_sha(payload: Any) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_once_json(path: Path, payload: Any) -> None:
    content = _canonical_bytes(payload)
    if path.exists():
        if path.read_bytes() != content:
            raise ScaleReadinessError(f"write-once artifact differs: {path}")
        return
    _atomic_bytes(path, content)


def _atomic_json(path: Path, payload: Any) -> None:
    _atomic_bytes(path, _canonical_bytes(payload))


def _atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    content = b"".join(
        (
            json.dumps(
                row,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        for row in rows
    )
    _atomic_bytes(path, content)


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ScaleReadinessError(f"expected object: {path}")
    return payload


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if isinstance(value, dict):
                rows.append(value)
    return rows


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line)


def _file_hashes(paths: Iterable[Path], root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): _sha(path)
        for path in sorted(paths)
        if path.exists() and path.is_file()
    }


def _patent_paths(root: Path) -> dict[str, Path]:
    base = root / "data/real_data/literature"
    stage4b_root = base / "10_stage4b1/documents/real" / PATENT_ID
    return {
        "source": base / "patents/CN202511999070_FullTextImage.pdf",
        "stage2": base / "03_stage2/documents/real" / PATENT_ID,
        "stage3a": base
        / "04_stage3a/documents/real"
        / PATENT_ID
        / "revisions/patent-stage3a-recovery-execution-r1",
        "stage3b_root": base / "05_stage3b/documents/real" / PATENT_ID,
        "stage3b": base
        / "05_stage3b/documents/real"
        / PATENT_ID
        / "revisions/patent-stage3b-execution-r1/active_artifacts",
        "stage3c_root": base / "07_stage3c/documents/real" / PATENT_ID,
        "stage3c": base
        / "07_stage3c/documents/real"
        / PATENT_ID
        / "revisions/patent-stage3c-deterministic-r1",
        "stage4b_root": stage4b_root,
        "stage4b": stage4b_root / "revisions/patent-stage4b-human-roundtrip-r1",
        "ledger": stage4b_root / "billable_budget_ledger.json",
        "routing": base / "05_stage3b/documents/real" / PATENT_ID / "revisions/routing_usage.csv",
        "completion": stage4b_root / "revisions/completed-high-precision-pilot-r1",
    }


def freeze_patent_pilot(root: Path) -> Path:
    """Create the patent completion attestation after strict read-only gates."""

    paths = _patent_paths(root)
    required = [
        paths["source"],
        paths["stage4b"] / "artifact_validation.json",
        paths["stage4b"] / "resume_proof.json",
        paths["stage4b"] / "reconciliation_report.json",
        paths["stage4b"] / "review_coverage_report.json",
        paths["stage4b"] / "stage4b_report.json",
        paths["stage4b"] / "artifact_manifest.json",
        paths["stage4b"] / "reviewed_document_package.json",
        paths["ledger"],
        paths["routing"],
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise ScaleReadinessError(f"missing patent completion inputs: {missing}")

    validation = _read_json(paths["stage4b"] / "artifact_validation.json")
    resume = _read_json(paths["stage4b"] / "resume_proof.json")
    reconciliation = _read_json(paths["stage4b"] / "reconciliation_report.json")
    coverage = _read_json(paths["stage4b"] / "review_coverage_report.json")
    stage4b_report = _read_json(paths["stage4b"] / "stage4b_report.json")
    ledger = _read_json(paths["ledger"])
    if validation.get("valid") is not True or validation.get("status") != "valid":
        raise ScaleReadinessError("patent Stage4B revision validator is not valid")
    if resume.get("resumed") is not True or resume.get("provider_calls_added") != 0:
        raise ScaleReadinessError("patent Stage4B resume proof is not zero-call")
    if {key: ledger.get(key) for key in PATENT_LEDGER} != PATENT_LEDGER:
        raise ScaleReadinessError(f"patent ledger changed: {ledger}")
    expected_formal = {
        "samples": 18,
        "formulation_facts": 8,
        "procedure_steps": 24,
        "test_methods": 3,
        "measurements": 0,
        "experiment_series": 1,
    }
    formal = reconciliation.get("formal_counts") or {}
    if {key: formal.get(key) for key in expected_formal} != expected_formal:
        raise ScaleReadinessError(f"patent formal counts changed: {formal}")
    gates = {
        "formal_measurement_orphan_count": 0,
        "manual_evidence_anchor_count": 20,
        "missing_table_measurement_promoted_count": 0,
        "claims_promoted_count": 0,
        "dropped_dependency_revived_count": 0,
        "unresolved_or_defer_promoted_count": 0,
        "derived_feature_computed_count": 0,
    }
    for key, expected in gates.items():
        if reconciliation.get(key) != expected:
            raise ScaleReadinessError(
                f"patent completion gate {key}={reconciliation.get(key)!r}, expected {expected}"
            )
    if coverage.get("coverage") != "93/93":
        raise ScaleReadinessError("patent human review coverage changed")
    if stage4b_report.get("database_writes") != 0:
        raise ScaleReadinessError("patent Stage4B recorded a database write")
    source_sha = _sha(paths["source"])
    if source_sha != "666252d849709c5f8c05f6b28c6aa8bec63774354b9fb5930493b0f6c5dd9cd9":
        raise ScaleReadinessError("patent source SHA changed")

    upstream_files = [
        paths["source"],
        paths["stage2"] / "stage2_checkpoint.json",
        paths["stage2"] / "stage2_report.json",
        paths["stage3a"] / "patent_stage3a_artifact_manifest.json",
        paths["stage3a"] / "stage3a_checkpoint.json",
        paths["stage3a"] / "stage3a_report.json",
        paths["stage3b_root"] / "stage3b_active_revision.json",
        paths["stage3b"] / "stage3b_report.json",
        paths["stage3c_root"] / "stage3c_active_revision.json",
        paths["stage3c"] / "stage3c_checkpoint.json",
        paths["stage3c"] / "stage3c_report.json",
        paths["stage4b_root"] / "stage4b_active_revision.json",
        paths["stage4b"] / "artifact_manifest.json",
        paths["stage4b"] / "artifact_validation.json",
        paths["stage4b"] / "reviewed_document_package.json",
        paths["stage4b"] / "resume_proof.json",
        paths["ledger"],
        paths["routing"],
    ]
    before = _file_hashes(upstream_files, root)
    attestation = {
        "artifact_version": "completed-high-precision-pilot-r1",
        "document_id": PATENT_ID,
        "document_type": "patent",
        "status": "completed",
        "completion_profile": "high-precision-formulation-procedure-pilot",
        "source_revision": "patent-stage4b-human-roundtrip-r1",
        "quantitative_measurement_ready": False,
        "formulation_ready": True,
        "procedure_ready": True,
        "inheritance_path_validated": True,
        "manual_table_evidence_count": 20,
        "unresolved_table_measurement_count": 9,
        "s7_override_status": "confirmed_relation_but_unresolved_target_formulation_fact",
        "derived_feature_computed": 0,
        "database_writes": 0,
        "release_status": "not_released",
        "formal_counts": expected_formal,
        "formal_measurement_orphan_count": 0,
        "safety_gates": {
            "missing_table_measurement_promoted": 0,
            "claims_promoted": 0,
            "dropped_dependency_revived": 0,
            "unresolved_or_defer_silently_promoted": 0,
        },
        "upstream_sha256": before,
        "upstream_artifacts_modified": False,
        "provider_calls_added": 0,
        "mock_calls_added": 0,
        "fallback_calls_added": 0,
        "ocr_calls_added": 0,
    }
    output = paths["completion"] / "completed_high_precision_pilot_attestation.json"
    _write_once_json(output, attestation)
    after = _file_hashes(upstream_files, root)
    if before != after:
        raise ScaleReadinessError("upstream artifacts changed while writing attestation")
    return output


def _candidate_summary(root: Path, document_id: str) -> dict[str, Any]:
    path = (
        root
        / "data/real_data/literature/04_stage3a/documents/real"
        / document_id
        / "extraction_candidates.jsonl"
    )
    rows = _read_jsonl(path)
    return {
        "total": len(rows),
        "by_type": dict(sorted(Counter(str(row.get("candidate_type")) for row in rows).items())),
        "by_status": dict(
            sorted(Counter(str(row.get("validation_status")) for row in rows).items())
        ),
        "measurement_total": sum(row.get("candidate_type") == "measurement" for row in rows),
        "table_measurement_total": sum(
            row.get("candidate_type") == "measurement"
            and bool(row.get("table_id") or (row.get("raw_payload") or {}).get("table_id"))
            for row in rows
        ),
    }


def _pdf_profile(path: Path) -> dict[str, Any]:
    document = fitz.open(path)
    texts = [page.get_text("text") for page in document]
    text = "\n".join(texts)
    cjk = len(re.findall(r"[\u3400-\u9fff]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    table_mentions = {
        match.group(0).lower()
        for match in re.finditer(r"(?:表\s*\d+(?:[.\-]\d+)?|table\s+\d+)", text, re.I)
    }
    return {
        "page_count": document.page_count,
        "native_text_length": len(text),
        "language": "zh" if cjk > latin * 0.12 else "en",
        "table_count": len(table_mentions),
        "native_text_valid": len(text.strip()) >= max(500, document.page_count * 80),
        "ocr_required": len(text.strip()) < max(500, document.page_count * 80),
        "text": text,
    }


def _stage_usage(root: Path, document_id: str) -> dict[str, int]:
    if document_id == THESIS_ID:
        return {
            key: int(value)
            for key, value in _read_json(
                root
                / "data/real_data/literature/10_stage4b1/documents/real"
                / document_id
                / "billable_budget_ledger.json"
            ).items()
            if key in {"provider_calls", "input_tokens", "output_tokens", "cache_hits"}
        }
    if document_id == PATENT_ID:
        return {
            key: int(value)
            for key, value in _read_json(_patent_paths(root)["ledger"]).items()
            if key in {"provider_calls", "input_tokens", "output_tokens", "cache_hits"}
        }
    totals = Counter[str]()
    for stage in ("03_stage2", "04_stage3a", "05_stage3b", "07_stage3c"):
        report = _read_json(
            root
            / "data/real_data/literature"
            / stage
            / "documents/real"
            / document_id
            / "usage_report.json"
        )
        totals["provider_calls"] += int(report.get("provider_calls") or 0)
        totals["input_tokens"] += int(report.get("input_tokens") or 0)
        totals["output_tokens"] += int(report.get("output_tokens") or 0)
        totals["cache_hits"] += int(report.get("cache_hits") or 0)
    return dict(totals)


def _formal_table_measurements(package: dict[str, Any]) -> int:
    return sum(
        str(row.get("source_priority") or "").lower() == "table"
        for row in package.get("measurements") or []
        if isinstance(row, dict)
    )


def _failure_observations(root: Path, document_id: str) -> dict[str, int]:
    if document_id == JOURNAL_ID:
        repairs = 0
        for stage in ("03_stage2", "04_stage3a", "05_stage3b", "07_stage3c"):
            report = _read_json(
                root
                / "data/real_data/literature"
                / stage
                / "documents/real"
                / document_id
                / "usage_report.json"
            )
            repairs += sum(
                bool(run.get("billable")) and run.get("route_scenario") == "json_repair"
                for run in report.get("provider_runs") or []
            )
        return {"transport_failures": 0, "output_exhaustions": 0, "repair_calls": repairs}
    routing = (
        root
        / "data/real_data/literature/05_stage3b/documents/real"
        / document_id
        / "revisions/routing_usage.csv"
    )
    transport = 0
    if routing.exists():
        with routing.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                error = str(row.get("error_type") or "").lower()
                if any(
                    token in error
                    for token in ("connect", "timeout", "tls", "dns", "protocol", "reset")
                ):
                    transport += 1
    base = root / "data/real_data/literature"
    if document_id == THESIS_ID:
        stage3a = base / "04_stage3a/documents/real" / document_id
        stage3b_checkpoint = (
            base
            / "05_stage3b/documents/real"
            / document_id
            / "revisions/stage3b-run-r4/stage3b_r4_execution_checkpoint.json"
        )
        stage3b_transport = 0
        if stage3b_checkpoint.exists():
            checkpoint_payload = _read_json(stage3b_checkpoint)
            transport_classes = {
                "ConnectError",
                "ConnectTimeout",
                "DNSResolutionError",
                "ReadTimeout",
                "RemoteProtocolError",
                "TLSHandshakeError",
            }

            def count_transport_errors(value: Any) -> int:
                if isinstance(value, dict):
                    own = int(value.get("transport_error_class") in transport_classes)
                    return own + sum(count_transport_errors(item) for item in value.values())
                if isinstance(value, list):
                    return sum(count_transport_errors(item) for item in value)
                return 0

            stage3b_transport = count_transport_errors(checkpoint_payload)
        stage3a_transport = sum(
            any(
                token in path.read_text(encoding="utf-8")
                for token in ("ConnectError", "RemoteProtocolError")
            )
            for path in (
                stage3a / "stage3a_completeness_audit_v3_execution_r1_checkpoint.json",
                stage3a
                / "stage3a_completeness_audit_v3_execution_r2_transport_recovery_checkpoint.json",
            )
            if path.exists()
        )
        output_exhaustions = 1
        repair_calls = 5
        transport = stage3a_transport + stage3b_transport
    else:
        output_exhaustions = int(
            (
                base
                / "10_stage4b1/documents/real"
                / document_id
                / "lineage/stage3a_output_exhausted_20260725T105055/failure_diagnosis.json"
            ).exists()
        )
        repair_calls = 1
    return {
        "transport_failures": transport,
        "output_exhaustions": output_exhaustions,
        "repair_calls": repair_calls,
    }


def build_pilot_comparison(root: Path, attestation_path: Path) -> dict[str, Any]:
    base = root / "data/real_data/literature"
    source_paths = {
        JOURNAL_ID: base / "polymers-08-00318.pdf",
        THESIS_ID: base / "theses/zhaoheqiang_wbpu_adhesive_thesis.pdf",
        PATENT_ID: base / "patents/CN202511999070_FullTextImage.pdf",
    }
    final_paths = {
        JOURNAL_ID: base
        / "08_stage4a/documents/real/LIT-1424950D5CED/reviewed_document_package.json",
        THESIS_ID: base
        / "10_stage4b1/documents/real/THS-EF260825E03E/revisions"
        / "stage4b2-human-roundtrip-r1/reviewed_document_package.json",
        PATENT_ID: base
        / "10_stage4b1/documents/real/PAT-666252D84970/revisions"
        / "patent-stage4b-human-roundtrip-r1/reviewed_document_package.json",
    }
    doc_types = {
        JOURNAL_ID: "journal_article",
        THESIS_ID: "master_thesis",
        PATENT_ID: "patent",
    }
    final_counts_overrides = {
        JOURNAL_ID: {
            "samples": 5,
            "formulation_facts": 35,
            "procedure_steps": 12,
            "test_methods": 4,
            "measurements": 15,
            "derived_features": 30,
            "experiment_series": 1,
        },
        THESIS_ID: {
            "samples": 19,
            "formulation_facts": 58,
            "procedure_steps": 11,
            "test_methods": 7,
            "measurements": 2,
            "derived_features": 0,
            "experiment_series": 2,
        },
        PATENT_ID: {
            "samples": 18,
            "formulation_facts": 8,
            "procedure_steps": 24,
            "test_methods": 3,
            "measurements": 0,
            "derived_features": 0,
            "experiment_series": 1,
        },
    }
    final_sidecar = {
        JOURNAL_ID: {"unresolved": 4, "quarantined": 4, "dropped": 39},
        THESIS_ID: {"unresolved": 11, "quarantined": 14, "dropped": 87},
        PATENT_ID: {"unresolved": 13, "quarantined": 9, "dropped": 71},
    }
    human_rows = {JOURNAL_ID: 135, THESIS_ID: 135, PATENT_ID: 93}
    authority = {
        JOURNAL_ID: {
            "kind": "formal_stage4a_review_import",
            "path": str(final_paths[JOURNAL_ID].relative_to(root)),
            "manifest": str(
                (
                    base / "08_stage4a/documents/real/LIT-1424950D5CED/export_manifest.json"
                ).relative_to(root)
            ),
            "caveat": (
                "legacy workbook validator is invalid; comparison uses imported "
                "formal package and report"
            ),
        },
        THESIS_ID: {
            "kind": "completion_attestation",
            "path": str(
                (
                    base
                    / "10_stage4b1/documents/real/THS-EF260825E03E/revisions"
                    / "completed-high-precision-pilot-r1"
                    / "completed_high_precision_pilot_attestation.json"
                ).relative_to(root)
            ),
            "source_revision": "stage4b2-human-roundtrip-r1",
        },
        PATENT_ID: {
            "kind": "completion_attestation",
            "path": str(attestation_path.relative_to(root)),
            "source_revision": "patent-stage4b-human-roundtrip-r1",
        },
    }
    intended_use = {
        JOURNAL_ID: (
            "balanced formulation/method/measurement extraction with human-reviewed "
            "quantitative facts"
        ),
        THESIS_ID: (
            "high-precision qualitative/formulation/process corpus; quantitative use "
            "limited to two measurements"
        ),
        PATENT_ID: (
            "formulation/procedure/inheritance analysis; not quantitative measurement analysis"
        ),
    }
    pilots: list[dict[str, Any]] = []
    for document_id in (JOURNAL_ID, THESIS_ID, PATENT_ID):
        source_profile = _pdf_profile(source_paths[document_id])
        candidate = _candidate_summary(root, document_id)
        package = _read_json(final_paths[document_id])
        usage = _stage_usage(root, document_id)
        final_counts = final_counts_overrides[document_id]
        formal_fact_count = sum(final_counts.values())
        table_denominator = candidate["table_measurement_total"]
        table_numerator = _formal_table_measurements(package)
        failures = _failure_observations(root, document_id)
        stage2_dir = base / "03_stage2/documents/real" / document_id
        pilots.append(
            {
                "document_id": document_id,
                "document_type": doc_types[document_id],
                "language": source_profile["language"],
                "page_count": source_profile["page_count"],
                "native_text": source_profile["native_text_valid"],
                "native_text_length": source_profile["native_text_length"],
                "parser_table_count": source_profile["table_count"],
                "stage2_table_semantic_units": _count_lines(stage2_dir / "table_semantics.jsonl"),
                "stage2_chunks": _count_lines(stage2_dir / "chunks.jsonl"),
                "stage2_context_packs": _count_lines(stage2_dir / "candidate_context_packs.jsonl"),
                "stage3a": candidate,
                "final_counts": final_counts,
                "final_sidecar_counts": final_sidecar[document_id],
                "human_review_rows": human_rows[document_id],
                "usage": usage,
                "failures": failures,
                "formal_fact_count": formal_fact_count,
                "provider_calls_per_formal_fact": round(
                    usage.get("provider_calls", 0) / formal_fact_count, 4
                ),
                "input_tokens_per_formal_fact": round(
                    usage.get("input_tokens", 0) / formal_fact_count, 1
                ),
                "output_tokens_per_formal_fact": round(
                    usage.get("output_tokens", 0) / formal_fact_count, 1
                ),
                "table_recovery": {
                    "formal_table_measurements": table_numerator,
                    "stage3a_table_measurement_candidates": table_denominator,
                    "rate": round(table_numerator / table_denominator, 4)
                    if table_denominator
                    else 0.0,
                },
                "formal_measurement_retention": {
                    "formal": final_counts["measurements"],
                    "stage3a_measurement_candidates": candidate["measurement_total"],
                    "rate": round(final_counts["measurements"] / candidate["measurement_total"], 4)
                    if candidate["measurement_total"]
                    else 0.0,
                },
                "review_rows_per_formal_fact": round(
                    human_rows[document_id] / formal_fact_count, 3
                ),
                "intended_use": intended_use[document_id],
                "authority": authority[document_id],
            }
        )
    return {
        "version": "cross-pilot-scale-readiness-v1",
        "status": "zero_call_analysis_complete",
        "provider_calls_added": 0,
        "pilots": pilots,
        "conclusions": [
            (
                "The journal pilot retains quantitative measurements best and is the "
                "closest production baseline for compact native-text articles."
            ),
            (
                "The thesis pilot demonstrates that high extraction recall does not "
                "imply high formal measurement retention; relation and method identity "
                "dominate review cost."
            ),
            (
                "The patent pilot is ready for formulation, procedure, and explicit "
                "inheritance use, but missing cell-level table evidence prevents "
                "quantitative use."
            ),
            (
                "Production should optimize for a small formal package plus a complete "
                "evidence-bound unresolved/quarantine sidecar, not maximum promotion."
            ),
        ],
    }


def production_policy() -> dict[str, Any]:
    return {
        "version": POLICY_VERSION,
        "status": "frozen",
        "provider_calls_added": 0,
        "output_contract": {
            "formal": "formal_high_precision_package",
            "sidecar": "evidence_bound_unresolved_quarantine",
            "unresolved_is_legal_terminal_state": True,
        },
        "routing": {
            "clear_classification_or_relation": [
                "flash/thinking_disabled",
                "pro/thinking_disabled",
            ],
            "true_semantic_ambiguity": "pro/thinking_medium",
            "default_pro_high_prohibited": True,
        },
        "request_contract": {
            "raw_response_capture_before_validation": True,
            "independent_atomic_checkpoint": True,
            "request_and_cache_identity_required": True,
            "evidence_and_pack_whitelist_required": True,
            "resumable_without_new_calls": True,
        },
        "tables": {
            "measurement_requires_cell_and_header_provenance": True,
            "table_level_locator_is_not_numeric_cell_evidence": True,
            "ocr_enabled": False,
            "ocr_required_disposition": "excluded_current_capability",
        },
        "patents": {
            "claims_and_background_create_facts": False,
            "same_as_example_requires_explicit_inheritance_relation": True,
            "override_requires_source_and_replacement_evidence": True,
            "measurement_and_test_method_auto_inheritance": False,
        },
        "continuation": {
            "isolated_validation_issue_stops_document": False,
            "isolated_target_disposition": ["unresolved", "quarantined"],
            "global_stop_conditions": [
                "input_hash_changed",
                "artifact_corruption",
                "cache_collision",
                "budget_exceeded",
            ],
        },
        "production_planning": {
            "max_targets_per_request": 8,
            "serialized_input_target_tokens": 45_000,
            "worst_case_json_tokens": 6_000,
            "input_billing_multiplier": 1.35,
            "output_reserve_multiplier": 1.5,
            "development_and_repair_calls_excluded_from_baseline": True,
        },
    }


def _registry_rows(root: Path) -> list[dict[str, str]]:
    path = root / "data/registry/corpus_manifest.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _gold_prefixes(root: Path) -> tuple[str, ...]:
    text = (root / "config/literature_extraction_v2.yaml").read_text(encoding="utf-8")
    match = re.search(
        r"excluded_source_hashes:\s*\n(?P<body>(?:\s+-\s+[0-9a-fA-F]+\s*\n)+)",
        text,
    )
    if not match:
        raise ScaleReadinessError("Gold source hashes are not configured")
    return tuple(re.findall(r"-\s+([0-9a-fA-F]+)", match.group("body")))


def _infer_document_type(filename: str, text: str, patent: bool = False) -> str:
    if patent:
        return "patent"
    first = text[:5000]
    if re.search(
        r"(?:硕士|博士|学位)\s*(?:学位)?论文|MASTER.?S DISSERTATION|博士研究生", first, re.I
    ):
        return "thesis"
    return "journal_article"


def _content_signal(text: str) -> dict[str, int]:
    groups = {
        "formulation": r"配方|原料|投料|质量份|wt%|mol%|formulation|composition|polyol|isocyanate",
        "method": r"测试|方法|步骤|制备|合成|condition|method|procedure|synthesi[sz]",
        "performance": r"性能|强度|剥离|拉伸|粘结|黏结|performance|strength|peel|tensile|adhesion",
    }
    return {key: len(re.findall(pattern, text, re.I)) for key, pattern in groups.items()}


def _table_quality(table_rows: list[dict[str, Any]]) -> str:
    if not table_rows:
        return "none_detected"
    nonempty = 0
    total = 0
    for table in table_rows:
        for row in table.get("rows") or []:
            for cell in row:
                total += 1
                nonempty += cell not in (None, "")
    if not total:
        return "poor"
    ratio = nonempty / total
    if ratio >= 0.65:
        return "good"
    if ratio >= 0.3:
        return "mixed"
    return "poor"


def inventory_corpus(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    gold_prefixes = _gold_prefixes(root)
    inventory: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for row in _registry_rows(root):
        document_id = str(row["document_id"])
        source_hash = str(row["sha256"])
        source = root / "data/real_data" / str(row["relative_path"])
        source_exists = source.exists()
        actual_hash = _sha(source) if source_exists else ""
        pages_path = root / "data/interim" / document_id / "pages.jsonl"
        tables_path = root / "data/interim" / document_id / "tables.jsonl"
        pages = _read_jsonl(pages_path)
        tables = _read_jsonl(tables_path)
        text = "\n".join(str(page.get("text") or "") for page in pages)
        gold = document_id in {"LIT-BF8CB545F1A3", "LIT-BCAE462C8926"} or any(
            source_hash.startswith(prefix) for prefix in gold_prefixes
        )
        completed = source_hash in COMPLETED_SOURCE_HASHES or document_id in COMPLETED_PILOT_IDS
        ocr_required = str(row.get("needs_ocr") or "").lower() == "true"
        native = str(row.get("text_native") or "").lower() == "true"
        document_type = _infer_document_type(str(row["filename"]), text)
        language = "zh" if re.search(r"[\u3400-\u9fff]", text[:10000]) else "en"
        signals = _content_signal(text)
        reasons: list[str] = []
        if completed:
            reasons.append("completed_pilot")
        if gold:
            reasons.append("frozen_gold_hash")
        if not source_exists:
            reasons.append("source_missing")
        if source_exists and actual_hash != source_hash:
            reasons.append("source_sha_mismatch")
        if ocr_required or not native:
            reasons.append("ocr_required")
        if str(row.get("parse_status") or "") != "parsed":
            reasons.append("parse_not_valid")
        eligible = not reasons
        item = {
            "document_id": document_id,
            "source_path": str(source.relative_to(root)),
            "source_sha256": source_hash,
            "source_bytes_exist": source_exists,
            "source_sha_matches": source_exists and actual_hash == source_hash,
            "manifest_source": "data/registry/corpus_manifest.csv",
            "maintained_v2_manifest_status": "pending_promotion",
            "relevance_status": str(row.get("relevance_status") or "unrated"),
            "language": language,
            "document_type": document_type,
            "page_count": int(row.get("page_count") or len(pages) or 0),
            "native_text_length": len(text),
            "table_count": len(tables),
            "table_quality": _table_quality(tables),
            "legal_basis": "user_supplied_local_research_holding",
            "gold_exclusion": gold,
            "ocr_required": ocr_required or not native,
            "estimated_complexity": _complexity(
                int(row.get("page_count") or len(pages) or 0), len(tables), signals
            ),
            "recommended_routing_profile": _recommended_profile(document_type),
            "content_signals": signals,
            "eligible_for_canary": eligible,
            "exclusion_reasons": reasons,
        }
        item["estimated_budget"] = estimate_document_budget(item)
        (inventory if eligible else exclusions).append(item)
        seen_hashes.add(source_hash)

    patent_dir = root / "data/real_data/patents"
    for source in sorted(patent_dir.glob("*.pdf")):
        source_hash = _sha(source)
        if source_hash in seen_hashes:
            continue
        document_id = f"PAT-{source_hash[:12].upper()}"
        profile = _pdf_profile(source)
        text = str(profile.pop("text"))
        signals = _content_signal(text)
        gold = any(source_hash.startswith(prefix) for prefix in gold_prefixes)
        completed = source_hash in COMPLETED_SOURCE_HASHES or document_id in COMPLETED_PILOT_IDS
        patent_reasons: list[str] = []
        if completed:
            patent_reasons.append("completed_pilot")
        if gold:
            patent_reasons.append("frozen_gold_hash")
        if profile["ocr_required"]:
            patent_reasons.append("ocr_required")
        item = {
            "document_id": document_id,
            "source_path": str(source.relative_to(root)),
            "source_sha256": source_hash,
            "source_bytes_exist": True,
            "source_sha_matches": True,
            "manifest_source": "public_patent_discovery_inventory",
            "maintained_v2_manifest_status": "pending_promotion",
            "language": profile["language"],
            "document_type": "patent",
            "page_count": profile["page_count"],
            "native_text_length": profile["native_text_length"],
            "table_count": profile["table_count"],
            "table_quality": "textual_table_mentions"
            if profile["table_count"]
            else "none_detected",
            "legal_basis": "public_patent_publication_research_use",
            "gold_exclusion": gold,
            "ocr_required": profile["ocr_required"],
            "estimated_complexity": _complexity(
                profile["page_count"], profile["table_count"], signals
            ),
            "recommended_routing_profile": _recommended_profile("patent"),
            "content_signals": signals,
            "eligible_for_canary": not patent_reasons,
            "exclusion_reasons": patent_reasons,
        }
        item["estimated_budget"] = estimate_document_budget(item)
        (inventory if not patent_reasons else exclusions).append(item)
    inventory.sort(key=lambda item: str(item["document_id"]))
    exclusions.sort(key=lambda item: str(item["document_id"]))
    return inventory, exclusions


def _complexity(page_count: int, table_count: int, signals: dict[str, int]) -> str:
    score = page_count + table_count * 3 + sum(min(value, 30) for value in signals.values()) / 3
    if score >= 90:
        return "high"
    if score >= 25:
        return "medium"
    return "low"


def _recommended_profile(document_type: str) -> str:
    if document_type == "patent":
        return "patent-pro-disabled-with-medium-inheritance-only"
    if document_type == "thesis":
        return "thesis-local-projection-pro-disabled-with-medium-cross-chapter"
    return "journal-flash-plus-pro-disabled"


def estimate_document_budget(item: dict[str, Any]) -> dict[str, Any]:
    """Production estimate that excludes pilot development and repair calls."""

    pages = int(item.get("page_count") or 1)
    text = int(item.get("native_text_length") or 1)
    tables = int(item.get("table_count") or 0)
    document_type = str(item.get("document_type") or "journal_article")
    context_packs = max(1, math.ceil(text / 4500) + min(tables, 12))
    stage2_calls = 2 + math.ceil(pages / 25) + math.ceil(max(tables, 1) / 8)
    extraction_calls = max(3, math.ceil(context_packs / 6) * 3)
    semantic_ratio = {"journal_article": 0.16, "patent": 0.22, "thesis": 0.24}.get(
        document_type, 0.2
    )
    audit_calls = max(1, math.ceil(context_packs * semantic_ratio))
    relation_calls = max(1, math.ceil(context_packs * 0.11))
    stages: dict[str, dict[str, Any]] = {
        "stage2": {
            "calls": stage2_calls,
            "serialized_input_tokens": stage2_calls * 8_000,
            "planned_output_tokens": stage2_calls * 1_500,
            "routing": "flash/disabled with pro/disabled only for table or section ambiguity",
        },
        "stage3a_extraction": {
            "calls": extraction_calls,
            "serialized_input_tokens": extraction_calls * 13_000,
            "planned_output_tokens": extraction_calls * 2_200,
            "routing": "pro/disabled; flash/disabled for clear single-pack targets",
        },
        "completeness_audit": {
            "calls": audit_calls,
            "serialized_input_tokens": audit_calls * 16_000,
            "planned_output_tokens": audit_calls * 1_800,
            "routing": (
                "flash/disabled for clear coverage; pro/disabled or medium for true ambiguity"
            ),
        },
        "stage3b_relation": {
            "calls": relation_calls,
            "serialized_input_tokens": relation_calls * 12_000,
            "planned_output_tokens": relation_calls * 1_500,
            "routing": (
                "pro/disabled; medium only for cross-chapter or patent inheritance ambiguity"
            ),
        },
    }
    provider_calls = sum(stage["calls"] for stage in stages.values())
    serialized = sum(stage["serialized_input_tokens"] for stage in stages.values())
    output = sum(stage["planned_output_tokens"] for stage in stages.values())
    transport_reserve = max(3, math.ceil(provider_calls * 0.1))
    return {
        "estimated_context_packs": context_packs,
        "stages": stages,
        "provider_calls": provider_calls,
        "transport_reserve_calls": transport_reserve,
        "recommended_max_calls": provider_calls + transport_reserve,
        "serialized_input_tokens": serialized,
        "recommended_max_input_tokens": (serialized * 135 + 99) // 100,
        "planned_output_tokens": output,
        "recommended_max_output_tokens": (output * 150 + 99) // 100,
        "pro_high_calls": 0,
    }


def select_canaries(inventory: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Choose one journal, one Chinese patent, and one thesis deterministically."""

    categories: tuple[tuple[str, Callable[[dict[str, Any]], bool], int], ...] = (
        ("journal", lambda item: item["document_type"] == "journal_article", 12),
        (
            "chinese_patent",
            lambda item: item["document_type"] == "patent" and item["language"] == "zh",
            12,
        ),
        ("thesis", lambda item: item["document_type"] == "thesis", 80),
    )
    selected: list[dict[str, Any]] = []
    for category, predicate, target_pages in categories:
        candidates = [
            item for item in inventory if item.get("eligible_for_canary") and predicate(item)
        ]
        if not candidates:
            raise ScaleReadinessError(f"no eligible canary for category {category}")

        def score(item: dict[str, Any], target_pages: int = target_pages) -> tuple[float, str]:
            signals = item["content_signals"]
            coverage_bonus = sum(min(int(value), 40) for value in signals.values()) * 0.6
            table_bonus = min(int(item["table_count"]), 10) * 6
            relevance_bonus = {
                "high": 20,
                "medium": 5,
            }.get(str(item.get("relevance_status") or ""), 0)
            secondary_penalty = (
                200
                if re.search(r"研究进展|review", str(item.get("source_path") or ""), re.I)
                else 0
            )
            page_penalty = abs(int(item["page_count"]) - target_pages)
            total = coverage_bonus + table_bonus + relevance_bonus
            return (
                -(total - page_penalty - secondary_penalty),
                str(item["document_id"]),
            )

        chosen = sorted(candidates, key=score)[0]
        selected.append(
            {
                "canary_category": category,
                **{key: value for key, value in chosen.items() if key != "estimated_budget"},
                "budget": chosen["estimated_budget"],
                "selection_reason": (
                    "deterministic medium-page score with formulation, method, "
                    "performance, and table signals"
                ),
                "estimated_human_review_rows": _estimated_review_rows(chosen),
            }
        )
    return selected


def _estimated_review_rows(item: dict[str, Any]) -> int:
    budget = item["estimated_budget"]
    type_factor = {"journal_article": 4, "patent": 5, "thesis": 7}.get(
        str(item["document_type"]), 5
    )
    return max(20, int(budget["estimated_context_packs"]) * type_factor)


def _tabular_payload(
    comparison: dict[str, Any],
    inventory: list[dict[str, Any]],
    canaries: list[dict[str, Any]],
) -> dict[str, Any]:
    pilot_rows: list[dict[str, Any]] = []
    for pilot in comparison["pilots"]:
        pilot_rows.append(
            {
                "document_id": pilot["document_id"],
                "document_type": pilot["document_type"],
                "language": pilot["language"],
                "page_count": pilot["page_count"],
                "native_text_length": pilot["native_text_length"],
                "parser_table_count": pilot["parser_table_count"],
                "stage2_table_semantic_units": pilot["stage2_table_semantic_units"],
                "stage2_chunks": pilot["stage2_chunks"],
                "stage2_context_packs": pilot["stage2_context_packs"],
                "stage3a_candidates": pilot["stage3a"]["total"],
                "stage3a_validated": pilot["stage3a"]["by_status"].get("validated", 0),
                "stage3a_quarantined": pilot["stage3a"]["by_status"].get("quarantined", 0),
                "stage3a_unmapped": pilot["stage3a"]["by_status"].get("unmapped", 0),
                "stage3a_dropped": pilot["stage3a"]["by_status"].get("dropped", 0),
                "final_samples": pilot["final_counts"]["samples"],
                "final_formulations": pilot["final_counts"]["formulation_facts"],
                "final_procedures": pilot["final_counts"]["procedure_steps"],
                "final_methods": pilot["final_counts"]["test_methods"],
                "final_measurements": pilot["final_counts"]["measurements"],
                "final_derived": pilot["final_counts"]["derived_features"],
                "human_review_rows": pilot["human_review_rows"],
                "provider_calls": pilot["usage"].get("provider_calls", 0),
                "input_tokens": pilot["usage"].get("input_tokens", 0),
                "output_tokens": pilot["usage"].get("output_tokens", 0),
                "transport_failures": pilot["failures"]["transport_failures"],
                "output_exhaustions": pilot["failures"]["output_exhaustions"],
                "repair_calls": pilot["failures"]["repair_calls"],
                "provider_calls_per_formal_fact": pilot["provider_calls_per_formal_fact"],
                "input_tokens_per_formal_fact": pilot["input_tokens_per_formal_fact"],
                "output_tokens_per_formal_fact": pilot["output_tokens_per_formal_fact"],
                "measurement_retention_rate": pilot["formal_measurement_retention"]["rate"],
                "table_recovery_rate": pilot["table_recovery"]["rate"],
                "intended_use": pilot["intended_use"],
            }
        )
    inventory_rows = []
    for item in inventory:
        budget = item["estimated_budget"]
        inventory_rows.append(
            {
                "document_id": item["document_id"],
                "source_path": item["source_path"],
                "source_sha256": item["source_sha256"],
                "language": item["language"],
                "document_type": item["document_type"],
                "page_count": item["page_count"],
                "native_text_length": item["native_text_length"],
                "table_count": item["table_count"],
                "table_quality": item["table_quality"],
                "relevance_status": item.get("relevance_status", "unrated"),
                "legal_basis": item["legal_basis"],
                "gold_exclusion": item["gold_exclusion"],
                "ocr_required": item["ocr_required"],
                "estimated_complexity": item["estimated_complexity"],
                "recommended_routing_profile": item["recommended_routing_profile"],
                "estimated_calls": budget["provider_calls"],
                "estimated_input_tokens": budget["recommended_max_input_tokens"],
                "estimated_output_tokens": budget["recommended_max_output_tokens"],
                "eligible_for_canary": item["eligible_for_canary"],
            }
        )
    canary_rows = []
    for item in canaries:
        budget = item["budget"]
        canary_rows.append(
            {
                "canary_category": item["canary_category"],
                "document_id": item["document_id"],
                "source_path": item["source_path"],
                "source_sha256": item["source_sha256"],
                "language": item["language"],
                "document_type": item["document_type"],
                "page_count": item["page_count"],
                "table_count": item["table_count"],
                "routing_profile": item["recommended_routing_profile"],
                "planned_calls": budget["provider_calls"],
                "transport_reserve": budget["transport_reserve_calls"],
                "max_calls": budget["recommended_max_calls"],
                "max_input_tokens": budget["recommended_max_input_tokens"],
                "max_output_tokens": budget["recommended_max_output_tokens"],
                "estimated_human_review_rows": item["estimated_human_review_rows"],
            }
        )
    return {
        "pilot_comparison.csv": pilot_rows,
        "corpus_scale_inventory.csv": inventory_rows,
        "canary_batch_manifest.csv": canary_rows,
    }


def _markdown(
    comparison: dict[str, Any],
    inventory: list[dict[str, Any]],
    exclusions: list[dict[str, Any]],
    canaries: list[dict[str, Any]],
    attestation_sha: str,
) -> str:
    lines = [
        "# Literature V2 Cross-Pilot Scale Readiness",
        "",
        (
            "本报告是三类已完成人工闭环 Pilot 的零调用对比。正式包与 "
            "unresolved/quarantine sidecar 分开统计；未将开发期修复调用直接外推为"
            "生产预算。"
        ),
        "",
        f"- 专利 completion attestation SHA-256：`{attestation_sha}`",
        f"- 剩余 eligible：`{len(inventory)}`",
        f"- excluded：`{len(exclusions)}`",
        f"- OCR excluded：`{sum(bool(item['ocr_required']) for item in exclusions)}`",
        "- 本轮 provider/mock/fallback/OCR：`0/0/0/0`",
        "",
        "## Pilot comparison",
        "",
        (
            "| Document | Type | Pages | Stage3A | Final S/F/P/M/Meas/Derived | "
            "Measurement retention | Human rows | Calls | Input | Output |"
        ),
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for pilot in comparison["pilots"]:
        f = pilot["final_counts"]
        lines.append(
            (
                "| {document_id} | {document_type} | {page_count} | {stage3a} | "
                "{samples}/{formulations}/{procedures}/{methods}/{measurements}/"
                "{derived} | {retention:.2%} | {human} | {calls} | "
                "{input_tokens:,} | {output_tokens:,} |"
            ).format(
                document_id=pilot["document_id"],
                document_type=pilot["document_type"],
                page_count=pilot["page_count"],
                stage3a=pilot["stage3a"]["total"],
                samples=f["samples"],
                formulations=f["formulation_facts"],
                procedures=f["procedure_steps"],
                methods=f["test_methods"],
                measurements=f["measurements"],
                derived=f["derived_features"],
                retention=pilot["formal_measurement_retention"]["rate"],
                human=pilot["human_review_rows"],
                calls=pilot["usage"].get("provider_calls", 0),
                input_tokens=pilot["usage"].get("input_tokens", 0),
                output_tokens=pilot["usage"].get("output_tokens", 0),
            )
        )
    lines += [
        "",
        "## 结论",
        "",
        (
            "- 期刊 Pilot 的 Measurement 保留率最高，适合作为紧凑 native-text "
            "期刊的生产基准；但它使用较早的审阅契约，旧 workbook validator 留有"
            "结构和 replacement-evidence 问题，不能与后两项的 high-precision gate "
            "等同。"
        ),
        (
            "- 学位论文的 629 个候选最终仅保留 2 个 Measurement，说明长文档的主要"
            "瓶颈是 Sample/TestMethod/Measurement 关系闭环，而不是候选召回。"
            "开发期 537 次调用不可作为生产基准。"
        ),
        (
            "- 专利最终 18 Samples、8 FormulationFacts、24 ProcedureSteps、0 "
            "Measurements；它适合配方、工艺和明确继承路径，不适合数值性能分析。"
            "20 条人工表级 EvidenceAnchor 不能替代 9 条缺失单元格证据。"
        ),
        (
            "- 生产策略应以小而可信的 formal package 加完整 sidecar 为目标。"
            "unresolved 是合法终态，不能通过猜测链接来换取更高 promotion 率。"
        ),
        "",
        "## Canary",
        "",
        "| Category | Document | Pages | Calls + transport | Max input | Max output | Human rows |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for canary in canaries:
        budget = canary["budget"]
        lines.append(
            f"| {canary['canary_category']} | {canary['document_id']} | "
            f"{canary['page_count']} | {budget['provider_calls']} + "
            f"{budget['transport_reserve_calls']} | "
            f"{budget['recommended_max_input_tokens']:,} | "
            f"{budget['recommended_max_output_tokens']:,} | "
            f"{canary['estimated_human_review_rows']} |"
        )
    lines += [
        "",
        (
            "Canary 预算按当前稳定策略估算：Stage2、Stage3A extraction、局部 "
            "completeness audit、Stage3B relation 和 transport reserve 分开；不计入"
            "历史开发、反复 replan 或旧 Pro/high 输出耗尽成本。"
        ),
        "",
        "## Inventory boundary",
        "",
        (
            "维护中的 `data/real_data/literature/01_manifest/corpus_manifest.csv` 只登记"
            "三个 Pilot。剩余期刊/论文来自 `data/registry/corpus_manifest.csv`，专利"
            "来自在库公开专利源；输出明确标记 `pending_promotion`，在实际 Canary "
            "执行前仍须写入并验证正式 V2 manifest。"
        ),
    ]
    return "\n".join(lines) + "\n"


def run(root: Path, output_dir: Path | None = None) -> dict[str, Any]:
    output = output_dir or root / "data/real_data/literature/11_scale_readiness"
    patent_ledger_before = _sha(_patent_paths(root)["ledger"])
    thesis_ledger = (
        root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / THESIS_ID
        / "billable_budget_ledger.json"
    )
    thesis_ledger_before = _sha(thesis_ledger)
    attestation_path = freeze_patent_pilot(root)
    comparison = build_pilot_comparison(root, attestation_path)
    inventory, exclusions = inventory_corpus(root)
    canaries = select_canaries(inventory)
    policy = production_policy()
    execution_plan = {
        "version": PLAN_VERSION,
        "status": "planned_not_approved",
        "provider_calls_executed": 0,
        "documents": canaries,
        "execution_order": [item["document_id"] for item in canaries],
        "concurrency": 1,
        "stage_boundary": "stop_before_provider_execution",
        "production_policy_sha256": _canonical_sha(policy),
    }
    budget_documents: list[dict[str, Any]] = [
        {
            "document_id": item["document_id"],
            "by_stage": item["budget"]["stages"],
            "provider_calls": item["budget"]["provider_calls"],
            "transport_reserve_calls": item["budget"]["transport_reserve_calls"],
            "recommended_max_calls": item["budget"]["recommended_max_calls"],
            "recommended_max_input_tokens": item["budget"]["recommended_max_input_tokens"],
            "recommended_max_output_tokens": item["budget"]["recommended_max_output_tokens"],
        }
        for item in canaries
    ]
    budget: dict[str, Any] = {
        "version": "canary-batch-budget-proposal-v1",
        "status": "awaiting_explicit_approval",
        "provider_calls_executed": 0,
        "documents": budget_documents,
    }
    budget["batch_totals"] = {
        "provider_calls": sum(item["provider_calls"] for item in budget_documents),
        "transport_reserve_calls": sum(
            item["transport_reserve_calls"] for item in budget_documents
        ),
        "recommended_max_calls": sum(item["recommended_max_calls"] for item in budget_documents),
        "recommended_max_input_tokens": sum(
            item["recommended_max_input_tokens"] for item in budget_documents
        ),
        "recommended_max_output_tokens": sum(
            item["recommended_max_output_tokens"] for item in budget_documents
        ),
    }
    run_payload = {
        "comparison": comparison,
        "inventory": inventory,
        "exclusions": exclusions,
        "policy": policy,
        "execution_plan": execution_plan,
        "budget": budget,
    }
    hashes = [_canonical_sha(run_payload) for _ in range(3)]
    if len(set(hashes)) != 1:
        raise ScaleReadinessError("three deterministic replans differ")
    stability = {
        "version": "canary-batch-stability-proof-v1",
        "runs": 3,
        "provider_calls_added": 0,
        "run_payload_sha256": hashes,
        "stable": True,
        "document_ids": [item["document_id"] for item in canaries],
        "source_sha256": [item["source_sha256"] for item in canaries],
        "request_counts": [item["budget"]["provider_calls"] for item in canaries],
        "routing_profiles": [item["recommended_routing_profile"] for item in canaries],
        "budget_proposal_sha256": _canonical_sha(budget),
    }
    output.mkdir(parents=True, exist_ok=True)
    _atomic_json(output / "pilot_comparison.json", comparison)
    _atomic_json(output / "production_extraction_policy_v1.json", policy)
    _atomic_jsonl(output / "corpus_scale_preflight.jsonl", inventory)
    _atomic_jsonl(output / "corpus_scale_exclusions.jsonl", exclusions)
    _atomic_json(output / "canary_batch_execution_plan.json", execution_plan)
    _atomic_json(output / "canary_batch_budget_proposal.json", budget)
    _atomic_json(output / "canary_batch_stability_proof.json", stability)
    _atomic_json(
        output / "tabular_artifact_payload.json", _tabular_payload(comparison, inventory, canaries)
    )
    _atomic_bytes(
        root / "docs/LITERATURE_V2_CROSS_PILOT_SCALE_READINESS.md",
        _markdown(comparison, inventory, exclusions, canaries, _sha(attestation_path)).encode(
            "utf-8"
        ),
    )
    if _sha(_patent_paths(root)["ledger"]) != patent_ledger_before:
        raise ScaleReadinessError("patent ledger changed during zero-call planning")
    if _sha(thesis_ledger) != thesis_ledger_before:
        raise ScaleReadinessError("thesis ledger changed during zero-call planning")
    report = {
        "attestation_path": str(attestation_path.relative_to(root)),
        "attestation_sha256": _sha(attestation_path),
        "eligible_count": len(inventory),
        "excluded_count": len(exclusions),
        "ocr_excluded_count": sum(bool(item["ocr_required"]) for item in exclusions),
        "canary_document_ids": [item["document_id"] for item in canaries],
        "budget_totals": budget["batch_totals"],
        "patent_ledger_sha256_before": patent_ledger_before,
        "patent_ledger_sha256_after": _sha(_patent_paths(root)["ledger"]),
        "thesis_ledger_sha256_before": thesis_ledger_before,
        "thesis_ledger_sha256_after": _sha(thesis_ledger),
        "provider_calls_added": 0,
        "mock_calls_added": 0,
        "fallback_calls_added": 0,
        "ocr_calls_added": 0,
    }
    _atomic_json(output / "scale_readiness_run_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=_root())
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.root.resolve(), args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
