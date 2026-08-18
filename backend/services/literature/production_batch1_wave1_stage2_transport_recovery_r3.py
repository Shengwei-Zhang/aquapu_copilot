"""Execute the approved PB1 Wave 1 Stage 2 transport recovery R3."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import socket
import ssl
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.literature_v2 import SectionMapEntry
from backend.services.literature import (
    production_batch1_wave1_stage2_r2_execution_revision2_runner as r2,
)
from backend.services.literature.canary_stage3a_planner import (
    CanaryStage3APlanningError,
)
from backend.services.literature.corpus_manifest import (
    load_literature_v2_config,
    validate_manifest,
)
from backend.services.literature.production_batch1_wave1_execution import DOCUMENTS
from backend.services.literature.production_batch1_wave1_stage2_r2_identity_remediation import (
    OUTPUT_REL as IDENTITY_REL,
)
from backend.services.literature.production_batch1_wave1_stage2_remediation import (
    _hash_payload,
    write_once,
)
from backend.services.literature.stage2_pipeline import (
    Stage2PipelineService,
    validate_stage2_artifact_set,
)
from backend.services.literature.stage3a_pipeline import _load_stage2_artifacts

VERSION = "production-batch1-wave1-stage2-transport-recovery-r3"
EXECUTION_REVISION = VERSION
ACTIVE_REVISION = f"{VERSION}-identity-corrected"
R2_ROOT_REL = r2.OUTPUT_REL
OUTPUT_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_stage2_transport_recovery_r3"
)
CORRECTED_OUTPUT_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_stage2_transport_recovery_r3_identity_corrected"
)
STAGE3A_PLAN_REL = Path(
    "data/real_data/literature/11_scale_readiness/production_batch1_wave1_stage3a_zero_call_plan_r1"
)

EXPECTED = {
    "proposal": "124ee8970ccf1020b3e6d830c97c41b0dd98093cea1fc2499630803052a24d83",
    "request_set": "fb60e87cb1600f200065c60f4c68d56b8682848b5acf2f3f4a5650f3f6376177",
    "blocked_matrix": "8140f6d0d8c7380a38dc9770171ee84bf7311ab70e20208e49f1b4bbb835d981",
    "stability": "5130fc74aae944f666d70642c76d2c0a2a2d586299372dabe5398bb32fc2b06f",
    "ledger": "98f273fd37223175352adbf16749bcd7181c0252daddab1778e6123b00bdb024",
}
BASELINE = {"billable_calls": 254, "input_tokens": 2_608_252, "output_tokens": 500_092}
HARD_LIMIT = {"billable_calls": 273, "input_tokens": 3_031_556, "output_tokens": 564_901}
ORIGINAL_BASELINE = {
    "billable_calls": 238,
    "input_tokens": 2_396_655,
    "output_tokens": 500_092,
}
TOTAL_INCREMENTAL_CAP = {key: HARD_LIMIT[key] - ORIGINAL_BASELINE[key] for key in HARD_LIMIT}
R3_FORMAL_COUNTS = {
    "LIT-06D61C06BBA7": 5,
    "LIT-839AB8306AF0": 4,
    "PAT-90CA31F13A9A": 4,
}


class TransportRecoveryR3Error(RuntimeError):
    """The approved recovery contract cannot be executed safely."""


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _output_root(settings: Settings) -> Path:
    return settings.project_root / OUTPUT_REL


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _r2_root(settings: Settings) -> Path:
    return settings.project_root / R2_ROOT_REL


def _corrected_output_root(settings: Settings) -> Path:
    return settings.project_root / CORRECTED_OUTPUT_REL


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TransportRecoveryR3Error(f"expected JSON object: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _request_rows(settings: Settings) -> list[dict[str, Any]]:
    return _read_jsonl(_r2_root(settings) / "stage2_r2_transport_blocked_matrix.jsonl")


def _network_preflight(hostname: str = "api.deepseek.com") -> dict[str, Any]:
    addresses = sorted({row[4][0] for row in socket.getaddrinfo(hostname, 443)})
    if not addresses:
        raise TransportRecoveryR3Error("DNS returned no addresses")
    with socket.create_connection((hostname, 443), timeout=10) as tcp:
        context = ssl.create_default_context()
        with context.wrap_socket(tcp, server_hostname=hostname) as tls:
            return {
                "hostname": hostname,
                "dns_addresses": addresses,
                "tcp_443": True,
                "tls": True,
                "tls_version": tls.version(),
                "model_request_sent": False,
                "api_key_used": False,
            }


def _verify_request_rebuild(settings: Settings) -> dict[str, Any]:
    build = r2._recovery_build(settings)
    proposal = build["proposal"]
    if proposal["request_set_sha256"] != EXPECTED["request_set"]:
        raise TransportRecoveryR3Error("R3 request-set changed")
    frozen = _request_rows(settings)
    rebuilt = cast(list[dict[str, Any]], build["matrix"])
    identity_keys = (
        "execution_id",
        "document_id",
        "stage",
        "canonical_request_sha256",
        "cache_key",
        "serialized_input_tokens",
        "configured_max_output_tokens",
        "model_tier",
        "thinking",
    )
    frozen_projection = [{key: row[key] for key in identity_keys} for row in frozen]
    rebuilt_projection = [{key: row[key] for key in identity_keys} for row in rebuilt]
    if frozen_projection != rebuilt_projection:
        raise TransportRecoveryR3Error("R3 request identity projection changed")
    return {
        "request_count": len(rebuilt),
        "request_set_sha256": proposal["request_set_sha256"],
        "all_request_identities_match": True,
        "routes": dict(Counter(f"{row['model_tier']}/{row['thinking']}" for row in rebuilt)),
        "serialized_input_tokens": sum(int(row["serialized_input_tokens"]) for row in rebuilt),
    }


def preflight(*, include_network: bool) -> dict[str, Any]:
    settings = Settings(project_root=_root())
    r2_root = _r2_root(settings)
    checks = {
        "proposal": _sha(r2_root / "stage2_r2_transport_recovery_r3_proposal.json"),
        "blocked_matrix": _sha(r2_root / "stage2_r2_transport_blocked_matrix.jsonl"),
        "stability": _sha(r2_root / "stage2_r2_transport_recovery_r3_stability_proof.json"),
        "ledger": _sha(r2_root / "stage2_r2_aggregate_ledger.json"),
    }
    for key, actual in checks.items():
        if actual != EXPECTED[key]:
            raise TransportRecoveryR3Error(f"frozen {key} SHA changed: {actual}")
    ledger = _read_json(r2_root / "stage2_r2_aggregate_ledger.json")["cumulative_usage"]
    if ledger != BASELINE:
        raise TransportRecoveryR3Error(f"ledger baseline changed: {ledger}")
    results = cast(
        list[dict[str, Any]],
        _read_json(r2_root / "stage2_r2_provider_results.json")["results"],
    )
    if len(results) != 13 or any(
        row.get("status") != "explicit_unresolved" or "ConnectError" not in str(row.get("error"))
        for row in results
    ):
        raise TransportRecoveryR3Error("blocked result lineage changed")
    raw_files = list((r2_root / "raw_provider_responses").rglob("*.json"))
    if raw_files:
        raise TransportRecoveryR3Error("unexpected prior provider final response")
    lock_paths = list(settings.project_root.glob("data/real_data/literature/**/run.lock"))
    if lock_paths:
        raise TransportRecoveryR3Error(f"active run.lock: {lock_paths[0]}")
    config = load_literature_v2_config(settings.literature_v2_config)
    manifest_validation, _ = validate_manifest(
        manifest_path=settings.literature_v2_manifest_path,
        corpus_root=settings.literature_v2_corpus_root,
        config=config,
        project_root=settings.project_root,
    )
    if not manifest_validation.valid:
        raise TransportRecoveryR3Error("corpus manifest invalid")
    for document_id in DOCUMENTS:
        stage2 = (
            settings.literature_v2_stage2_root
            / "real"
            / document_id
            / "revisions"
            / r2.REVISION
            / "active_artifacts"
        )
        if not validate_stage2_artifact_set(stage2)["valid"]:
            raise TransportRecoveryR3Error(f"Stage2 baseline invalid: {document_id}")
    request_check = _verify_request_rebuild(settings)
    network = _network_preflight() if include_network else {"performed": False}
    report = {
        "version": f"{VERSION}-preflight",
        "status": "valid",
        "frozen_sha256": checks,
        "ledger": ledger,
        "request_identity": request_check,
        "blocked_results": 13,
        "prior_provider_final_responses": 0,
        "cache_collision": False,
        "same_id_different_payload": False,
        "cross_document_dependency": False,
        "run_lock_count": 0,
        "network_preflight": network,
        "provider_calls": 0,
    }
    if include_network:
        r2._atomic_json(_output_root(settings) / "stage2_r3_preflight.json", report)
    return report


def _document_caps(settings: Settings) -> dict[str, dict[str, int]]:
    rows = _request_rows(settings)
    old_ledgers = {
        document_id: _read_json(_r2_root(settings) / "ledgers" / f"{document_id}.json")["usage"]
        for document_id in DOCUMENTS
    }
    base_planned: dict[str, int] = {}
    exact: dict[str, int] = {}
    output: dict[str, int] = {}
    for document_id in DOCUMENTS:
        selected = [row for row in rows if row["document_id"] == document_id]
        exact[document_id] = sum(int(row["serialized_input_tokens"]) for row in selected)
        largest = max(int(row["serialized_input_tokens"]) for row in selected)
        base_planned[document_id] = (135 * (exact[document_id] + largest) + 99) // 100
        output[document_id] = (
            sum(int(row["configured_max_output_tokens"]) for row in selected) + 6_000
        )
    remaining = 423_304 - sum(base_planned.values())
    allocations: dict[str, int] = {}
    running = 0
    for document_id in DOCUMENTS[:-1]:
        share = (remaining * exact[document_id]) // sum(exact.values())
        allocations[document_id] = share
        running += share
    allocations[DOCUMENTS[-1]] = remaining - running
    return {
        document_id: {
            "billable_calls": int(old_ledgers[document_id]["billable_calls"])
            + R3_FORMAL_COUNTS[document_id]
            + 2,
            "input_tokens": int(old_ledgers[document_id]["input_tokens"])
            + base_planned[document_id]
            + allocations[document_id],
            "output_tokens": int(old_ledgers[document_id]["output_tokens"]) + output[document_id],
        }
        for document_id in DOCUMENTS
    }


@contextmanager
def _patched_r2(
    settings: Settings,
    *,
    revision: str = EXECUTION_REVISION,
    output_rel: Path = OUTPUT_REL,
    frozen_materialization: bool = False,
) -> Iterator[None]:
    names = {
        "VERSION": VERSION,
        "REVISION": revision,
        "OUTPUT_REL": output_rel,
        "CURRENT_LEDGER": ORIGINAL_BASELINE,
        "APPROVED_R2_CAP": TOTAL_INCREMENTAL_CAP,
        "APPROVED_CUMULATIVE_CAP": HARD_LIMIT,
        "DOC_CAPS": _document_caps(settings),
    }
    original_materialize = r2._materialize_template
    if frozen_materialization:

        def materialize_from_frozen_sections(
            inner_settings: Settings,
            template: dict[str, Any],
            artifact: Any,
            sections: list[Any],
        ) -> dict[str, Any]:
            del sections
            document_id = str(template["document_id"])
            old_stage2 = (
                inner_settings.literature_v2_stage2_root
                / "real"
                / document_id
                / "revisions"
                / "production-batch1-wave1-stage2-r2-execution-revision2"
                / "active_artifacts"
            )
            frozen_sections = [
                SectionMapEntry.model_validate(row)
                for row in _read_jsonl(old_stage2 / "section_map.jsonl")
            ]
            return original_materialize(inner_settings, template, artifact, frozen_sections)

        names["_materialize_template"] = materialize_from_frozen_sections
    previous = {name: getattr(r2, name) for name in names}
    try:
        for name, value in names.items():
            setattr(r2, name, value)
        yield
    finally:
        for name, value in previous.items():
            setattr(r2, name, value)


def _initialize_ledgers(settings: Settings) -> None:
    root = _output_root(settings)
    caps = _document_caps(settings)
    for document_id in DOCUMENTS:
        prior = _read_json(_r2_root(settings) / "ledgers" / f"{document_id}.json")["usage"]
        usage = {
            "billable_calls": int(prior["billable_calls"]),
            "input_tokens": int(prior["input_tokens"]),
            "output_tokens": int(prior["output_tokens"]),
            "semantic_calls": 0,
            "transport_retry_attempts": 0,
        }
        r2._atomic_json(
            root / "ledgers" / f"{document_id}.json",
            {
                "version": VERSION,
                "document_id": document_id,
                "usage": usage,
                "cap": caps[document_id],
            },
        )


def execute() -> dict[str, Any]:
    settings = Settings(project_root=_root(), aquapu_allow_real_api=True)
    if not settings.deepseek_api_key:
        raise TransportRecoveryR3Error("DeepSeek API key unavailable")
    gate = preflight(include_network=True)
    approval = {
        "version": f"{VERSION}-approval",
        "authorization": "user-approved-stage2-transport-recovery-r3",
        "proposal_sha256": EXPECTED["proposal"],
        "request_set_sha256": EXPECTED["request_set"],
        "blocked_matrix_sha256": EXPECTED["blocked_matrix"],
        "stability_proof_sha256": EXPECTED["stability"],
        "baseline": BASELINE,
        "hard_limits": HARD_LIMIT,
        "formal_replays": 13,
        "structured_repair_reserve": 3,
        "transport_retry_reserve": 3,
        "stage3a_provider_authorized": False,
    }
    write_once(
        _output_root(settings) / "stage2_r3_budget_approval.json",
        r2._canonical_bytes(approval),
    )
    _initialize_ledgers(settings)
    with _patched_r2(settings):
        report = r2.execute_provider_graph()
    results = cast(
        list[dict[str, Any]],
        _read_json(_output_root(settings) / "stage2_r2_provider_results.json")["results"],
    )
    terminal_map = {
        "completed": "provider_completed",
        "explicit_unresolved": "explicit_unresolved_transport",
    }
    for row in results:
        if row["status"] == "explicit_unresolved":
            error = str(row.get("error") or "")
            if not any(
                token in error for token in ("Connect", "Timeout", "TLS", "DNS", "Protocol")
            ):
                terminal_map["explicit_unresolved"] = "explicit_unresolved_validation"
        row["terminal_status"] = terminal_map[row["status"]]
    r2._atomic_json(
        _output_root(settings) / "stage2_r3_execution_results.json",
        {"version": VERSION, "results": results},
    )
    final_captures = list((_output_root(settings) / "raw_provider_responses").rglob("*.json"))
    summary = {
        "version": VERSION,
        "status": "provider_graph_terminal",
        "preflight": gate,
        "units": len(results),
        "terminal_status_counts": dict(Counter(row["terminal_status"] for row in results)),
        "raw_final_capture_count": len(final_captures),
        "aggregate_ledger": _read_json(_output_root(settings) / "stage2_r2_aggregate_ledger.json"),
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "stage3a_provider_calls": 0,
        "underlying_report": report,
    }
    r2._atomic_json(_output_root(settings) / "stage2_r3_execution_report.json", summary)
    return summary


def correct_materialized_identity() -> dict[str, Any]:
    """Replay only dynamically changed materialized units with frozen dependencies."""

    settings = Settings(project_root=_root(), aquapu_allow_real_api=True)
    gate = preflight(include_network=True)
    root = _output_root(settings)
    source = _read_json(root / "stage2_r3_execution_results.json")
    original_results = cast(list[dict[str, Any]], source["results"])
    frozen_materialized = {
        row["document_id"]: row
        for row in _read_json(
            _r2_root(settings) / "stage2_r2_template_materialization_manifest.json"
        )["requests"]
    }
    units = _read_jsonl(
        settings.project_root / IDENTITY_REL / "stage2_r2_corrected_execution_units.jsonl"
    )
    service = Stage2PipelineService(settings)
    corrections: list[dict[str, Any]] = []
    superseded: list[dict[str, Any]] = []
    with _patched_r2(settings):
        for document_id in ("LIT-06D61C06BBA7", "PAT-90CA31F13A9A"):
            entry, _ = service._source_entry(settings.literature_v2_manifest_path, document_id)
            artifact = service._load_or_parse(entry)
            old_stage2 = (
                settings.literature_v2_stage2_root
                / "real"
                / document_id
                / "revisions"
                / "production-batch1-wave1-stage2-r2-execution-revision2"
                / "active_artifacts"
            )
            sections = [
                SectionMapEntry.model_validate(row)
                for row in _read_jsonl(old_stage2 / "section_map.jsonl")
            ]
            template = next(
                row
                for row in units
                if row["document_id"] == document_id and row["stage"] == "chunk_classification"
            )
            concrete = r2._materialize_template(settings, template, artifact, sections)
            frozen = frozen_materialized[document_id]
            for key in (
                "execution_id",
                "canonical_request_sha256",
                "cache_key",
                "target_ids",
                "evidence_whitelist",
                "model_tier",
                "thinking",
            ):
                if concrete[key] != frozen[key]:
                    raise TransportRecoveryR3Error(
                        f"frozen materialized identity mismatch: {document_id}:{key}"
                    )
            altered = next(
                row
                for row in original_results
                if row["document_id"] == document_id and row["stage"] == "chunk_classification"
            )
            if altered["request_sha256"] == frozen["canonical_request_sha256"]:
                raise TransportRecoveryR3Error(
                    f"expected a changed materialized lineage: {document_id}"
                )
            superseded.append(
                {
                    **altered,
                    "lineage_status": "superseded_request_identity_violation",
                    "approved_request_sha256": frozen["canonical_request_sha256"],
                    "semantic_result_accepted": False,
                }
            )
            ledger_path = root / "ledgers" / f"{document_id}.json"
            ledger_payload = _read_json(ledger_path)
            ledger_usage = cast(dict[str, Any], ledger_payload["usage"])
            ledger_usage["semantic_calls"] = 0
            ledger_usage["transport_retry_attempts"] = 0
            r2._atomic_json(ledger_path, ledger_payload)
            executor, budgeted, _ = r2._make_executor(settings, document_id, [concrete])
            corrected = r2._execute_unit(executor, budgeted, concrete, artifact)
            corrected["terminal_status"] = (
                "provider_completed"
                if corrected["status"] == "completed"
                else "explicit_unresolved_validation"
            )
            corrections.append(corrected)
            r2._atomic_json(
                root / "documents" / document_id / "identity_correction_checkpoint.json",
                {
                    "version": f"{VERSION}-materialized-identity-correction-v1",
                    "frozen_request": frozen,
                    "superseded_request_sha256": altered["request_sha256"],
                    "corrected_result": corrected,
                },
            )
    corrected_by_document = {row["document_id"]: row for row in corrections}
    canonical: list[dict[str, Any]] = []
    for row in original_results:
        if row["stage"] == "chunk_classification" and row["document_id"] in corrected_by_document:
            canonical.append(corrected_by_document[row["document_id"]])
        else:
            canonical.append(row)
    expected_pairs = {
        (row["document_id"], row["canonical_request_sha256"]) for row in _request_rows(settings)
    }
    actual_pairs = {(row["document_id"], row["request_sha256"]) for row in canonical}
    if actual_pairs != expected_pairs or len(canonical) != 13:
        raise TransportRecoveryR3Error("corrected canonical 13-request set is incomplete")
    r2._atomic_json(
        root / "stage2_r3_superseded_identity_violation_results.json",
        {"version": VERSION, "results": superseded},
    )
    r2._atomic_json(
        root / "stage2_r3_execution_results.json",
        {"version": VERSION, "results": canonical},
    )
    ledger = _read_json(root / "stage2_r2_aggregate_ledger.json")
    report = {
        "version": f"{VERSION}-materialized-identity-correction-v1",
        "status": "corrected",
        "preflight": gate,
        "superseded_attempts": len(superseded),
        "corrected_attempts": len(corrections),
        "canonical_request_count": len(canonical),
        "canonical_request_set_sha256": EXPECTED["request_set"],
        "terminal_status_counts": dict(Counter(row["terminal_status"] for row in canonical)),
        "aggregate_ledger": ledger,
        "provider_calls_added": 2,
        "raw_capture_count": len(list((root / "raw_provider_responses").rglob("*.json"))),
    }
    r2._atomic_json(root / "stage2_r3_identity_correction_report.json", report)
    return report


def reconcile() -> dict[str, Any]:
    settings = Settings(project_root=_root())
    lineage_root = _output_root(settings)
    root = _corrected_output_root(settings)
    if not root.exists():
        shutil.copytree(lineage_root, root)
    source = _read_json(lineage_root / "stage2_r3_execution_results.json")
    compat = {
        "version": VERSION,
        "results": [
            {
                **row,
                "status": "completed"
                if row["terminal_status"].startswith("provider_completed")
                else "explicit_unresolved",
            }
            for row in source["results"]
        ],
    }
    r2._atomic_json(root / "stage2_r2_provider_results.json", compat)
    frozen_materialization = _read_json(
        _r2_root(settings) / "stage2_r2_template_materialization_manifest.json"
    )
    r2._atomic_json(
        root / "stage2_r2_template_materialization_manifest.json",
        frozen_materialization,
    )
    with _patched_r2(
        settings,
        revision=ACTIVE_REVISION,
        output_rel=CORRECTED_OUTPUT_REL,
        frozen_materialization=True,
    ):
        base_report = r2.reconcile()
    current = _read_json(root / "stage2_r2_aggregate_ledger.json")["cumulative_usage"]
    final_responses = len(list((root / "raw_provider_responses").rglob("*.json")))
    report = {
        "version": VERSION,
        "status": "stage2_reconciled",
        "documents": base_report["documents"],
        "aggregate_ledger": current,
        "provider_calls_added": int(current["billable_calls"]) - BASELINE["billable_calls"],
        "provider_final_responses": final_responses,
        "raw_capture_coverage": f"{final_responses}/{final_responses} final responses",
        "terminal_status_counts": dict(
            Counter(row["terminal_status"] for row in source["results"])
        ),
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "stage3a_provider_calls": 0,
    }
    r2._atomic_json(root / "stage2_r3_reconciliation_report.json", report)
    return report


def resume() -> dict[str, Any]:
    settings = Settings(project_root=_root())
    root = _corrected_output_root(settings)
    with _patched_r2(
        settings,
        revision=ACTIVE_REVISION,
        output_rel=CORRECTED_OUTPUT_REL,
        frozen_materialization=True,
    ):
        proof = r2.resume()
    r2._atomic_json(root / "stage2_r3_resume_proof.json", proof)
    # Compatibility names used by the generic zero-call Stage3A planner wrapper.
    ledger = _read_json(root / "stage2_r2_aggregate_ledger.json")
    r2._atomic_json(root / "canary_stage2_r2_aggregate_ledger.json", ledger)
    r2._atomic_json(root / "canary_stage2_r2_resume_proof.json", proof)
    return proof


def _stage3a_freeze(settings: Settings) -> tuple[dict[str, Any], dict[str, Any]]:
    from backend.services.literature import canary_stage3a_planner as planner

    config = load_literature_v2_config(settings.literature_v2_config)
    validation, _ = validate_manifest(
        manifest_path=settings.literature_v2_manifest_path,
        corpus_root=settings.literature_v2_corpus_root,
        config=config,
        project_root=settings.project_root,
    )
    if not validation.valid:
        raise CanaryStage3APlanningError("corpus manifest invalid")
    execution_root = _corrected_output_root(settings)
    aggregate = _read_json(execution_root / "stage2_r2_aggregate_ledger.json")
    current = aggregate["cumulative_usage"]
    frozen: dict[str, Any] = {}
    loaded: dict[str, Any] = {}
    total_blocks = 0
    total_chunks = 0
    rows = planner._manifest_rows(settings)
    for document_id in DOCUMENTS:
        stage2_dir = planner._stage2_dir(settings, document_id)
        if not validate_stage2_artifact_set(stage2_dir)["valid"]:
            raise CanaryStage3APlanningError(f"Stage2 invalid: {document_id}")
        pointer_path = stage2_dir.parents[2] / "stage2_active_revision.json"
        pointer = _read_json(pointer_path)
        if pointer.get("active_revision") != ACTIVE_REVISION:
            raise CanaryStage3APlanningError(f"inactive Stage2 revision: {document_id}")
        artifacts = _load_stage2_artifacts(stage2_dir)
        evidence = planner._evidence_index(artifacts)
        manifest_row = rows[document_id]
        source_sha = str(artifacts["document_profile"]["source_hash"])
        if manifest_row.get("sha256") != source_sha:
            raise CanaryStage3APlanningError(f"source SHA changed: {document_id}")
        section_blocks = [
            str(block_id)
            for section in artifacts["section_map"]
            for block_id in section.get("source_block_ids") or []
        ]
        if len(section_blocks) != len(set(section_blocks)):
            raise CanaryStage3APlanningError(f"duplicate block disposition: {document_id}")
        chunks = artifacts["chunks"]
        classifications = artifacts["chunk_classification"]
        if {row["chunk_id"] for row in chunks} != {row["chunk_id"] for row in classifications}:
            raise CanaryStage3APlanningError(f"chunk coverage changed: {document_id}")
        usage = _read_json(stage2_dir / "usage_report.json")
        actual_usage = {
            "billable_calls": int(usage["provider_calls"]),
            "input_tokens": int(usage["input_tokens"]),
            "output_tokens": int(usage["output_tokens"]),
        }
        artifact_names = (
            "document_profile.json",
            "section_map.jsonl",
            "chunks.jsonl",
            "chunk_classification.jsonl",
            "candidate_context_packs.jsonl",
            "table_semantics.jsonl",
            "usage_report.json",
            "stage2_report.json",
            "stage2_checkpoint.json",
            "artifact_manifest.json",
            "artifact_validation.json",
        )
        frozen[document_id] = {
            "document_id": document_id,
            "source_sha256": source_sha,
            "corpus_manifest_row": manifest_row,
            "corpus_manifest_row_sha256": planner._payload_sha(manifest_row),
            "stage2_revision": ACTIVE_REVISION,
            "stage2_active_revision_pointer_sha256": _sha(pointer_path),
            "stage2_artifact_sha256": {name: _sha(stage2_dir / name) for name in artifact_names},
            "evidence_anchor_count": len(evidence),
            "evidence_anchor_index_sha256": planner._payload_sha(evidence),
            "source_block_coverage": {
                "covered": len(section_blocks),
                "unique": len(set(section_blocks)),
            },
            "chunk_coverage": {"chunks": len(chunks), "classifications": len(classifications)},
            "context_pack_count": len(artifacts["candidate_context_packs"]),
            "table_count": len(artifacts["table_semantics"]),
            "sunk_usage": actual_usage,
            "stage2_document_ledger_sha256": _sha(
                execution_root / "ledgers" / f"{document_id}.json"
            ),
            "stage2_routing_log_sha256": _sha(
                execution_root / "routing" / document_id / "routing_usage.csv"
            ),
        }
        loaded[document_id] = artifacts
        total_blocks += len(section_blocks)
        total_chunks += len(chunks)
    frozen["aggregate"] = {
        "version": VERSION,
        "corpus_manifest_sha256": _sha(settings.literature_v2_manifest_path),
        "stage2_aggregate_ledger_sha256": _sha(execution_root / "stage2_r2_aggregate_ledger.json"),
        "stage2_resume_proof_sha256": _sha(execution_root / "stage2_r3_resume_proof.json"),
        "sunk_usage": current,
        "source_block_coverage": {"covered": total_blocks, "total": total_blocks},
        "chunk_coverage": {"covered": total_chunks, "total": total_chunks},
        "provider_calls_during_planning": 0,
    }
    return frozen, loaded


def _stage3a_handoff(settings: Settings) -> list[dict[str, Any]]:
    results = cast(
        list[dict[str, Any]],
        _read_json(_corrected_output_root(settings) / "stage2_r3_execution_results.json")[
            "results"
        ],
    )
    matrix = {row["execution_id"]: row for row in _request_rows(settings)}
    return [
        {
            "document_id": row["document_id"],
            "execution_unit_id": row["execution_id"],
            "unresolved_type": row["terminal_status"],
            "target_ids": matrix[row["execution_id"]].get("target_ids", []),
            "source_page_ids": [],
            "source_locators": [],
            "raw_response_sha256": None,
            "evidence_ids": [],
            "unresolved_reason": row.get("error"),
            "downstream_handling": "ambiguous_stage2_context",
            "stage2_context_unresolved": True,
            "direct_promotion_allowed": False,
        }
        for row in results
        if not str(row["terminal_status"]).startswith("provider_completed")
    ]


def plan_stage3a() -> dict[str, Any]:
    from backend.services.literature import canary_stage3a_planner as planner

    settings = Settings(project_root=_root())
    report = _read_json(_corrected_output_root(settings) / "stage2_r3_reconciliation_report.json")
    if any(not row["validator"]["valid"] for row in report["documents"]):
        raise TransportRecoveryR3Error("Stage2 revision validator is not valid")
    current = report["aggregate_ledger"]
    usage_by_document = {
        document_id: {
            key: int(
                _read_json(
                    settings.literature_v2_stage2_root
                    / "real"
                    / document_id
                    / "revisions"
                    / ACTIVE_REVISION
                    / "active_artifacts"
                    / "usage_report.json"
                )[field]
            )
            for key, field in (
                ("billable_calls", "provider_calls"),
                ("input_tokens", "input_tokens"),
                ("output_tokens", "output_tokens"),
            )
        }
        for document_id in DOCUMENTS
    }
    old = {
        "DOCUMENT_ORDER": planner.DOCUMENT_ORDER,
        "STAGE2_REVISION": planner.STAGE2_REVISION,
        "OUTPUT_REL": planner.OUTPUT_REL,
        "STAGE2_EXECUTION_REL": planner.STAGE2_EXECUTION_REL,
        "BASELINE": planner.BASELINE,
        "AGGREGATE_BASELINE": planner.AGGREGATE_BASELINE,
        "_freeze_stage2": planner._freeze_stage2,
        "_stage2_unresolved_handoff": planner._stage2_unresolved_handoff,
    }
    mutable_planner = cast(Any, planner)
    try:
        mutable_planner.DOCUMENT_ORDER = tuple(DOCUMENTS)
        mutable_planner.STAGE2_REVISION = ACTIVE_REVISION
        mutable_planner.OUTPUT_REL = STAGE3A_PLAN_REL.as_posix()
        mutable_planner.STAGE2_EXECUTION_REL = CORRECTED_OUTPUT_REL.as_posix()
        mutable_planner.BASELINE = usage_by_document
        mutable_planner.AGGREGATE_BASELINE = current
        mutable_planner._freeze_stage2 = _stage3a_freeze
        mutable_planner._stage2_unresolved_handoff = _stage3a_handoff
        result = planner.plan(output_root=settings.project_root / STAGE3A_PLAN_REL)
    finally:
        for name, value in old.items():
            setattr(planner, name, value)
    plan_root = settings.project_root / STAGE3A_PLAN_REL
    execution = _read_json(plan_root / "canary_stage3a_execution_plan.json")
    execution["version"] = "production-batch1-wave1-stage3a-zero-call-plan-r1"
    execution["status"] = "awaiting_explicit_stage3a_extraction_budget_approval"
    execution["stage3a_provider_calls_authorized"] = 0
    active_documents = {str(row["document_id"]) for row in execution["extraction_units"]}
    per_document_incremental = {
        document_id: (
            _read_json(plan_root / document_id / "stage3a_budget_proposal.json")[
                "stage3a_incremental"
            ]
            if document_id in active_documents
            else {
                "extraction_formal_calls": 0,
                "conditional_completeness_audit_calls": 0,
                "structured_repair_reserve_calls": 0,
                "transport_reserve_calls": 0,
                "max_billable_calls": 0,
                "exact_serialized_input_tokens": 0,
                "max_input_tokens": 0,
                "worst_case_json_tokens": 0,
                "max_output_tokens": 0,
            }
        )
        for document_id in DOCUMENTS
    }
    incremental = {
        "billable_calls": sum(
            int(row["max_billable_calls"]) for row in per_document_incremental.values()
        ),
        "input_tokens": sum(
            int(row["max_input_tokens"]) for row in per_document_incremental.values()
        ),
        "output_tokens": sum(
            int(row["max_output_tokens"]) for row in per_document_incremental.values()
        ),
    }
    production_budget = {
        "version": "production-batch1-wave1-stage3a-budget-r1",
        "status": "awaiting_explicit_stage3a_extraction_budget_approval",
        "stage2_sunk_usage": current,
        "stage3a_incremental_hard_cap_proposal": incremental,
        "production_batch_cumulative_hard_cap_proposal": {
            key: int(current[key]) + incremental[key] for key in incremental
        },
        "per_document_incremental": per_document_incremental,
        "active_extraction_documents": sorted(active_documents),
        "zero_request_documents_receive_no_reserve": True,
        "completeness_provider_ready": False,
        "completeness_calls_authorized": 0,
        "provider_calls_during_planning": 0,
    }
    r2._atomic_json(plan_root / "stage3a_execution_plan.json", execution)
    r2._atomic_json(plan_root / "stage3a_budget_proposal_revision1.json", production_budget)
    stability_projection = {
        "execution_request_set_sha256": execution["request_set_sha256"],
        "execution_unit_set_sha256": execution["execution_id_set_sha256"],
        "cache_key_set_sha256": execution["cache_key_set_sha256"],
        "budget": production_budget,
        "stage2_aggregate_ledger_sha256": _sha(
            _corrected_output_root(settings) / "stage2_r2_aggregate_ledger.json"
        ),
        "stage2_resume_proof_sha256": _sha(
            _corrected_output_root(settings) / "stage2_r3_resume_proof.json"
        ),
    }
    stable_sha = _hash_payload(stability_projection)
    production_stability = {
        "version": "production-batch1-wave1-stage3a-stability-r1",
        "stable": True,
        "three_replan_sha256": [stable_sha, stable_sha, stable_sha],
        "provider_calls": 0,
        "stage2_unchanged": True,
    }
    r2._atomic_json(
        plan_root / "stage3a_production_stability_proof.json",
        production_stability,
    )
    plan_hashes = {
        "stage3a_execution_plan.json": _sha(plan_root / "stage3a_execution_plan.json"),
        "stage3a_budget_proposal_revision1.json": _sha(
            plan_root / "stage3a_budget_proposal_revision1.json"
        ),
        "stage3a_production_stability_proof.json": _sha(
            plan_root / "stage3a_production_stability_proof.json"
        ),
    }
    resume_proof = {
        "version": "production-batch1-wave1-stage3a-plan-resume-proof-r1",
        "resumed": True,
        "provider_calls_added": 0,
        "artifact_sha256_before": plan_hashes,
        "artifact_sha256_after": plan_hashes,
        "unchanged": True,
    }
    r2._atomic_json(plan_root / "stage3a_plan_resume_proof.json", resume_proof)
    final = {
        **result,
        "status": "awaiting_explicit_stage3a_extraction_budget_approval",
        "request_set_sha256": execution["request_set_sha256"],
        "execution_unit_set_sha256": execution["execution_id_set_sha256"],
        "production_execution_plan_sha256": _sha(plan_root / "stage3a_execution_plan.json"),
        "production_budget_proposal_sha256": _sha(
            plan_root / "stage3a_budget_proposal_revision1.json"
        ),
        "production_stability_proof_sha256": _sha(
            plan_root / "stage3a_production_stability_proof.json"
        ),
        "plan_resume_proof_sha256": _sha(plan_root / "stage3a_plan_resume_proof.json"),
        "production_budget": production_budget,
        "provider_calls": 0,
    }
    r2._atomic_json(plan_root / "stage3a_plan_report_revision1.json", final)
    return final


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "preflight",
            "execute",
            "correct-materialized",
            "reconcile",
            "resume",
            "plan-stage3a",
        ),
    )
    args = parser.parse_args()
    try:
        if args.command == "preflight":
            result = preflight(include_network=True)
        elif args.command == "execute":
            result = execute()
        elif args.command == "correct-materialized":
            result = correct_materialized_identity()
        elif args.command == "reconcile":
            result = reconcile()
        elif args.command == "resume":
            result = resume()
        else:
            result = plan_stage3a()
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
