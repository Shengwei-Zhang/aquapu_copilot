"""Zero-provider Stage 3C closure for the active LIT-839AB8306AF0 revision."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.literature_stage3c import (
    Stage3CArtifactMetadata,
    Stage3CReport,
    Stage3CUsageReport,
)
from backend.domain.literature_v2 import ArtifactExecutionProvenance
from backend.domain.unified_extraction_schemas import (
    canonical_document_package_payload,
    document_package_from_canonical_payload,
)
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature.stage3b_pipeline import validate_stage3b_artifact_set
from backend.services.literature.stage3c_pipeline import (
    STAGE3C_PROMPT_VERSIONS,
    validate_stage3c_artifact_set,
)

DOCUMENT_ID = "LIT-839AB8306AF0"
STAGE3B_REVISION = "production-batch1-wave1-lit839-stage3b-deterministic-r1"
REVISION = "production-batch1-wave1-lit839-stage3c-deterministic-r1"
VERSION = REVISION
BASELINE = {
    "billable_calls": 291,
    "input_tokens": 3_081_834,
    "output_tokens": 576_312,
}


class LIT839Stage3CError(RuntimeError):
    """The deterministic closure cannot be proven safe."""


def _bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_once(path: Path, value: Any) -> str:
    content = _bytes(value)
    if path.exists() and path.read_bytes() != content:
        raise LIT839Stage3CError(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _write_jsonl_once(path: Path, rows: list[dict[str, Any]]) -> str:
    content = b"".join(_bytes(row) for row in rows)
    if path.exists() and path.read_bytes() != content:
        raise LIT839Stage3CError(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise LIT839Stage3CError(f"expected object: {path}")
    return cast(dict[str, Any], payload)


def _tree_hash(root: Path, *, exclude: set[str] | None = None) -> str:
    excluded = exclude or set()
    return canonical_request_payload_hash(
        [
            {"path": str(path.relative_to(root)), "sha256": _sha(path)}
            for path in sorted(root.rglob("*"))
            if path.is_file() and path.name not in excluded | {"run.lock"}
        ]
    )


def _paths(settings: Settings) -> dict[str, Path]:
    stage3b_root = settings.literature_v2_stage3b_root / "real" / DOCUMENT_ID
    stage3c_root = settings.literature_v2_stage3c_root / "real" / DOCUMENT_ID
    execution = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness"
        / "production_batch1_wave1_post_combined_execution_r1"
    )
    return {
        "stage3b_root": stage3b_root,
        "stage3b": stage3b_root
        / "revisions"
        / STAGE3B_REVISION
        / "active_artifacts",
        "stage3b_pointer": stage3b_root / "revisions/stage3b_active_revision.json",
        "stage3c_root": stage3c_root,
        "output": stage3c_root / "revisions" / REVISION / "active_artifacts",
        "pointer": stage3c_root / "stage3c_active_revision.json",
        "ledger": execution / "cumulative_ledger.json",
        "routing": execution / "routing/routing_usage.csv",
    }


def _freeze(paths: dict[str, Path]) -> tuple[Any, dict[str, Any]]:
    stage3b = paths["stage3b"]
    validation = validate_stage3b_artifact_set(stage3b)
    if not validation.get("valid"):
        raise LIT839Stage3CError(f"Stage3B invalid: {validation.get('issues')}")
    pointer = _json(paths["stage3b_pointer"])
    if pointer.get("active_revision") != STAGE3B_REVISION:
        raise LIT839Stage3CError("Stage3B active revision changed")
    ledger = _json(paths["ledger"])
    if ledger.get("cumulative") != BASELINE:
        raise LIT839Stage3CError(f"ledger changed: {ledger.get('cumulative')}")
    if not paths["routing"].is_file():
        raise LIT839Stage3CError("routing log missing")
    locks = sorted(str(path) for path in paths["stage3b_root"].rglob("run.lock"))
    if locks:
        raise LIT839Stage3CError(f"active run locks: {locks}")

    package_path = stage3b / "resolved_document_package.json"
    package = document_package_from_canonical_payload(
        json.loads(package_path.read_text(encoding="utf-8"))
    )
    counts = {
        "samples": len(package.samples),
        "experiment_series": len(package.experiment_series),
        "formulation_facts": len(package.formulation_facts),
        "procedure_steps": sum(len(item.steps) for item in package.procedures),
        "test_methods": len(package.test_methods),
        "measurements": len(package.measurements),
        "derived_features": len(package.derived_features),
    }
    expected = {
        "samples": 5,
        "experiment_series": 0,
        "formulation_facts": 0,
        "procedure_steps": 0,
        "test_methods": 5,
        "measurements": 0,
        "derived_features": 0,
    }
    if counts != expected:
        raise LIT839Stage3CError(f"formal counts changed: {counts}")
    manifest = {
        "version": f"{VERSION}-input-freeze-v1",
        "document_id": DOCUMENT_ID,
        "active_stage3b_revision": STAGE3B_REVISION,
        "stage3b_pointer_sha256": _sha(paths["stage3b_pointer"]),
        "stage3b_package_sha256": _sha(package_path),
        "stage3b_report_sha256": _sha(stage3b / "stage3b_report.json"),
        "stage3b_checkpoint_sha256": _sha(stage3b / "stage3b_checkpoint.json"),
        "ledger_sha256": _sha(paths["ledger"]),
        "routing_sha256": _sha(paths["routing"]),
        "ledger": BASELINE,
        "formal_counts": counts,
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
        "run_locks": [],
    }
    manifest["input_freeze_sha256"] = canonical_request_payload_hash(manifest)
    return package, manifest


def _base_outputs(
    settings: Settings, output: Path, package: Any, frozen: dict[str, Any]
) -> dict[str, Any]:
    stage3b_report = _json(paths := _paths(settings)["stage3b"] / "stage3b_report.json")
    metadata = Stage3CArtifactMetadata(
        document_id=DOCUMENT_ID,
        source_hash=str(stage3b_report["source_hash"]),
        stage3b_artifact_version=str(stage3b_report["artifact_version"]),
        prompt_versions=STAGE3C_PROMPT_VERSIONS,
        routing_policy_version=load_routing_policy(settings).version,
        provider_provenance=ArtifactExecutionProvenance.LOCAL_DETERMINISTIC,
        patent_inheritance_status="not_applicable",
    )
    del paths
    canonical_package = canonical_document_package_payload(package)
    canonical_package["derived_features"] = []
    usage = Stage3CUsageReport(**metadata.model_dump())
    report = Stage3CReport(
        **metadata.model_dump(),
        status="normalized",
        measurement_count_before_dedupe=0,
        measurement_count_after_dedupe=0,
        plus_minus_pairs_merged=0,
        slash_dispositions={},
        normalization_counts={
            "records": 0,
            "identity": 0,
            "normalized": 0,
            "not_normalizable": 0,
        },
        derived_feature_counts={"total": 0, "computed": 0, "not_computable": 0},
        not_computable_counts={},
        formal_counts={
            "samples": 5,
            "formulation_facts": 0,
            "procedure_steps": 0,
            "test_methods": 5,
            "measurements": 0,
            "derived_features": 0,
        },
        journal_relation_path_validated=True,
        warnings=[
            "No evidence-complete formal Measurement is available for normalization.",
            "No formula/procedure input set supports a formal DerivedFeature.",
        ],
        errors=[],
    )
    _write_jsonl_once(output / "measurement_uncertainty_audit.jsonl", [])
    _write_jsonl_once(output / "slash_expression_disposition.jsonl", [])
    _write_jsonl_once(output / "normalization_records.jsonl", [])
    _write_jsonl_once(output / "derived_features.jsonl", [])
    _write_jsonl_once(
        output / "derived_feature_assessment.jsonl",
        [
            {
                "assessment_id": "DFA-LIT-839AB8306AF0",
                "document_id": DOCUMENT_ID,
                "sample_id": None,
                "status": "not_applicable",
                "reason_codes": [
                    "missing_measurement",
                    "insufficient_formulation_inputs",
                    "missing_ordered_procedure",
                ],
                "input_ids": [],
                "formula": None,
                "evidence_ids": [],
                "template_generated": False,
            }
        ],
    )
    _write_once(
        output / "derived_feature_trace_audit.json",
        {
            "computed": 0,
            "not_computable": 0,
            "not_applicable": 1,
            "stale_trace_count": 0,
            "template_generated_count": 0,
            "all_computed_traces_complete": True,
        },
    )
    _write_once(output / "normalized_document_package.json", canonical_package)
    _write_once(output / "usage_report.json", usage.model_dump(mode="json"))
    _write_once(output / "stage3c_report.json", report.model_dump(mode="json"))
    _write_once(output / "stage3c_input_snapshot_manifest.json", frozen)
    _write_once(
        output / "scale_readiness_report.json",
        {
            "version": f"{VERSION}-scale-readiness-v1",
            "document_id": DOCUMENT_ID,
            "formal_counts": report.formal_counts,
            "measurement_candidates": 24,
            "formal_measurements": 0,
            "measurement_recovery_rate": 0.0,
            "quarantined_measurements": 24,
            "unresolved_relation_groups": 5,
            "computed_derived_features": 0,
            "quantitative_extraction_ready": False,
            "human_review_required": True,
            "recommended_next_action": (
                "review table-cell evidence and Measurement Sample/TestMethod linkage"
            ),
        },
    )
    return report.model_dump(mode="json")


def run(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    paths = _paths(settings)
    package, frozen = _freeze(paths)
    output = paths["output"]
    output.mkdir(parents=True, exist_ok=True)
    if resume_only:
        checkpoint = _json(output / "stage3c_checkpoint.json")
        before = _tree_hash(output, exclude={"resume_proof.json"})
        if not checkpoint.get("completed"):
            raise LIT839Stage3CError("Stage3C checkpoint is not complete")
        validation = validate_stage3c_artifact_set(output)
        if not validation.get("valid"):
            raise LIT839Stage3CError(f"Stage3C invalid on resume: {validation}")
        after = _tree_hash(output, exclude={"resume_proof.json"})
        proof = {
            "version": f"{VERSION}-resume-proof-v1",
            "document_id": DOCUMENT_ID,
            "resumed": True,
            "provider_calls_added": 0,
            "ledger_unchanged": _json(paths["ledger"]).get("cumulative") == BASELINE,
            "stage3b_unchanged": (
                _sha(paths["stage3b"] / "resolved_document_package.json")
                == frozen["stage3b_package_sha256"]
            ),
            "artifact_sha_before": before,
            "artifact_sha_after": after,
            "artifact_hashes_unchanged": before == after,
        }
        _write_once(output / "resume_proof.json", proof)
        return proof

    report = _base_outputs(settings, output, package, frozen)
    tracked = {
        path.name: {"sha256": _sha(path), "size_bytes": path.stat().st_size}
        for path in sorted(output.iterdir())
        if path.is_file()
        and path.name
        not in {
            "artifact_manifest.json",
            "artifact_validation.json",
            "resume_proof.json",
            "stage3c_checkpoint.json",
        }
    }
    checkpoint = {
        "version": f"{VERSION}-checkpoint-v1",
        "document_id": DOCUMENT_ID,
        "completed": True,
        "fingerprint": canonical_request_payload_hash(
            {
                "version": VERSION,
                "input_freeze_sha256": frozen["input_freeze_sha256"],
                "artifacts": tracked,
            }
        ),
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "artifacts": tracked,
        "ledger": BASELINE,
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
    }
    _write_once(output / "stage3c_checkpoint.json", checkpoint)
    _write_once(
        output / "artifact_manifest.json",
        {
            "version": f"{VERSION}-artifact-manifest-v1",
            "document_id": DOCUMENT_ID,
            "revision": REVISION,
            "files": {
                path.name: _sha(path)
                for path in sorted(output.iterdir())
                if path.is_file() and path.name != "artifact_manifest.json"
            },
        },
    )
    validation = validate_stage3c_artifact_set(output)
    _write_once(output / "artifact_validation.json", validation)
    if not validation.get("valid"):
        raise LIT839Stage3CError(f"Stage3C validation failed: {validation}")
    pointer = {
        "version": "stage3c-active-revision-pointer-v1",
        "document_id": DOCUMENT_ID,
        "status": "active",
        "active_revision": REVISION,
        "relative_path": f"revisions/{REVISION}/active_artifacts",
        "stage3c_report_sha256": _sha(output / "stage3c_report.json"),
        "stage3c_checkpoint_sha256": _sha(output / "stage3c_checkpoint.json"),
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "legacy_root_status": "inactive_stale",
    }
    _write_once(paths["pointer"], pointer)
    return {
        "status": "valid",
        "provider_calls_added": 0,
        "output_dir": str(output),
        "report": report,
        "validation": validation,
        "pointer_sha256": _sha(paths["pointer"]),
        "checkpoint_sha256": _sha(output / "stage3c_checkpoint.json"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(resume_only=args.resume_only), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
