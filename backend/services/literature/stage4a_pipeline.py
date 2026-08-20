"""Stage 4A orchestration: export / validate / import review workbooks."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from backend.core.config import Settings
from backend.domain.literature_stage3c import (
    LITERATURE_V2_STAGE3C_ARTIFACT_VERSION,
    LITERATURE_V2_STAGE3C_SCHEMA_VERSION,
)
from backend.domain.literature_stage4a import (
    LITERATURE_REVIEW_DECISIONS_VERSION,
    LITERATURE_REVIEW_WORKBOOK_VERSION,
    LITERATURE_V2_CALCULATION_VERSION,
    LITERATURE_V2_STAGE4A_ARTIFACT_VERSION,
    LITERATURE_V2_STAGE4A_SCHEMA_VERSION,
    Stage4AReport,
)
from backend.domain.literature_v2 import (
    LITERATURE_V2_ARTIFACT_CONTRACT_VERSION,
    LITERATURE_V2_LOCATOR_VERSION,
    LITERATURE_V2_NORMALIZATION_VERSION,
)
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION
from backend.domain.unified_extraction_schemas import (
    canonical_document_package_payload,
    document_package_from_canonical_payload,
)
from backend.services.artifact_io import (
    atomic_write_json as _write_json,
)
from backend.services.artifact_io import (
    atomic_write_jsonl as _write_jsonl,
)
from backend.services.artifact_io import (
    sha256_file as _sha256_file,
)
from backend.services.literature.stage3c_pipeline import validate_stage3c_artifact_set
from backend.services.literature.stage4a_import import (
    build_reviewed_package,
    validate_review_decisions,
)
from backend.services.literature.stage4a_missing import (
    apply_missing_fact_candidates,
    read_and_validate_missing_facts,
)
from backend.services.literature.stage4a_rows import load_jsonl, procedure_steps
from backend.services.literature.stage4a_workbook import (
    build_workbook_payload,
    read_manifest,
    sheet_row_counts,
    validate_workbook_structure,
    write_review_workbook,
)


class Stage4ABlockedError(RuntimeError):
    """Raised when Stage 4A cannot proceed safely."""


def validate_stage4a_artifact_set(output_dir: Path) -> dict[str, Any]:
    required = [
        "review_workbook.xlsx",
        "stage4a_report.json",
        "export_manifest.json",
    ]
    issues: list[str] = []
    for name in required:
        if not (output_dir / name).is_file():
            issues.append(f"missing:{name}")
    report_path = output_dir / "stage4a_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("workbook_profile") == "patent-stage4a-review-v1":
            from backend.services.literature.patent_stage4a_workbook import (
                validate_patent_stage4a,
            )

            return validate_patent_stage4a(output_dir)
        if report.get("schema_version") != LITERATURE_V2_STAGE4A_SCHEMA_VERSION:
            issues.append("schema_version_mismatch")
        if report.get("artifact_version") != LITERATURE_V2_STAGE4A_ARTIFACT_VERSION:
            issues.append("artifact_version_mismatch")
        if int(report.get("provider_calls", -1)) != 0:
            issues.append("provider_calls_nonzero")
    workbook = output_dir / "review_workbook.xlsx"
    if workbook.is_file():
        issues.extend(validate_workbook_structure(workbook))
    return {
        "valid": not issues,
        "status": "valid" if not issues else "corrupt",
        "issues": issues,
    }


class Stage4APipelineService:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        on_progress: Callable[[float, str, int, int, str], None] | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self._on_progress = on_progress

    def _report_progress(
        self,
        percent: float,
        phase: str,
        completed: int,
        total: int,
        unit: str,
    ) -> None:
        if self._on_progress is not None:
            self._on_progress(percent, phase, completed, total, unit)

    def stage3c_dir(self, document_id: str, mode: str) -> Path:
        return self.settings.literature_v2_stage3c_root / mode / document_id

    def stage3b_dir(self, document_id: str, mode: str) -> Path:
        return self.settings.literature_v2_stage3b_root / mode / document_id

    def output_dir(self, document_id: str, mode: str) -> Path:
        return self.settings.literature_v2_stage4a_root / mode / document_id

    def _load_stage3c(
        self,
        document_id: str,
        mode: str,
        *,
        stage3c_dir: Path | None = None,
    ) -> tuple[Path, dict[str, Any], dict[str, Any], Any]:
        root = stage3c_dir or self.stage3c_dir(document_id, mode)
        validation = validate_stage3c_artifact_set(root)
        if not validation["valid"]:
            raise Stage4ABlockedError(
                f"Stage 3C artifacts invalid: {validation['issues']}"
            )
        report = json.loads((root / "stage3c_report.json").read_text(encoding="utf-8"))
        for key, expected in {
            "schema_version": LITERATURE_V2_STAGE3C_SCHEMA_VERSION,
            "artifact_version": LITERATURE_V2_STAGE3C_ARTIFACT_VERSION,
            "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
            "locator_version": LITERATURE_V2_LOCATOR_VERSION,
        }.items():
            if report.get(key) != expected:
                raise Stage4ABlockedError(f"Stage 3C {key} mismatch: {report.get(key)}")
        if not report.get("source_hash"):
            raise Stage4ABlockedError("Stage 3C source_hash missing")
        package_payload = json.loads(
            (root / "normalized_document_package.json").read_text(encoding="utf-8")
        )
        package = document_package_from_canonical_payload(package_payload)
        if package.document.document_id != document_id:
            raise Stage4ABlockedError("document_id mismatch in Stage 3C package")
        if package.document.sha256 != report["source_hash"]:
            raise Stage4ABlockedError("package sha256 does not match Stage 3C source_hash")
        return root, report, package_payload, package

    def _unresolved_resolutions(self, document_id: str, mode: str) -> list[dict[str, Any]]:
        path = self.stage3b_dir(document_id, mode) / "candidate_resolution.jsonl"
        return [
            row
            for row in load_jsonl(path)
            if row.get("status") == "unresolved"
            and str(row.get("disposition") or "") == "map_existing_process_field"
        ]

    def export(
        self,
        *,
        document_id: str,
        mode: Literal["mock-local", "real"] = "real",
        output: Path | None = None,
        stage3c_dir: Path | None = None,
    ) -> Stage4AReport:
        root, report, _payload, package = self._load_stage3c(
            document_id, mode, stage3c_dir=stage3c_dir
        )
        self._report_progress(15.0, "Loading normalized formal package", 1, 5, "steps")
        out_dir = self.output_dir(document_id, mode)
        out_dir.mkdir(parents=True, exist_ok=True)
        workbook_path = output or (out_dir / "review_workbook.xlsx")

        slash = load_jsonl(root / "slash_expression_disposition.jsonl")
        unresolved = self._unresolved_resolutions(document_id, mode)
        self._report_progress(30.0, "Collecting review scope", 2, 5, "steps")

        sheets, manifest, _hashes = build_workbook_payload(
            package,
            stage3c_dir=root,
            slash_dispositions=slash,
            unresolved_resolutions=unresolved,
            stage3c_report=report,
            corpus_root=self.settings.literature_v2_corpus_root,
        )
        self._report_progress(58.0, "Building workbook sheets", 3, 5, "steps")
        final_manifest = write_review_workbook(workbook_path, sheets, manifest)
        self._report_progress(82.0, "Writing review workbook", 4, 5, "steps")
        _write_json(out_dir / "export_manifest.json", final_manifest.model_dump(mode="json"))

        stage4a_report = Stage4AReport(
            document_id=document_id,
            status="exported",
            source_hash=final_manifest.source_hash,
            stage3c_package_hash=_sha256_file(root / "normalized_document_package.json"),
            workbook_path=workbook_path.as_posix(),
            workbook_content_fingerprint=final_manifest.workbook_content_fingerprint,
            sheet_row_counts={
                name: len(rows) for name, rows in sheets.items()
            },
            summary_counts=final_manifest.summary_counts,
            provider_calls=0,
            database_writes=0,
            patent_inheritance_status=final_manifest.patent_inheritance_status,
            stage4b_recommended=False,
        )
        _write_json(out_dir / "stage4a_report.json", stage4a_report.model_dump(mode="json"))
        self._report_progress(96.0, "Validating workbook lineage", 5, 5, "steps")
        return stage4a_report

    def validate(
        self,
        *,
        document_id: str,
        workbook: Path,
        mode: Literal["mock-local", "real"] = "real",
        stage3c_dir: Path | None = None,
    ) -> dict[str, Any]:
        root, report, _payload, package = self._load_stage3c(
            document_id, mode, stage3c_dir=stage3c_dir
        )
        structure_issues = validate_workbook_structure(workbook)
        artifact_hashes = {
            path.name: _sha256_file(path)
            for path in sorted(root.iterdir())
            if path.is_file() and path.suffix in {".json", ".jsonl"}
        }
        expected_manifest = {
            "source_hash": report["source_hash"],
            "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
            "locator_version": LITERATURE_V2_LOCATOR_VERSION,
            "artifact_contract_version": LITERATURE_V2_ARTIFACT_CONTRACT_VERSION,
            "normalization_version": LITERATURE_V2_NORMALIZATION_VERSION,
            "calculation_version": LITERATURE_V2_CALCULATION_VERSION,
            "review_export_version": LITERATURE_REVIEW_WORKBOOK_VERSION,
        }
        _decisions, decision_issues = validate_review_decisions(
            workbook_path=workbook,
            package=package,
            expected_manifest=expected_manifest,
            stage3c_artifact_hashes=artifact_hashes,
        )
        # Read-only validate tolerates pending decisions; only structural/hash/version errors fail.
        blocking_codes = {
            "manifest_unreadable",
            "document_id_mismatch",
            "source_hash_mismatch",
            "stage3c_artifact_hash_mismatch",
            "version_mismatch",
            "unknown_review_row_id",
            "duplicate_review_row_id",
            "missing_review_row_id",
            "immutable_field_modified",
            "immutable_formula_injection",
            "entity_id_mismatch",
        }
        blocking = [
            issue.issue_code
            for issue in decision_issues
            if issue.issue_code in blocking_codes
        ]
        blocking.extend(structure_issues)
        counts = sheet_row_counts(workbook)
        formal = {
            "samples": len(package.samples),
            "formulation_facts": len(package.formulation_facts),
            "procedure_steps": len(procedure_steps(package)),
            "test_methods": len(package.test_methods),
            "measurements": len(package.measurements),
            "derived_features": len(package.derived_features),
        }
        result = {
            "valid": not blocking,
            "document_id": document_id,
            "provider_calls": 0,
            "structure_issues": structure_issues,
            "decision_issues": [issue.model_dump(mode="json") for issue in decision_issues],
            "blocking_issue_codes": blocking,
            "sheet_row_counts": counts,
            "stage3c_formal_counts": formal,
            "workbook_manifest": read_manifest(workbook).model_dump(mode="json"),
            "source_hash": report["source_hash"],
        }
        out_dir = self.output_dir(document_id, mode)
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_json(out_dir / "workbook_validation.json", result)
        return result

    def import_decisions(
        self,
        *,
        document_id: str,
        workbook: Path,
        mode: Literal["mock-local", "real"] = "real",
        stage3c_dir: Path | None = None,
    ) -> Stage4AReport:
        root, report, package_payload, package = self._load_stage3c(
            document_id, mode, stage3c_dir=stage3c_dir
        )
        before_hash = _sha256_file(root / "normalized_document_package.json")
        artifact_hashes = {
            path.name: _sha256_file(path)
            for path in sorted(root.iterdir())
            if path.is_file() and path.suffix in {".json", ".jsonl"}
        }
        expected_manifest = {
            "source_hash": report["source_hash"],
            "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
            "locator_version": LITERATURE_V2_LOCATOR_VERSION,
            "artifact_contract_version": LITERATURE_V2_ARTIFACT_CONTRACT_VERSION,
            "normalization_version": LITERATURE_V2_NORMALIZATION_VERSION,
            "calculation_version": LITERATURE_V2_CALCULATION_VERSION,
            "review_export_version": LITERATURE_REVIEW_WORKBOOK_VERSION,
        }
        decisions, issues = validate_review_decisions(
            workbook_path=workbook,
            package=package,
            expected_manifest=expected_manifest,
            stage3c_artifact_hashes=artifact_hashes,
        )
        missing_records, missing_issues = read_and_validate_missing_facts(
            workbook_path=workbook,
            package=package,
        )
        issues.extend(missing_issues)
        error_issues = [issue for issue in issues if issue.severity == "error"]
        out_dir = self.output_dir(document_id, mode)
        out_dir.mkdir(parents=True, exist_ok=True)
        if error_issues:
            _write_jsonl(out_dir / "review_issues.jsonl", error_issues)
            _write_jsonl(out_dir / "review_missing_facts.jsonl", missing_records)
            stage4a_report = Stage4AReport(
                document_id=document_id,
                status="failed",
                source_hash=report["source_hash"],
                stage3c_package_hash=before_hash,
                workbook_path=workbook.as_posix(),
                errors=[issue.message for issue in error_issues],
                provider_calls=0,
                patent_inheritance_status=str(
                    report.get("patent_inheritance_status")
                    or "patent_inheritance_real_pilot_pending"
                ),
            )
            _write_json(out_dir / "review_report.json", stage4a_report.model_dump(mode="json"))
            raise Stage4ABlockedError(
                f"review import blocked: {[issue.issue_code for issue in error_issues[:10]]}"
            )

        unresolved = {
            str(row.get("candidate_id"))
            for row in self._unresolved_resolutions(document_id, mode)
            if row.get("candidate_id")
        }
        reviewed, stale_ids = build_reviewed_package(
            package,
            decisions,
            unresolved_procedure_candidate_ids=unresolved,
        )
        reviewed, missing_records, promote_issues = apply_missing_fact_candidates(
            reviewed,
            package,
            missing_records,
            unresolved_procedure_candidate_ids=unresolved,
        )
        issues.extend(promote_issues)
        _write_jsonl(out_dir / "review_decisions.jsonl", decisions)
        _write_jsonl(out_dir / "review_missing_facts.jsonl", missing_records)
        _write_jsonl(
            out_dir / "review_issues.jsonl",
            [issue for issue in issues if issue.severity in {"error", "warning", "info"}],
        )
        reviewed_payload = canonical_document_package_payload(reviewed)
        _write_json(out_dir / "reviewed_document_package.json", reviewed_payload)

        after_hash = _sha256_file(root / "normalized_document_package.json")
        if after_hash != before_hash:
            raise Stage4ABlockedError("Stage 3C package was modified during import")

        decision_counts = {
            value: sum(1 for item in decisions if item.review_decision.value == value)
            for value in ("pending", "accept", "correct", "reject", "defer")
        }
        missing_fact_counts = {
            "total": len(missing_records),
            "report_missing": sum(
                1 for item in missing_records if item.disposition.value == "report_missing"
            ),
            "add_candidate": sum(
                1 for item in missing_records if item.disposition.value == "add_candidate"
            ),
            "defer": sum(1 for item in missing_records if item.disposition.value == "defer"),
            "added_to_package": sum(
                1 for item in missing_records if item.import_status == "added_to_package"
            ),
            "issue_only": sum(
                1 for item in missing_records if item.import_status == "issue_only"
            ),
            "reported_missing_unanchored": sum(
                1
                for item in missing_records
                if item.import_status == "reported_missing_unanchored"
            ),
        }
        stage4a_report = Stage4AReport(
            document_id=document_id,
            status="imported",
            source_hash=report["source_hash"],
            stage3c_package_hash=after_hash,
            workbook_path=workbook.as_posix(),
            workbook_content_fingerprint=read_manifest(workbook).workbook_content_fingerprint,
            decision_counts=decision_counts,
            missing_fact_counts=missing_fact_counts,
            reviewed_package_counts={
                "samples": len(reviewed.samples),
                "formulation_facts": len(reviewed.formulation_facts),
                "procedure_steps": len(procedure_steps(reviewed)),
                "test_methods": len(reviewed.test_methods),
                "measurements": len(reviewed.measurements),
                "derived_features": len(reviewed.derived_features),
            },
            stale_derived_feature_ids=stale_ids,
            provider_calls=0,
            database_writes=0,
            patent_inheritance_status=str(
                report.get("patent_inheritance_status")
                or "patent_inheritance_real_pilot_pending"
            ),
            stage4b_recommended=False,
            review_decisions_version=LITERATURE_REVIEW_DECISIONS_VERSION,
        )
        _write_json(out_dir / "review_report.json", stage4a_report.model_dump(mode="json"))
        _write_json(out_dir / "stage4a_report.json", stage4a_report.model_dump(mode="json"))
        # Touch package_payload to prove we loaded it without writing it back.
        assert package_payload["document"]["document_id"] == document_id
        return stage4a_report
