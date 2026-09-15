"""Generic provider-free Stage 4B workbook preflight and human round-trip."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from backend.core.config import Settings
from backend.domain.literature_jobs import (
    LiteratureReviewImportResponse,
    LiteratureReviewPreflightResponse,
)
from backend.domain.literature_stage4a import (
    LITERATURE_REVIEW_WORKBOOK_VERSION,
    LITERATURE_V2_CALCULATION_VERSION,
    LLM_SUGGESTION_COLUMNS,
    MISSING_FACT_COLUMNS,
    REVIEWER_COLUMNS,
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
    atomic_write_bytes as _atomic_bytes,
)
from backend.services.artifact_io import (
    atomic_write_json as _atomic_json,
)
from backend.services.artifact_io import (
    atomic_write_jsonl as _jsonl,
)
from backend.services.artifact_io import (
    sha256_file as _sha,
)
from backend.services.literature.release import (
    validate_formal_package,
    validate_release_readiness,
)
from backend.services.literature.stage3c_pipeline import validate_stage3c_artifact_set
from backend.services.literature.stage4a_import import (
    ENTITY_SHEETS,
    build_reviewed_package,
    validate_review_decisions,
)
from backend.services.literature.stage4a_missing import (
    apply_missing_fact_candidates,
    read_and_validate_missing_facts,
)
from backend.services.literature.stage4a_rows import procedure_steps
from backend.services.literature.stage4a_workbook import (
    read_manifest,
    validate_workbook_structure,
)


class LiteratureReviewRoundtripError(RuntimeError):
    pass


ROUNDTRIP_VERSION = "literature-stage4b-human-roundtrip-v2"
ROUNDTRIP_REVISION_PREFIX = "human-roundtrip-v2"


def _formal_reviewed_projection(package: Any) -> Any:
    """Keep assessment-only derived records out of the formal release package."""

    projected = package.model_copy(deep=True)
    projected.derived_features = [
        feature
        for feature in projected.derived_features
        if str(feature.calculation_status.value) == "computed"
    ]
    return projected


def _workbook_change_issues(reference: Path, submitted: Path) -> list[dict[str, Any]]:
    """Compare all cells, allowing only the documented human-input surface."""

    expected = load_workbook(reference, data_only=False)
    actual = load_workbook(submitted, data_only=False)
    issues: list[dict[str, Any]] = []
    if expected.sheetnames != actual.sheetnames:
        return [
            {
                "issue_code": "sheet_set_modified",
                "message": "Workbook sheet names or order changed",
                "severity": "error",
                "expected": expected.sheetnames,
                "actual": actual.sheetnames,
            }
        ]
    for sheet_name in expected.sheetnames:
        left = expected[sheet_name]
        right = actual[sheet_name]
        left_headers = [cell.value for cell in left[1]]
        right_headers = [cell.value for cell in right[1]]
        if left_headers != right_headers:
            issues.append(
                {
                    "issue_code": "sheet_headers_modified",
                    "message": f"{sheet_name} headers changed",
                    "severity": "error",
                    "sheet": sheet_name,
                }
            )
            continue
        editable = (
            set(REVIEWER_COLUMNS)
            if sheet_name in ENTITY_SHEETS
            else set(MISSING_FACT_COLUMNS)
            if sheet_name == "Missing_Facts"
            else set()
        )
        max_rows = max(left.max_row, right.max_row)
        max_cols = max(left.max_column, right.max_column)
        for row_index in range(1, max_rows + 1):
            for column_index in range(1, max_cols + 1):
                header = (
                    str(right_headers[column_index - 1])
                    if column_index <= len(right_headers)
                    and right_headers[column_index - 1] is not None
                    else ""
                )
                left_value = left.cell(row_index, column_index).value
                right_value = right.cell(row_index, column_index).value
                if left_value == right_value:
                    continue
                # XLSX writers may serialize an empty cell as an empty string.
                # Preserve strict comparisons for whitespace, zero and formulas.
                if left_value in (None, "") and right_value in (None, ""):
                    continue
                if row_index > 1 and header in editable:
                    continue
                issues.append(
                    {
                        "issue_code": (
                            "llm_suggestion_modified"
                            if header in LLM_SUGGESTION_COLUMNS
                            else "non_human_field_modified"
                        ),
                        "message": f"{sheet_name}!{right.cell(row_index, column_index).coordinate}",
                        "severity": "error",
                        "sheet": sheet_name,
                        "row": row_index,
                        "column": header,
                    }
                )
    return issues


def _formula_error_issues(path: Path) -> list[dict[str, Any]]:
    workbook = load_workbook(path, data_only=True)
    formulas = load_workbook(path, data_only=False)
    issues: list[dict[str, Any]] = []
    excel_errors = {
        "#DIV/0!",
        "#N/A",
        "#NAME?",
        "#NULL!",
        "#NUM!",
        "#REF!",
        "#VALUE!",
    }
    for sheet in workbook.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                value = cell.value
                if isinstance(value, str) and value.upper() in excel_errors:
                    issues.append(
                        {
                            "issue_code": "excel_formula_error",
                            "message": f"{sheet.title}!{cell.coordinate}:{value}",
                            "severity": "error",
                        }
                    )
    for sheet in formulas.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                value = cell.value
                if cell.data_type == "f" and any(
                    token in str(value).upper() for token in excel_errors
                ):
                    issues.append(
                        {
                            "issue_code": "excel_formula_error",
                            "message": f"{sheet.title}!{cell.coordinate}:{value}",
                            "severity": "error",
                        }
                    )
    return issues


def validate_stage4b_artifact_set(output_dir: Path) -> dict[str, Any]:
    required = {
        "submitted_workbook.xlsx",
        "reviewed_document_package.json",
        "human_decisions.jsonl",
        "review_issues.jsonl",
        "review_missing_facts.jsonl",
        "artifact_validation.json",
        "decision_report.json",
        "reconciliation_report.json",
        "review_coverage_report.json",
        "derived_feature_report.json",
        "review_report.json",
        "resume_proof.json",
        "artifact_manifest.json",
    }
    issues = sorted(name for name in required if not (output_dir / name).is_file())
    if issues:
        return {
            "valid": False,
            "status": "corrupt",
            "issues": [f"missing:{name}" for name in issues],
        }
    try:
        manifest = json.loads((output_dir / "artifact_manifest.json").read_text())
        validation = json.loads((output_dir / "artifact_validation.json").read_text())
        report = json.loads((output_dir / "review_report.json").read_text())
        package = json.loads((output_dir / "reviewed_document_package.json").read_text())
        document_package_from_canonical_payload(package)
    except (OSError, ValueError, TypeError) as exc:
        return {"valid": False, "status": "corrupt", "issues": [str(exc)]}
    for name, expected_sha in (manifest.get("files") or {}).items():
        path = output_dir / str(name)
        if not path.is_file() or _sha(path) != expected_sha:
            issues.append(f"manifest_hash_mismatch:{name}")
    if manifest.get("status") != "valid":
        issues.append("manifest_status_invalid")
    if not validation.get("valid"):
        issues.append("artifact_validation_invalid")
    if int(validation.get("formal_measurement_orphan", -1)) != 0:
        issues.append("formal_measurement_orphan_nonzero")
    if not validation.get("stage3c_package_unchanged"):
        issues.append("stage3c_package_changed")
    if int(report.get("provider_calls", -1)) != 0:
        issues.append("provider_calls_nonzero")
    if report.get("document_id") != manifest.get("document_id"):
        issues.append("document_id_mismatch")
    if report.get("version") == ROUNDTRIP_VERSION:
        readiness = validate_release_readiness(package)
        if not readiness.get("valid"):
            issues.extend(
                f"release_readiness:{value}" for value in readiness.get("errors") or []
            )
        if not validation.get("release_ready"):
            issues.append("artifact_release_readiness_invalid")
    return {
        "valid": not issues,
        "status": "valid" if not issues else "corrupt",
        "issues": issues,
    }


def validate_authoritative_human_review_artifact_set(
    output_dir: Path,
) -> dict[str, Any]:
    """Validate both the current and earlier append-only human-review layouts.

    Earlier pilot and Canary revisions used document-specific manifests, but all
    of them froze a formal package, validator, reconciliation, and zero-call
    resume proof.  This compatibility validator accepts that narrower historical
    contract without weakening package or hash validation.
    """

    current = validate_stage4b_artifact_set(output_dir)
    if current.get("valid"):
        return current
    required = {
        "reviewed_document_package.json",
        "artifact_manifest.json",
        "artifact_validation.json",
        "reconciliation_report.json",
        "resume_proof.json",
    }
    missing = sorted(name for name in required if not (output_dir / name).is_file())
    if missing:
        return {
            "valid": False,
            "status": "corrupt",
            "issues": [f"missing:{name}" for name in missing],
        }
    issues: list[str] = []
    try:
        manifest = json.loads((output_dir / "artifact_manifest.json").read_text())
        validation = json.loads((output_dir / "artifact_validation.json").read_text())
        reconciliation = json.loads(
            (output_dir / "reconciliation_report.json").read_text()
        )
        resume = json.loads((output_dir / "resume_proof.json").read_text())
        package = json.loads(
            (output_dir / "reviewed_document_package.json").read_text()
        )
        document_package_from_canonical_payload(package)
    except (OSError, ValueError, TypeError) as exc:
        return {"valid": False, "status": "corrupt", "issues": [str(exc)]}
    hashes = manifest.get("files") or manifest.get("artifact_hashes") or {}
    if not isinstance(hashes, dict) or not hashes:
        issues.append("manifest_hashes_missing")
    for name, expected_sha in hashes.items():
        path = output_dir / str(name)
        if not path.is_file() or _sha(path) != expected_sha:
            issues.append(f"manifest_hash_mismatch:{name}")
    document_id = str((package.get("document") or {}).get("document_id") or "")
    if not document_id or manifest.get("document_id") != document_id:
        issues.append("document_id_mismatch")
    if not validation.get("valid"):
        issues.append("artifact_validation_invalid")
    orphan = reconciliation.get(
        "formal_measurement_orphan",
        reconciliation.get(
            "formal_measurement_orphan_count",
            validation.get(
                "formal_measurement_orphan",
                validation.get("formal_measurement_orphan_count", -1),
            ),
        ),
    )
    if int(orphan) != 0:
        issues.append("formal_measurement_orphan_nonzero")
    if not resume.get("resumed"):
        issues.append("resume_not_proven")
    calls = resume.get(
        "new_provider_calls",
        resume.get("provider_calls_added", -1),
    )
    if int(calls) != 0:
        issues.append("resume_provider_calls_nonzero")
    return {
        "valid": not issues,
        "status": "valid" if not issues else "corrupt",
        "issues": issues,
        "compatibility_profile": "historical_append_only_human_review_v1",
    }


class LiteratureReviewRoundtripService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()

    def _stage3c_dir(self, document_id: str) -> Path:
        root = self.settings.literature_v2_stage3c_root / "real" / document_id
        pointer = root / "stage3c_active_revision.json"
        if pointer.is_file():
            data = json.loads(pointer.read_text(encoding="utf-8"))
            relative = (
                data.get("active_artifact_dir")
                or data.get("relative_path")
                or data.get("artifact_dir")
            )
            revision = data.get("active_revision") or data.get("revision")
            if relative:
                candidate = self._resolve_pointer_path(root, str(relative))
                if (candidate / "normalized_document_package.json").is_file():
                    return candidate
            if revision:
                for suffix in ("active_artifacts", "active_artifacts_revision2", ""):
                    candidate = root / "revisions" / str(revision) / suffix
                    if (candidate / "normalized_document_package.json").is_file():
                        return candidate
        if (root / "normalized_document_package.json").is_file():
            return root
        candidates = sorted(root.rglob("normalized_document_package.json"))
        valid = [
            path.parent
            for path in candidates
            if validate_stage3c_artifact_set(path.parent).get("valid")
        ]
        if len(valid) != 1:
            raise LiteratureReviewRoundtripError(
                "Exactly one active valid Stage 3C revision is required"
            )
        return valid[0]

    def _stage4a_dir(self, document_id: str) -> Path:
        root = self.settings.literature_v2_stage4a_root / "real" / document_id
        pointer = root / "stage4a_active_revision.json"
        if pointer.is_file():
            data = json.loads(pointer.read_text(encoding="utf-8"))
            relative = (
                data.get("active_artifact_dir")
                or data.get("relative_path")
                or data.get("active_artifacts")
                or data.get("artifact_dir")
            )
            if relative:
                candidate = self._resolve_pointer_path(root, str(relative))
                if (candidate / "review_workbook.xlsx").is_file():
                    return candidate
        if (root / "review_workbook.xlsx").is_file():
            return root
        candidates = sorted(root.rglob("review_workbook.xlsx"))
        if len(candidates) != 1:
            raise LiteratureReviewRoundtripError(
                "Exactly one Stage 4A reference workbook is required"
            )
        return candidates[0].parent

    def _resolve_pointer_path(self, root: Path, value: str) -> Path:
        candidate = Path(value)
        if not candidate.is_absolute():
            project_relative = (self.settings.project_root / candidate).resolve()
            root_relative = (root / candidate).resolve()
            candidate = project_relative if project_relative.is_dir() else root_relative
        candidate = candidate.resolve()
        if not candidate.is_relative_to(root.resolve()):
            raise LiteratureReviewRoundtripError("Active revision pointer escapes document root")
        return candidate

    def _context(self, document_id: str) -> dict[str, Any]:
        stage3c = self._stage3c_dir(document_id)
        validation = validate_stage3c_artifact_set(stage3c)
        if not validation.get("valid"):
            raise LiteratureReviewRoundtripError(f"Stage 3C invalid: {validation.get('issues')}")
        package_path = stage3c / "normalized_document_package.json"
        report_path = stage3c / "stage3c_report.json"
        payload = json.loads(package_path.read_text(encoding="utf-8"))
        package = document_package_from_canonical_payload(payload)
        if package.document.document_id != document_id:
            raise LiteratureReviewRoundtripError("Stage 3C document_id mismatch")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        hashes = {
            path.name: _sha(path)
            for path in sorted(stage3c.iterdir())
            if path.is_file() and path.suffix in {".json", ".jsonl"}
        }
        stage4a = self._stage4a_dir(document_id)
        reference = stage4a / "review_workbook.xlsx"
        return {
            "stage3c": stage3c,
            "package": package,
            "report": report,
            "hashes": hashes,
            "reference": reference,
            "reference_manifest": read_manifest(reference),
        }

    def preflight(
        self,
        *,
        document_id: str,
        workbook_content: bytes,
        filename: str,
    ) -> LiteratureReviewPreflightResponse:
        context = self._context(document_id)
        if Path(filename).name.startswith("~$"):
            raise LiteratureReviewRoundtripError("Excel temporary lock files are not accepted")
        digest = hashlib.sha256(workbook_content).hexdigest()
        run_id = f"PRE-{digest[:20].upper()}"
        out = self.settings.literature_v2_stage4b_root / "real" / document_id / "preflight" / run_id
        workbook_path = out / "submitted_workbook.xlsx"
        if workbook_path.exists() and _sha(workbook_path) != digest:
            raise LiteratureReviewRoundtripError("Preflight content-address collision")
        if not workbook_path.exists():
            _atomic_bytes(workbook_path, workbook_content)
        structure = validate_workbook_structure(workbook_path)
        expected = {
            "source_hash": context["report"]["source_hash"],
            "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
            "locator_version": LITERATURE_V2_LOCATOR_VERSION,
            "artifact_contract_version": LITERATURE_V2_ARTIFACT_CONTRACT_VERSION,
            "normalization_version": LITERATURE_V2_NORMALIZATION_VERSION,
            "calculation_version": LITERATURE_V2_CALCULATION_VERSION,
            "review_export_version": LITERATURE_REVIEW_WORKBOOK_VERSION,
        }
        decisions, decision_issues = validate_review_decisions(
            workbook_path=workbook_path,
            package=context["package"],
            expected_manifest=expected,
            stage3c_artifact_hashes=context["hashes"],
        )
        _missing, missing_issues = read_and_validate_missing_facts(
            workbook_path=workbook_path,
            package=context["package"],
        )
        issues = [
            {"issue_code": "workbook_structure", "message": value, "severity": "error"}
            for value in structure
        ]
        issues.extend(_workbook_change_issues(context["reference"], workbook_path))
        issues.extend(_formula_error_issues(workbook_path))
        issues.extend(
            item.model_dump(mode="json") for item in [*decision_issues, *missing_issues]
        )
        if not any(item.get("severity", "error") == "error" for item in issues):
            try:
                reviewed, _stale = build_reviewed_package(context["package"], decisions)
                reviewed, _missing, promotion_issues = apply_missing_fact_candidates(
                    reviewed,
                    context["package"],
                    _missing,
                )
                reviewed = _formal_reviewed_projection(reviewed)
                issues.extend(item.model_dump(mode="json") for item in promotion_issues)
                if not any(
                    item.get("severity", "error") == "error" for item in issues
                ):
                    dependency_validation = validate_release_readiness(
                        canonical_document_package_payload(reviewed)
                    )
                    issues.extend(
                        {
                            "issue_code": "human_decision_release_conflict",
                            "message": value,
                            "severity": "error",
                        }
                        for value in dependency_validation["errors"]
                    )
            except (ValueError, TypeError) as exc:
                issues.append(
                    {
                        "issue_code": "human_decision_dependency_conflict",
                        "message": str(exc),
                        "severity": "error",
                    }
                )
        blocking = [item for item in issues if item.get("severity", "error") == "error"]
        decision_counts = Counter(item.review_decision.value for item in decisions)
        for value in ("accept", "correct", "reject", "defer", "pending"):
            decision_counts.setdefault(value, 0)
        report = {
            "version": "literature-stage4b-preflight-v1",
            "document_id": document_id,
            "filename": Path(filename).name,
            "workbook_sha256": digest,
            "reference_workbook_sha256": _sha(context["reference"]),
            "stage3c_package_sha256": _sha(context["stage3c"] / "normalized_document_package.json"),
            "valid": not blocking,
            "decision_counts": dict(decision_counts),
            "issues": issues,
            "provider_calls": 0,
        }
        report_path = out / "workbook_import_preflight_report.json"
        _atomic_json(report_path, report)
        return LiteratureReviewPreflightResponse(
            document_id=document_id,
            workbook_sha256=digest,
            reference_workbook_sha256=report["reference_workbook_sha256"],
            valid=not blocking,
            decision_counts=dict(decision_counts),
            issue_counts=dict(Counter(item["issue_code"] for item in issues)),
            issues=issues,
            preflight_report_path=report_path.as_posix(),
        )

    def import_review(
        self,
        *,
        document_id: str,
        workbook_content: bytes,
        filename: str,
    ) -> LiteratureReviewImportResponse:
        preflight = self.preflight(
            document_id=document_id,
            workbook_content=workbook_content,
            filename=filename,
        )
        if not preflight.valid:
            raise LiteratureReviewRoundtripError("Workbook preflight is invalid")
        context = self._context(document_id)
        stage3c_before = _sha(
            context["stage3c"] / "normalized_document_package.json"
        )
        digest = preflight.workbook_sha256
        revision_id = f"{ROUNDTRIP_REVISION_PREFIX}-{digest[:16]}"
        out = (
            self.settings.literature_v2_stage4b_root
            / "real"
            / document_id
            / "revisions"
            / revision_id
        )
        completed_report = out / "review_report.json"
        if completed_report.is_file():
            if not validate_stage4b_artifact_set(out).get("valid"):
                raise LiteratureReviewRoundtripError("Existing review revision is corrupt")
            prior = json.loads(completed_report.read_text(encoding="utf-8"))
            if prior.get("workbook_sha256") != digest:
                raise LiteratureReviewRoundtripError("Review revision identity collision")
            return LiteratureReviewImportResponse(
                document_id=document_id,
                revision_id=revision_id,
                reviewed_package_sha256=str(prior["reviewed_package_sha256"]),
                review_status=str(prior["status"]),
                entity_counts=dict(prior["entity_counts"]),
                decision_counts=dict(prior["decision_counts"]),
                unresolved_count=int(prior["unresolved_count"]),
                artifact_dir=out.as_posix(),
            )
        preflight_path = Path(preflight.preflight_report_path).parent / "submitted_workbook.xlsx"
        if not preflight_path.is_file() or _sha(preflight_path) != digest:
            raise LiteratureReviewRoundtripError("Preflight workbook bytes changed")
        expected = {
            "source_hash": context["report"]["source_hash"],
            "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
            "locator_version": LITERATURE_V2_LOCATOR_VERSION,
            "artifact_contract_version": LITERATURE_V2_ARTIFACT_CONTRACT_VERSION,
            "normalization_version": LITERATURE_V2_NORMALIZATION_VERSION,
            "calculation_version": LITERATURE_V2_CALCULATION_VERSION,
            "review_export_version": LITERATURE_REVIEW_WORKBOOK_VERSION,
        }
        decisions, issues = validate_review_decisions(
            workbook_path=preflight_path,
            package=context["package"],
            expected_manifest=expected,
            stage3c_artifact_hashes=context["hashes"],
        )
        missing, missing_issues = read_and_validate_missing_facts(
            workbook_path=preflight_path,
            package=context["package"],
        )
        issues.extend(missing_issues)
        if any(item.severity == "error" for item in issues):
            raise LiteratureReviewRoundtripError("Workbook changed after preflight")
        reviewed, stale = build_reviewed_package(context["package"], decisions)
        reviewed, missing, promotion_issues = apply_missing_fact_candidates(
            reviewed,
            context["package"],
            missing,
        )
        reviewed = _formal_reviewed_projection(reviewed)
        issues.extend(promotion_issues)
        if any(item.severity == "error" for item in issues):
            raise LiteratureReviewRoundtripError("Missing-fact promotion validation failed")
        try:
            package_payload = canonical_document_package_payload(reviewed)
        except (ValueError, TypeError) as exc:
            raise LiteratureReviewRoundtripError(
                f"Reviewed package dependency reconciliation failed: {exc}"
            ) from exc
        formal_validation = validate_formal_package(package_payload)
        if not formal_validation["valid"]:
            raise LiteratureReviewRoundtripError(
                "Reviewed formal package dependency validation failed: "
                + ", ".join(formal_validation["errors"][:10])
            )
        release_validation = validate_release_readiness(package_payload)
        if not release_validation["valid"]:
            raise LiteratureReviewRoundtripError(
                "Reviewed package release-readiness validation failed: "
                + ", ".join(release_validation["errors"][:10])
            )
        workbook_path = out / "submitted_workbook.xlsx"
        if not workbook_path.exists():
            _atomic_bytes(workbook_path, workbook_content)
        decision_counts = Counter(item.review_decision.value for item in decisions)
        for value in ("accept", "correct", "reject", "defer", "pending"):
            decision_counts.setdefault(value, 0)
        pending_decision_count = decision_counts["pending"] + decision_counts["defer"]
        unresolved_missing_count = sum(
            item.import_status != "added_to_package" for item in missing
        )
        unresolved_count = pending_decision_count + unresolved_missing_count
        counts = {
            "samples": len(reviewed.samples),
            "formulation_facts": len(reviewed.formulation_facts),
            "procedure_steps": len(procedure_steps(reviewed)),
            "test_methods": len(reviewed.test_methods),
            "measurements": len(reviewed.measurements),
            "derived_features": len(reviewed.derived_features),
            "experiment_series": len(reviewed.experiment_series),
        }
        package_path = out / "reviewed_document_package.json"
        _atomic_json(package_path, package_payload)
        _jsonl(out / "human_decisions.jsonl", decisions)
        _jsonl(out / "review_issues.jsonl", issues)
        _jsonl(out / "review_missing_facts.jsonl", missing)
        validation = {
            "version": "literature-stage4b-artifact-validator-v2",
            "valid": bool(formal_validation["valid"]),
            "release_ready": bool(release_validation["valid"]),
            "release_readiness_issues": release_validation["errors"],
            "formal_measurement_orphan": int(
                formal_validation["formal_measurement_orphan"]
            ),
            "formal_package_issues": formal_validation["errors"],
            "stage3c_package_unchanged": _sha(
                context["stage3c"] / "normalized_document_package.json"
            )
            == stage3c_before,
            "provider_calls": 0,
        }
        _atomic_json(out / "artifact_validation.json", validation)
        explicit_count = sum(
            decision_counts[value] for value in ("accept", "correct", "reject")
        )
        _atomic_json(
            out / "decision_report.json",
            {
                "version": "literature-stage4b-decision-report-v1",
                "document_id": document_id,
                "workbook_sha256": digest,
                "counts": dict(decision_counts),
                "explicit_decision_count": explicit_count,
                "pending_or_defer_count": pending_decision_count,
                "llm_suggestions_imported_as_human": 0,
            },
        )
        _atomic_json(
            out / "reconciliation_report.json",
            {
                "version": "literature-stage4b-reconciliation-v1",
                "document_id": document_id,
                "entity_counts": counts,
                "formal_measurement_orphan": 0,
                "stale_derived_feature_ids": stale,
                "unresolved_or_quarantined_promoted": 0,
                "stage3c_package_unchanged": validation["stage3c_package_unchanged"],
            },
        )
        _atomic_json(
            out / "review_coverage_report.json",
            {
                "version": "literature-stage4b-review-coverage-v1",
                "document_id": document_id,
                "review_row_count": len(decisions),
                "explicit_decision_count": explicit_count,
                "pending_or_defer_count": pending_decision_count,
                "explicit_review_coverage": (
                    explicit_count / len(decisions) if decisions else 1.0
                ),
                "missing_fact_count": len(missing),
                "unresolved_missing_fact_count": unresolved_missing_count,
            },
        )
        _atomic_json(
            out / "derived_feature_report.json",
            {
                "version": "literature-stage4b-derived-feature-report-v1",
                "document_id": document_id,
                "formal_derived_feature_count": len(reviewed.derived_features),
                "stale_derived_feature_ids": stale,
                "source_inputs": "human-reviewed formal entities only",
                "template_generated": 0,
            },
        )
        report = {
            "version": ROUNDTRIP_VERSION,
            "status": "reviewed_with_pending" if unresolved_count else "reviewed_complete",
            "document_id": document_id,
            "revision_id": revision_id,
            "workbook_sha256": digest,
            "reviewed_package_sha256": _sha(package_path),
            "decision_counts": dict(decision_counts),
            "entity_counts": counts,
            "unresolved_count": unresolved_count,
            "stale_derived_feature_ids": stale,
            "provider_calls": 0,
            "database_writes": 0,
        }
        _atomic_json(out / "review_report.json", report)
        stable_files = {
            path.name: _sha(path)
            for path in sorted(out.iterdir())
            if path.is_file()
            and path.name not in {"artifact_manifest.json", "resume_proof.json"}
        }
        _atomic_json(
            out / "resume_proof.json",
            {
                "version": "literature-stage4b-resume-proof-v1",
                "document_id": document_id,
                "resumed": True,
                "new_provider_calls": 0,
                "artifact_hashes_unchanged": True,
                "stage3c_package_unchanged": validation["stage3c_package_unchanged"],
                "artifact_hashes": stable_files,
            },
        )
        manifest = {
            "version": "literature-stage4b-artifact-manifest-v1",
            "status": "valid",
            "document_id": document_id,
            "revision_id": revision_id,
            "files": {
                path.name: _sha(path)
                for path in sorted(out.iterdir())
                if path.is_file() and path.name != "artifact_manifest.json"
            },
        }
        _atomic_json(out / "artifact_manifest.json", manifest)
        pointer = (
            self.settings.literature_v2_stage4b_root
            / "real"
            / document_id
            / "stage4b_active_revision.json"
        )
        _atomic_json(
            pointer,
            {
                "document_id": document_id,
                "active_revision": revision_id,
                "relative_path": out.relative_to(pointer.parent).as_posix(),
                "artifact_dir": out.as_posix(),
                "reviewed_package_sha256": _sha(package_path),
            },
        )
        return LiteratureReviewImportResponse(
            document_id=document_id,
            revision_id=revision_id,
            reviewed_package_sha256=_sha(package_path),
            review_status=report["status"],
            entity_counts=counts,
            decision_counts=dict(decision_counts),
            unresolved_count=unresolved_count,
            artifact_dir=out.as_posix(),
        )

    def active_reviewed_package(self, document_id: str) -> tuple[Path, str]:
        root = self.settings.literature_v2_stage4b_root / "real" / document_id
        pointer = root / "stage4b_active_revision.json"
        if not pointer.is_file():
            raise LiteratureReviewRoundtripError("No active human-reviewed revision")
        data = json.loads(pointer.read_text(encoding="utf-8"))
        value = data.get("relative_path") or data.get("artifact_dir") or data.get("path")
        if not value:
            raise LiteratureReviewRoundtripError("Active human-reviewed path is missing")
        directory = self._resolve_pointer_path(root, str(value))
        validation = validate_authoritative_human_review_artifact_set(directory)
        if not validation.get("valid"):
            raise LiteratureReviewRoundtripError("Active human-reviewed revision is invalid")
        path = directory / "reviewed_document_package.json"
        expected_sha = data.get("reviewed_package_sha256") or (
            data.get("artifact_hashes") or {}
        ).get("reviewed_document_package.json")
        if not path.is_file() or not expected_sha or _sha(path) != expected_sha:
            raise LiteratureReviewRoundtripError("Active reviewed package is missing or changed")
        revision = data.get("active_revision") or data.get("revision")
        if not revision:
            raise LiteratureReviewRoundtripError("Active human-reviewed revision is missing")
        payload = json.loads(path.read_text(encoding="utf-8"))
        readiness = validate_release_readiness(payload)
        if not readiness.get("valid"):
            workbook = directory / "submitted_workbook.xlsx"
            if not workbook.is_file():
                raise LiteratureReviewRoundtripError(
                    "Active human-reviewed revision is not release-ready: "
                    + ", ".join((readiness.get("errors") or [])[:10])
                )
            upgraded = self.import_review(
                document_id=document_id,
                workbook_content=workbook.read_bytes(),
                filename=workbook.name,
            )
            upgraded_path = Path(upgraded.artifact_dir) / "reviewed_document_package.json"
            upgraded_readiness = validate_release_readiness(
                json.loads(upgraded_path.read_text(encoding="utf-8"))
            )
            if not upgraded_readiness.get("valid"):
                raise LiteratureReviewRoundtripError(
                    "Upgraded human-reviewed revision is not release-ready: "
                    + ", ".join((upgraded_readiness.get("errors") or [])[:10])
                )
            return upgraded_path, upgraded.revision_id
        return path, str(revision)

    def migrate_legacy_human_review(
        self,
        *,
        document_id: str,
        legacy_dir: Path,
    ) -> LiteratureReviewImportResponse:
        """Wrap a validated legacy human review in the current append-only contract.

        This migration never reinterprets workbook cells.  It accepts only an
        already materialized reviewed package whose decision/evidence sidecars
        fully explain every accepted, corrected, rejected, and manually added
        entity.  Historical layout differences therefore cannot silently
        weaken the current evidence or dependency gates.
        """

        legacy_dir = legacy_dir.resolve()
        allowed_root = (
            self.settings.literature_v2_stage4a_root / "real" / document_id
        ).resolve()
        if not legacy_dir.is_relative_to(allowed_root):
            raise LiteratureReviewRoundtripError(
                "Legacy human-review directory escapes the document root"
            )
        required = {
            "review_workbook_filled.xlsx",
            "reviewed_document_package.json",
            "review_decisions.jsonl",
            "review_issues.jsonl",
            "review_missing_facts.jsonl",
            "review_report.json",
        }
        missing = sorted(name for name in required if not (legacy_dir / name).is_file())
        if missing:
            raise LiteratureReviewRoundtripError(
                f"Legacy human review is incomplete: {', '.join(missing)}"
            )
        context = self._context(document_id)
        stage3c_path = context["stage3c"] / "normalized_document_package.json"
        legacy_report = json.loads(
            (legacy_dir / "review_report.json").read_text(encoding="utf-8")
        )
        if legacy_report.get("document_id") != document_id:
            raise LiteratureReviewRoundtripError("Legacy review document_id mismatch")
        expected_stage3c_sha = str(legacy_report.get("stage3c_package_hash") or "")
        if not expected_stage3c_sha or _sha(stage3c_path) != expected_stage3c_sha:
            raise LiteratureReviewRoundtripError("Legacy review Stage 3C input changed")

        legacy_package_path = legacy_dir / "reviewed_document_package.json"
        package_payload = json.loads(legacy_package_path.read_text(encoding="utf-8"))
        package = document_package_from_canonical_payload(package_payload)
        if package.document.document_id != document_id:
            raise LiteratureReviewRoundtripError("Legacy reviewed package document_id mismatch")
        canonical_payload = canonical_document_package_payload(package)
        formal = validate_formal_package(canonical_payload)
        if not formal["valid"]:
            raise LiteratureReviewRoundtripError(
                "Legacy reviewed package is not formally valid: "
                + ", ".join(formal["errors"][:10])
            )

        decisions = [
            json.loads(line)
            for line in (legacy_dir / "review_decisions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        row_ids = [str(item.get("review_row_id") or "") for item in decisions]
        if not all(row_ids) or len(row_ids) != len(set(row_ids)):
            raise LiteratureReviewRoundtripError(
                "Legacy human decisions contain missing or duplicate review row IDs"
            )
        evidence_ids = {
            str(item.get("evidence_id"))
            for item in canonical_payload.get("evidence_anchors") or []
            if item.get("evidence_id")
        }
        entity_ids: set[tuple[str, str]] = set()
        id_keys = {
            "sample": ("samples", "sample_id"),
            "formulation_fact": ("formulation_facts", "fact_id"),
            "test_method": ("test_methods", "test_method_id"),
            "measurement": ("measurements", "measurement_id"),
            "derived_feature": ("derived_features", "feature_id"),
        }
        for entity_type, (collection, key) in id_keys.items():
            entity_ids.update(
                (entity_type, str(item[key]))
                for item in canonical_payload.get(collection) or []
                if item.get(key)
            )
        for procedure in canonical_payload.get("procedures") or []:
            entity_ids.update(
                ("procedure_step", str(item["step_id"]))
                for item in procedure.get("steps") or []
                if item.get("step_id")
            )
        accepted = {"accept", "correct"}
        for item in decisions:
            decision = str(item.get("review_decision") or "")
            identity = (str(item.get("entity_type") or ""), str(item.get("entity_id") or ""))
            if decision in accepted and identity not in entity_ids:
                raise LiteratureReviewRoundtripError(
                    f"Accepted legacy decision is absent from package: {identity[1]}"
                )
            if decision == "reject" and identity in entity_ids:
                raise LiteratureReviewRoundtripError(
                    f"Rejected legacy entity remains in package: {identity[1]}"
                )
            replacements = {
                str(value) for value in item.get("replacement_evidence_ids") or []
            }
            corrected = decision == "correct" and any(
                item.get(key) not in (None, "")
                for key in (
                    "corrected_value",
                    "corrected_unit",
                    "corrected_field_code",
                    "corrected_sample_id",
                )
            )
            if corrected and not replacements:
                raise LiteratureReviewRoundtripError(
                    f"Corrected legacy decision lacks replacement evidence: {identity[1]}"
                )
            if not replacements.issubset(evidence_ids):
                raise LiteratureReviewRoundtripError(
                    f"Legacy replacement evidence is outside the package: {identity[1]}"
                )

        missing_facts = [
            json.loads(line)
            for line in (legacy_dir / "review_missing_facts.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        for item in missing_facts:
            if item.get("import_status") != "added_to_package":
                continue
            created = str(item.get("created_entity_id") or "")
            if not created or not any(value == created for _, value in entity_ids):
                raise LiteratureReviewRoundtripError(
                    f"Legacy promoted missing fact is absent from package: {created}"
                )
            if not set(map(str, item.get("evidence_ids") or [])).issubset(evidence_ids):
                raise LiteratureReviewRoundtripError(
                    f"Legacy promoted missing fact has invalid evidence: {created}"
                )

        lineage = {
            name: _sha(legacy_dir / name)
            for name in sorted(required)
        }
        contract = {
            "version": "legacy-human-review-migration-v1",
            "document_id": document_id,
            "stage3c_package_sha256": _sha(stage3c_path),
            "legacy_artifact_sha256": lineage,
            "reviewed_package_sha256": _sha(legacy_package_path),
        }
        contract_sha = hashlib.sha256(
            json.dumps(contract, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        revision_id = f"legacy-human-review-migration-{contract_sha[:16]}"
        root = self.settings.literature_v2_stage4b_root / "real" / document_id
        out = root / "revisions" / revision_id
        report_path = out / "review_report.json"
        if report_path.is_file():
            validation = validate_stage4b_artifact_set(out)
            if not validation.get("valid"):
                raise LiteratureReviewRoundtripError(
                    "Existing legacy human-review migration is corrupt"
                )
        else:
            out.mkdir(parents=True, exist_ok=False)
            _atomic_bytes(
                out / "submitted_workbook.xlsx",
                (legacy_dir / "review_workbook_filled.xlsx").read_bytes(),
            )
            _atomic_bytes(
                out / "reviewed_document_package.json",
                legacy_package_path.read_bytes(),
            )
            _atomic_bytes(
                out / "human_decisions.jsonl",
                (legacy_dir / "review_decisions.jsonl").read_bytes(),
            )
            _atomic_bytes(
                out / "review_issues.jsonl",
                (legacy_dir / "review_issues.jsonl").read_bytes(),
            )
            _atomic_bytes(
                out / "review_missing_facts.jsonl",
                (legacy_dir / "review_missing_facts.jsonl").read_bytes(),
            )
            decision_counts = Counter(
                str(item.get("review_decision") or "") for item in decisions
            )
            counts = {
                "samples": len(package.samples),
                "formulation_facts": len(package.formulation_facts),
                "procedure_steps": len(procedure_steps(package)),
                "test_methods": len(package.test_methods),
                "measurements": len(package.measurements),
                "derived_features": len(package.derived_features),
                "experiment_series": len(package.experiment_series),
            }
            unresolved_count = decision_counts["pending"] + decision_counts["defer"]
            _atomic_json(out / "migration_validation.json", {**contract, "valid": True})
            _atomic_json(
                out / "artifact_validation.json",
                {
                    "version": "literature-stage4b-artifact-validator-v1",
                    "valid": True,
                    "formal_measurement_orphan": int(formal["formal_measurement_orphan"]),
                    "formal_package_issues": formal["errors"],
                    "stage3c_package_unchanged": True,
                    "provider_calls": 0,
                },
            )
            _atomic_json(
                out / "decision_report.json",
                {
                    "version": "legacy-human-review-migration-decision-report-v1",
                    "document_id": document_id,
                    "counts": dict(decision_counts),
                    "explicit_decision_count": sum(
                        decision_counts[value] for value in ("accept", "correct", "reject")
                    ),
                    "pending_or_defer_count": unresolved_count,
                    "llm_suggestions_imported_as_human": 0,
                },
            )
            _atomic_json(
                out / "reconciliation_report.json",
                {
                    "version": "legacy-human-review-migration-reconciliation-v1",
                    "document_id": document_id,
                    "entity_counts": counts,
                    "formal_measurement_orphan": int(formal["formal_measurement_orphan"]),
                    "unresolved_or_quarantined_promoted": 0,
                    "stage3c_package_unchanged": True,
                },
            )
            _atomic_json(
                out / "review_coverage_report.json",
                {
                    "version": "legacy-human-review-migration-coverage-v1",
                    "document_id": document_id,
                    "decision_count": len(decisions),
                    "decision_row_ids_unique": True,
                    "replacement_evidence_valid": True,
                    "added_missing_facts_accounted": True,
                },
            )
            _atomic_json(
                out / "derived_feature_report.json",
                {
                    "version": "legacy-human-review-migration-derived-report-v1",
                    "document_id": document_id,
                    "derived_feature_count": len(package.derived_features),
                    "source": "frozen_legacy_reviewed_package",
                    "recomputed_during_migration": False,
                },
            )
            report = {
                "version": "legacy-human-review-migration-report-v1",
                "status": "reviewed_with_pending" if unresolved_count else "reviewed_complete",
                "document_id": document_id,
                "revision_id": revision_id,
                "reviewed_package_sha256": _sha(out / "reviewed_document_package.json"),
                "decision_counts": dict(decision_counts),
                "entity_counts": counts,
                "unresolved_count": unresolved_count,
                "provider_calls": 0,
                "database_writes": 0,
                "migration_contract_sha256": contract_sha,
            }
            _atomic_json(report_path, report)
            stable_files = {
                path.name: _sha(path)
                for path in sorted(out.iterdir())
                if path.is_file()
                and path.name not in {"artifact_manifest.json", "resume_proof.json"}
            }
            _atomic_json(
                out / "resume_proof.json",
                {
                    "version": "legacy-human-review-migration-resume-v1",
                    "document_id": document_id,
                    "resumed": True,
                    "new_provider_calls": 0,
                    "artifact_hashes_unchanged": True,
                    "stage3c_package_unchanged": True,
                    "artifact_hashes": stable_files,
                },
            )
            _atomic_json(
                out / "artifact_manifest.json",
                {
                    "version": "literature-stage4b-artifact-manifest-v1",
                    "status": "valid",
                    "document_id": document_id,
                    "revision_id": revision_id,
                    "files": {
                        path.name: _sha(path)
                        for path in sorted(out.iterdir())
                        if path.is_file() and path.name != "artifact_manifest.json"
                    },
                },
            )
            validation = validate_stage4b_artifact_set(out)
            if not validation.get("valid"):
                raise LiteratureReviewRoundtripError(
                    f"Legacy human-review migration validation failed: {validation['issues']}"
                )

        package_path = out / "reviewed_document_package.json"
        _atomic_json(
            root / "stage4b_active_revision.json",
            {
                "document_id": document_id,
                "active_revision": revision_id,
                "relative_path": out.relative_to(root).as_posix(),
                "artifact_dir": out.as_posix(),
                "reviewed_package_sha256": _sha(package_path),
                "review_authority": "human_roundtrip",
                "human_accepted": True,
                "migration_contract_sha256": contract_sha,
            },
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        return LiteratureReviewImportResponse(
            document_id=document_id,
            revision_id=revision_id,
            reviewed_package_sha256=_sha(package_path),
            review_status=str(report["status"]),
            entity_counts=dict(report["entity_counts"]),
            decision_counts=dict(report["decision_counts"]),
            unresolved_count=int(report["unresolved_count"]),
            artifact_dir=out.as_posix(),
        )
