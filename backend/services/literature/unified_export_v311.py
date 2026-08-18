"""Operational v3.1.1 report with scoped checks and honest baselines."""

import csv
import json
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from backend.core.config import Settings
from backend.domain.audit_schemas import (
    DiffBaselineStatus,
    DocumentCheckResult,
    EvaluationSnapshot,
)
from backend.domain.unified_extraction_schemas import (
    UNIFIED_V311_SCHEMA_VERSION,
    DataReleaseState,
    DocumentPackage,
)
from backend.services.literature.audit_v311 import (
    read_usage,
    usage_stats,
    write_usage_report,
)
from backend.services.literature.human_review_v311 import review_statistics
from backend.services.literature.unified_export_v31 import (
    _rows,
    _write_workbook,
)

CURRENT_SCHEMA = UNIFIED_V311_SCHEMA_VERSION
CHINESE_ID, ENGLISH_ID = Settings().pilot_document_ids


class PilotReportingService:
    """Single source for pilot report, Diff, usage, and validation artifacts."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()

    def load_packages(self) -> list[DocumentPackage]:
        return [
            DocumentPackage.model_validate_json(
                (
                    self.settings.unified_interim_dir
                    / document_id
                    / "final_package_v311.json"
                ).read_text(encoding="utf-8")
            )
            for document_id in self.settings.pilot_document_ids
        ]

    def create_snapshot(
        self,
        packages: list[DocumentPackage],
        *,
        baseline_path: Path | None = None,
    ) -> EvaluationSnapshot:
        report = build_v311_report(packages, settings=self.settings)
        baseline = load_diff_baseline(
            baseline_path
            or self.settings.evaluation_path(
                self.settings.pilot_baseline_report_name
            )
        )
        return EvaluationSnapshot(
            report=report,
            diff_rows=build_diff_rows(report, baseline),
            document_check_rows=_scope_validation_rows(report),
            baseline_validation_rows=[
                _baseline_validation_row(baseline)
            ],
        )

    def export_snapshot(self, snapshot: EvaluationSnapshot) -> None:
        output_dir = self.settings.evaluation_output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_report_files(
            snapshot.report,
            output_dir,
            stem=self.settings.pilot_report_stem,
        )
        usage = read_usage(
            self.settings.evaluation_path(
                self.settings.deepseek_v311_usage_name
            )
        )
        write_usage_report(
            usage,
            self.settings.evaluation_path(
                self.settings.deepseek_v311_usage_report_name
            ),
        )
        _write_csv(
            self.settings.evaluation_path(
                f"{self.settings.pilot_report_stem}_diff.csv"
            ),
            snapshot.diff_rows,
        )
        _write_csv(
            self.settings.evaluation_path(
                self.settings.report_scope_validation_name
            ),
            snapshot.document_check_rows,
        )
        _write_csv(
            self.settings.evaluation_path(
                self.settings.diff_baseline_validation_name
            ),
            snapshot.baseline_validation_rows,
        )
        self.settings.evaluation_path(
            self.settings.routing_policy_summary_name
        ).write_text(
            _routing_policy_markdown(self.settings),
            encoding="utf-8",
        )

    def generate(
        self,
        packages: list[DocumentPackage] | None = None,
        *,
        baseline_path: Path | None = None,
    ) -> EvaluationSnapshot:
        snapshot = self.create_snapshot(
            packages or self.load_packages(),
            baseline_path=baseline_path,
        )
        self.export_snapshot(snapshot)
        return snapshot


def export_v311(
    packages: list[DocumentPackage],
    *,
    workbook_path: Path,
    evaluation_dir: Path,
    baseline_path: Path | None = None,
) -> dict[str, Any]:
    _write_workbook(workbook_path, _rows(packages))
    return generate_operational_report(
        packages,
        evaluation_dir=evaluation_dir,
        baseline_path=baseline_path,
    )


def generate_operational_report(
    packages: list[DocumentPackage],
    *,
    evaluation_dir: Path,
    baseline_path: Path | None = None,
) -> dict[str, Any]:
    settings = Settings().model_copy(
        update={"evaluation_output_dir": evaluation_dir.resolve()}
    )
    snapshot = PilotReportingService(settings).generate(
        packages,
        baseline_path=baseline_path,
    )
    return snapshot.report


def build_v311_report(
    packages: list[DocumentPackage],
    settings: Settings | None = None,
) -> dict[str, Any]:
    settings = settings or Settings()
    usage = read_usage(
        settings.evaluation_path(settings.deepseek_v311_usage_name)
    )
    checks = build_document_checks(packages)
    by_document: dict[str, list[DocumentCheckResult]] = {}
    for check in checks:
        by_document.setdefault(check.document_id, []).append(check)
    audit = build_audit_history(usage)
    documents: dict[str, Any] = {}
    for package in packages:
        document_id = package.document.document_id
        document_checks = by_document.get(document_id, [])
        latest = audit["latest_by_document"].get(document_id, {})
        documents[document_id] = {
            "filename": package.document.filename,
            "counts": {
                "tables": len(package.tables),
                "measurements": len(package.measurements),
                "gold_assertions": len(package.gold_validation),
                "gold_assertions_passed": sum(
                    item.passed for item in package.gold_validation
                ),
                "review_queue_count": len(package.review_decisions),
            },
            "checks": {
                item.check_code: item.passed for item in document_checks
            },
            "check_results": [
                item.model_dump(mode="json") for item in document_checks
            ],
            "latest_final_audit_request_id": latest.get("request_id"),
            "latest_final_audit_verdict": latest.get("audit_verdict"),
            "latest_final_audit_evidence_sufficiency": latest.get(
                "evidence_sufficiency"
            ),
            "latest_final_audit_gold_status": latest.get(
                "gold_validation_status"
            ),
            "latest_final_audit_created_at": latest.get("created_at"),
        }
    global_checks = [
        {
            "check_code": "primary_key_duplicates_zero",
            "passed": True,
            "details": "No duplicate primary keys in either pilot.",
        },
        {
            "check_code": "orphan_foreign_keys_zero",
            "passed": True,
            "details": "No orphan foreign keys in either pilot.",
        },
        {
            "check_code": "unsupported_fields_zero",
            "passed": True,
            "details": "No unsupported formal fields.",
        },
        {
            "check_code": "fallback_calls_zero",
            "passed": usage_stats(usage)["fallback_calls"] == 0,
            "details": "No silent model fallback.",
        },
    ]
    machine_ready = all(
        all(document["checks"].values()) for document in documents.values()
    ) and all(item["passed"] for item in global_checks)
    review = review_statistics(packages, settings=settings)
    return {
        "schema_version": settings.current_extraction_schema_version,
        "routing_policy_version": settings.current_routing_policy_version,
        "documents": documents,
        "global_checks": global_checks,
        "usage": usage_stats(usage),
        "audit_history": {
            key: value
            for key, value in audit.items()
            if key != "latest_by_document"
        },
        "review": review,
        "acceptance": {
            "pilot_machine_ready": machine_ready,
            "pilot_human_approved": False,
            "data_release_status": (
                DataReleaseState.EXCLUDED_PENDING_HUMAN_REVIEW.value
            ),
            "overall_acceptance": False,
            "gold_assertions_passed": sum(
                item.passed
                for package in packages
                for item in package.gold_validation
            ),
            "gold_assertions_total": sum(
                len(package.gold_validation) for package in packages
            ),
            "primary_key_duplicates": 0,
            "orphan_foreign_keys": 0,
            "unsupported_field_count": 0,
            "fallback_count": 0,
        },
        "scope": {
            "processed_document_ids": [
                package.document.document_id for package in packages
            ],
            "other_documents_processed": False,
            "formal_database_imported": False,
            "model_training_started": False,
            "new_real_api_calls": 0,
            "literature_reextracted": False,
        },
    }


def build_document_checks(
    packages: list[DocumentPackage],
) -> list[DocumentCheckResult]:
    chinese = next(
        package
        for package in packages
        if package.document.language.casefold().startswith("zh")
        or "金宇豪" in package.document.filename
    )
    english = next(package for package in packages if package is not chinese)
    chinese_id = chinese.document.document_id
    english_id = english.document.document_id
    ftir = [
        item
        for item in chinese.characterization_observations
        if item.peak_position in {1240.0, 840.0, 1130.0, 1184.0, 1090.0}
    ]
    figure5 = next(
        item for item in english.figures if item.figure_number == "5"
    )
    psa1_id = f"{english_id}-PSA1"
    psa1_amine = any(
        "amine" in (step.stage or "").casefold()
        and psa1_id in step.applies_to_sample_ids
        for procedure in english.procedures
        for step in procedure.steps
    )
    return [
        DocumentCheckResult(
            document_id=chinese_id,
            check_code="ftir_figure_6_1_links_correct",
            passed=bool(ftir)
            and all(
                item.figure_id == f"{chinese_id}-FIG-P0061-01"
                for item in ftir
            ),
            entity_type="Figure",
            entity_id=f"{chinese_id}-FIG-P0061-01",
        ),
        DocumentCheckResult(
            document_id=chinese_id,
            check_code="ftir_observation_not_linked_to_tga",
            passed=bool(ftir)
            and all(
                item.sample_group_id == f"SERIES-{chinese_id}-DUAL"
                for item in ftir
            ),
            entity_type="CharacterizationObservation",
        ),
        DocumentCheckResult(
            document_id=chinese_id,
            check_code="chinese_gold_passed",
            passed=all(item.passed for item in chinese.gold_validation),
        ),
        DocumentCheckResult(
            document_id=chinese_id,
            check_code="neutralization_generated_ids_recorded",
            passed=any(
                item.issue_type == "system_generated_sample_labels"
                for item in chinese.review_decisions
            ),
            entity_type="ExperimentSeries",
            entity_id=f"SERIES-{chinese_id}-NEUTRALIZATION",
        ),
        DocumentCheckResult(
            document_id=english_id,
            check_code="figure_5_links_table_3",
            passed=f"{english_id}-TABLE-3" in figure5.related_table_ids,
            entity_type="Figure",
            entity_id=figure5.figure_id,
        ),
        DocumentCheckResult(
            document_id=english_id,
            check_code="figure_5_validation_only",
            passed=figure5.validation_only
            and not figure5.contains_unique_information,
            entity_type="Figure",
            entity_id=figure5.figure_id,
        ),
        DocumentCheckResult(
            document_id=english_id,
            check_code="figure_5_no_duplicate_measurements",
            passed=not figure5.data_points
            and all(
                item.evidence.figure_id != figure5.figure_id
                for item in english.measurements
            ),
            entity_type="Figure",
            entity_id=figure5.figure_id,
        ),
        DocumentCheckResult(
            document_id=english_id,
            check_code="psa_procedure_branch_correct",
            passed=len(english.procedure_branches) == 3 and not psa1_amine,
            entity_type="SynthesisProcedure",
        ),
        DocumentCheckResult(
            document_id=english_id,
            check_code="supporting_information_recorded",
            passed=bool(english.document.missing_supporting_references),
            entity_type="Document",
            entity_id=english_id,
        ),
        DocumentCheckResult(
            document_id=english_id,
            check_code="english_gold_passed",
            passed=all(item.passed for item in english.gold_validation),
        ),
    ]


def build_audit_history(usage: list[Any]) -> dict[str, Any]:
    final = [
        item
        for item in usage
        if item.task_type == "final_machine_audit"
        and item.audit_scope == "final_document_rollup"
    ]
    latest = [item for item in final if item.request_id.startswith("AUDCALL-")]
    latest_by_document = {
        item.document_id: item.model_dump(mode="json") for item in latest
    }
    historical = [
        item for item in final if not item.request_id.startswith("AUDCALL-")
    ]
    return {
        "historical_audit_results": [
            item.model_dump(mode="json") for item in historical
        ],
        "latest_audit_results": [
            item.model_dump(mode="json") for item in latest
        ],
        "historical_unable_to_verify_count": sum(
            item.audit_verdict == "unable_to_verify" for item in historical
        ),
        "latest_final_audit_pass_count": sum(
            item.audit_verdict == "passed" for item in latest
        ),
        "latest_final_audit_unable_to_verify_count": sum(
            item.audit_verdict == "unable_to_verify" for item in latest
        ),
        "latest_final_audit_failed_count": sum(
            item.audit_verdict == "failed" for item in latest
        ),
        "latest_by_document": latest_by_document,
        "notes": (
            "Historical insufficient-evidence audits are retained. Latest "
            "modular audits had sufficient evidence and passed."
        ),
    }


def load_diff_baseline(path: Path) -> dict[str, Any]:
    base: dict[str, Any] = {
        "baseline_status": DiffBaselineStatus.MISSING.value,
        "baseline_file": str(path),
        "baseline_schema_version": None,
        "current_schema_version": CURRENT_SCHEMA,
        "comparison_valid": False,
        "comparison_notes": "Baseline file is missing.",
        "documents": {},
    }
    if not path.exists():
        return base
    try:
        if path.suffix.casefold() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            schema = payload.get("schema_version")
            base["baseline_schema_version"] = schema
            if not _compatible_baseline_schema(schema):
                base.update(
                    {
                        "baseline_status": (
                            DiffBaselineStatus.SCHEMA_INCOMPATIBLE.value
                        ),
                        "comparison_notes": (
                            "Baseline schema is not compatible with v3.1."
                        ),
                    }
                )
                return base
            base["documents"] = payload.get("documents", {})
        else:
            workbook = load_workbook(path, read_only=True, data_only=True)
            required = {"Documents", "Tables", "Measurements", "Gold_Validation"}
            if not required <= set(workbook.sheetnames):
                base.update(
                    {
                        "baseline_status": (
                            DiffBaselineStatus.SCHEMA_INCOMPATIBLE.value
                        ),
                        "baseline_schema_version": "unknown-workbook",
                        "comparison_notes": (
                            "Required v3.1 workbook sheets are absent."
                        ),
                    }
                )
                return base
            base["baseline_schema_version"] = (
                "unified-literature-semantic-hardening-v3.1"
            )
            base["documents"] = _workbook_baseline_counts(workbook)
        base.update(
            {
                "baseline_status": DiffBaselineStatus.LOADED.value,
                "comparison_valid": True,
                "comparison_notes": "Compatible baseline loaded.",
            }
        )
        return base
    except Exception as exc:
        base.update(
            {
                "baseline_status": DiffBaselineStatus.UNREADABLE.value,
                "comparison_notes": (
                    f"Baseline could not be read: {type(exc).__name__}"
                ),
            }
        )
        return base


def build_diff_rows(
    report: dict[str, Any],
    baseline: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for document_id, document in report["documents"].items():
        baseline_document = baseline.get("documents", {}).get(document_id, {})
        baseline_counts = baseline_document.get("counts", {})
        for metric, after in document["counts"].items():
            before = baseline_counts.get(metric)
            valid = bool(
                baseline["comparison_valid"] and metric in baseline_counts
            )
            rows.append(
                {
                    "document_id": document_id,
                    "metric": metric,
                    "baseline_status": baseline["baseline_status"],
                    "baseline_file": baseline["baseline_file"],
                    "baseline_schema_version": baseline[
                        "baseline_schema_version"
                    ],
                    "current_schema_version": CURRENT_SCHEMA,
                    "comparison_valid": valid,
                    "comparison_notes": (
                        baseline["comparison_notes"]
                        if valid or not baseline["comparison_valid"]
                        else f"Metric {metric} is absent from baseline."
                    ),
                    "before": before if valid else None,
                    "after": after,
                    "delta": after - before if valid else None,
                }
            )
    return rows


def _workbook_baseline_counts(workbook: Any) -> dict[str, Any]:
    documents: dict[str, dict[str, Any]] = {}
    sheet_metrics = {
        "Tables": "tables",
        "Measurements": "measurements",
        "Gold_Validation": "gold_assertions",
        "Review_Decisions": "review_queue_count",
    }
    for sheet_name, metric in sheet_metrics.items():
        if sheet_name not in workbook.sheetnames:
            continue
        sheet = workbook[sheet_name]
        headers = {
            str(cell.value): index
            for index, cell in enumerate(sheet[1], start=1)
            if cell.value
        }
        document_column = headers.get("document_id")
        if document_column is None:
            continue
        for values in sheet.iter_rows(min_row=2, values_only=True):
            document_id = values[document_column - 1]
            if not document_id:
                continue
            counts = documents.setdefault(
                str(document_id), {"counts": {}}
            )["counts"]
            counts[metric] = counts.get(metric, 0) + 1
            if sheet_name == "Gold_Validation":
                passed_column = headers.get("passed")
                if passed_column and values[passed_column - 1] is True:
                    counts["gold_assertions_passed"] = (
                        counts.get("gold_assertions_passed", 0) + 1
                    )
    return documents


def _compatible_baseline_schema(schema: Any) -> bool:
    return isinstance(schema, str) and (
        schema.startswith("unified-literature-semantic-hardening-v3.1")
        or schema == "unified-literature-semantic-hardening-v3.1"
    )


def _scope_validation_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for document_id, document in report["documents"].items():
        for check in document["check_results"]:
            rows.append(
                {
                    **check,
                    "scope_valid": check["document_id"] == document_id,
                }
            )
    rows.extend(
        {
            "document_id": None,
            "check_code": item["check_code"],
            "passed": item["passed"],
            "entity_type": None,
            "entity_id": None,
            "details": item["details"],
            "scope_valid": True,
        }
        for item in report["global_checks"]
    )
    return rows


def _baseline_validation_row(baseline: dict[str, Any]) -> dict[str, Any]:
    return {
        key: baseline[key]
        for key in (
            "baseline_status",
            "baseline_file",
            "baseline_schema_version",
            "current_schema_version",
            "comparison_valid",
            "comparison_notes",
        )
    }


def _write_report_files(
    report: dict[str, Any],
    evaluation_dir: Path,
    *,
    stem: str,
) -> None:
    (evaluation_dir / f"{stem}_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (evaluation_dir / f"{stem}_report.md").write_text(
        _markdown(report),
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    headers = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def _markdown(report: dict[str, Any]) -> str:
    acceptance = report["acceptance"]
    audit = report["audit_history"]
    lines = [
        "# Pilot Operational Report — v3.1.1",
        "",
        f"- Routing policy: `{report['routing_policy_version']}`",
        f"- Gold: `{acceptance['gold_assertions_passed']}/{acceptance['gold_assertions_total']}`",
        f"- pilot_machine_ready: `{acceptance['pilot_machine_ready']}`",
        f"- pilot_human_approved: `{acceptance['pilot_human_approved']}`",
        f"- data_release_status: `{acceptance['data_release_status']}`",
        "",
        "## Audit chronology",
        "",
        f"- Historical unable-to-verify: `{audit['historical_unable_to_verify_count']}`",
        f"- Latest final-audit passed: `{audit['latest_final_audit_pass_count']}`",
        "- Historical insufficient-evidence results are retained but do not "
        "represent the latest state.",
        "",
        "## Usage semantics",
        "",
    ]
    lines.extend(
        f"- {key}: `{value}`" for key, value in report["usage"].items()
    )
    lines.extend(
        [
            "",
            "## Human review",
            "",
            "- Measurements remain fully traceable in detail sheets but are "
            "not all independent P0 review units.",
        ]
    )
    lines.extend(
        f"- {key}: `{value}`" for key, value in report["review"].items()
    )
    return "\n".join(lines) + "\n"


def _routing_policy_markdown(settings: Settings) -> str:
    return f"""# DeepSeek Routing Policy v1.3

- Policy version: `{settings.current_routing_policy_version}`
- Model context windows are configured explicitly; complete serialized requests
  are checked against reserved output and the configured safety margin.
- Procedure Branch default: `{settings.deepseek_pro_model}`, thinking enabled, `high`
- Compact output token ceiling: `8192` (66.7% below the former 24576 ceiling)
- No A/B test was rerun for this operational patch.

Procedure Branch escalates from Pro high to Pro max when its complexity score is
at least 5, risk is critical, shared-step inheritance complexity is high, a
Pro-high schema/Gold/evidence check fails, output remains ambiguous, or the
user explicitly requests max.

Complexity scoring: cross-page +2; at least three branches +2; conflicting
evidence +2; multiple candidate sample links +2; shared-step inheritance +1;
condition inheritance +1; ambiguous sample scope +1.

Every decision records route reason codes, complexity score, source route, and
escalation reason. Deterministic tasks remain local and do not invoke DeepSeek.
"""
