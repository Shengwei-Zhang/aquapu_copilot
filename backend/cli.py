"""Unified AquaPU Copilot command-line interface."""

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path

from backend.core.config import Settings
from backend.domain.single_document_pipeline import (
    PIPELINE_STAGES,
    PipelineMode,
    PipelineStage,
    RealAPIBudget,
)
from backend.services.artifact_manifest import ArtifactManifestService
from backend.services.literature.human_review import (
    HumanReviewService,
)
from backend.services.literature.reporting import (
    PilotReportingService,
)
from backend.services.literature.route_validation import (
    RouteValidationService,
)
from backend.services.literature.single_document_pipeline import (
    SingleDocumentPipelineError,
    SingleDocumentPipelineService,
)


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    artifacts = ArtifactManifestService(settings)
    try:
        current_review = artifacts.resolve_path("human_review_template")
    except LookupError:
        current_review = settings.review_path(settings.pilot_review_template_name)
    try:
        extraction_review = artifacts.resolve_path("extraction_review")
    except LookupError:
        extraction_review = settings.review_path(settings.pilot_extraction_workbook_name)
    parser = argparse.ArgumentParser(prog="aquapu")
    root = parser.add_subparsers(dest="area", required=True)
    literature = root.add_parser("literature")
    literature_commands = literature.add_subparsers(
        dest="literature_command",
        required=True,
    )
    report = literature_commands.add_parser("report")
    report.add_argument(
        "--baseline",
        type=Path,
        default=settings.evaluation_path(settings.pilot_baseline_report_name),
    )
    process_one = literature_commands.add_parser("process-one")
    process_one.add_argument("--document-id", required=True)
    process_one.add_argument(
        "--manifest",
        type=Path,
        default=settings.heterogeneous_batch_manifest,
    )
    process_one.add_argument(
        "--mode",
        choices=[mode.value for mode in PipelineMode],
        default=PipelineMode.DRY_RUN.value,
    )
    process_one.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    process_one.add_argument(
        "--force-stage",
        choices=[stage.value for stage in PIPELINE_STAGES],
    )
    process_one.add_argument(
        "--start-stage",
        choices=[stage.value for stage in PIPELINE_STAGES],
    )
    process_one.add_argument(
        "--stop-after",
        choices=[stage.value for stage in PIPELINE_STAGES],
    )
    process_one.add_argument("--output-root", type=Path)
    process_one.add_argument(
        "--provider",
        choices=("auto", "mock", "deepseek"),
        default="auto",
    )
    process_one.add_argument("--allow-real-api", action="store_true")
    process_one.add_argument("--max-billable-calls", type=int)
    process_one.add_argument("--max-input-tokens", type=int)
    process_one.add_argument("--max-output-tokens", type=int)
    process_one.add_argument("--max-cost-usd", type=float)
    process_one.add_argument("--fail-on-warning", action="store_true")
    process_one.add_argument("--json-output", action="store_true")
    process_one.add_argument("--verbose", action="store_true")
    review = literature_commands.add_parser("review")
    review_commands = review.add_subparsers(
        dest="review_command",
        required=True,
    )
    export = review_commands.add_parser("export")
    export.add_argument(
        "--output",
        type=Path,
        default=settings.review_path(settings.pilot_review_template_name),
    )
    validate = review_commands.add_parser("validate")
    validate.add_argument(
        "--workbook",
        type=Path,
        default=current_review,
    )
    sync = review_commands.add_parser("sync")
    sync.add_argument(
        "--workbook",
        type=Path,
        default=current_review,
    )
    apply = review_commands.add_parser("apply")
    apply.add_argument(
        "--review-workbook",
        type=Path,
        default=current_review,
    )
    apply.add_argument(
        "--source-workbook",
        type=Path,
        default=extraction_review,
    )
    apply.add_argument(
        "--output",
        type=Path,
        default=settings.review_path(settings.pilot_review_approved_name),
    )
    apply.add_argument("--validate-only", action="store_true")
    apply_ai = review_commands.add_parser("apply-ai")
    apply_ai.add_argument(
        "--review-workbook",
        type=Path,
        default=settings.review_path("ai_review/pilot_human_review_gpt56_reviewed.xlsx"),
    )
    apply_ai.add_argument(
        "--source-workbook",
        type=Path,
        default=extraction_review,
    )
    apply_ai.add_argument(
        "--output",
        type=Path,
        default=settings.review_path("ai_review/unified_extraction_review_v3_1_1_ai_reviewed.xlsx"),
    )
    llm = root.add_parser("llm")
    llm_commands = llm.add_subparsers(dest="llm_command", required=True)
    route = llm_commands.add_parser("route")
    route_commands = route.add_subparsers(
        dest="route_command",
        required=True,
    )
    route_commands.add_parser("validate")
    artifact_commands = root.add_parser("artifacts").add_subparsers(
        dest="artifact_command",
        required=True,
    )
    artifact_commands.add_parser("list")
    resolve = artifact_commands.add_parser("resolve")
    resolve.add_argument("artifact_type")
    artifact_commands.add_parser("validate")
    root.add_parser("manifest")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    settings = Settings()
    args = build_parser(settings).parse_args(argv)
    if args.area == "literature" and args.literature_command == "report":
        snapshot = PilotReportingService(settings).generate(baseline_path=args.baseline)
        ArtifactManifestService(settings).write()
        print(
            "gold="
            f"{snapshot.report['acceptance']['gold_assertions_passed']}/"
            f"{snapshot.report['acceptance']['gold_assertions_total']}"
        )
        return 0
    if args.area == "literature" and args.literature_command == "process-one":
        return _process_one_command(args, settings)
    if args.area == "literature" and args.literature_command == "review":
        return _review_command(args, settings)
    if args.area == "llm" and args.llm_command == "route":
        csv_path, markdown_path = RouteValidationService(settings).export()
        ArtifactManifestService(settings).write()
        print(f"route_validation_csv={csv_path}")
        print(f"route_validation_markdown={markdown_path}")
        return 0
    if args.area == "artifacts":
        return _artifact_command(args, settings)
    if args.area == "manifest":
        print(f"artifact_manifest={ArtifactManifestService(settings).write()}")
        return 0
    return 2


def _process_one_command(
    args: argparse.Namespace,
    settings: Settings,
) -> int:
    mode = PipelineMode(args.mode)
    budget_values = (
        args.max_billable_calls,
        args.max_input_tokens,
        args.max_output_tokens,
    )
    budget = None
    if all(value is not None for value in budget_values):
        budget = RealAPIBudget(
            max_billable_calls=args.max_billable_calls,
            max_input_tokens=args.max_input_tokens,
            max_output_tokens=args.max_output_tokens,
            max_cost_usd=args.max_cost_usd,
        )
    elif any(value is not None for value in budget_values):
        message = "All three token/call budget limits are required together."
        if args.json_output:
            print(json.dumps({"status": "refused", "error": message}))
        else:
            print(message)
        return 2
    service = SingleDocumentPipelineService(
        settings,
        manifest_path=args.manifest,
        output_root=args.output_root,
    )
    try:
        result = service.run(
            document_id=args.document_id,
            mode=mode,
            resume=args.resume,
            force_stage=(PipelineStage(args.force_stage) if args.force_stage else None),
            start_stage=(PipelineStage(args.start_stage) if args.start_stage else None),
            stop_after=(PipelineStage(args.stop_after) if args.stop_after else None),
            provider=args.provider,
            allow_real_api=args.allow_real_api,
            budget=budget,
            fail_on_warning=args.fail_on_warning,
            verbose=args.verbose,
        )
    except (
        SingleDocumentPipelineError,
        FileNotFoundError,
        LookupError,
        ValueError,
    ) as exc:
        payload = {
            "status": "refused",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "real_api_calls": 0,
        }
        print(
            json.dumps(payload, ensure_ascii=False)
            if args.json_output
            else f"{type(exc).__name__}: {exc}"
        )
        return 2
    if args.json_output:
        print(result.model_dump_json(indent=2))
    else:
        print(f"document_id={result.document_id}")
        print(f"run_id={result.run_id}")
        print(f"status={result.status}")
        print(f"real_api_calls={result.real_api_calls}")
        for name, path in result.artifact_paths.items():
            print(f"{name}={path}")
    return 0 if result.status in {"planned", "completed", "stopped"} else 1


def _review_command(args: argparse.Namespace, settings: Settings) -> int:
    review_service = HumanReviewService(settings)
    if args.review_command == "export":
        packages = PilotReportingService(settings).load_packages()
        review_service.export(packages, args.output)
        ArtifactManifestService(settings).write()
        print(f"review_workbook={args.output}")
        return 0
    if args.review_command == "validate":
        rows = review_service.validate(args.workbook)
        output = settings.evaluation_path(settings.review_workbook_validation_name)
        with output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"review_validation={output}")
        return 0 if all(row["passed"] for row in rows) else 1
    if args.review_command == "sync":
        print(f"appended_review_log_rows={review_service.sync_log(args.workbook)}")
        return 0
    if args.review_command == "apply":
        if args.validate_only:
            result = review_service.validate_apply_readiness(args.review_workbook)
            print(json.dumps(result, ensure_ascii=False))
            return 0
        backup = review_service.apply(
            review_workbook=args.review_workbook,
            source_workbook=args.source_workbook,
            output=args.output,
        )
        ArtifactManifestService(settings).write()
        print(f"reviewed_workbook={args.output}")
        print(f"backup={backup}")
        return 0
    if args.review_command == "apply-ai":
        result = review_service.apply_ai(
            review_workbook=args.review_workbook,
            source_workbook=args.source_workbook,
            output=args.output,
        )
        ArtifactManifestService(settings).write()
        print(f"ai_reviewed_workbook={result['output']}")
        print(f"ai_review_metadata={result['metadata']}")
        print(f"ai_review_report={result['report']}")
        print(f"ai_review_followup_report={result['followup_report']}")
        print(f"heterogeneous_manifest={result['heterogeneous_manifest']}")
        print(f"heterogeneous_batch={result['heterogeneous_batch']}")
        return 0
    return 2


def _artifact_command(
    args: argparse.Namespace,
    settings: Settings,
) -> int:
    service = ArtifactManifestService(settings)
    if args.artifact_command == "list":
        for item in service.list_artifacts():
            print(f"{item.artifact_type}\t{item.status}\t{item.artifact_id}\t{item.path}")
        return 0
    if args.artifact_command == "resolve":
        print(service.resolve(args.artifact_type).model_dump_json(indent=2))
        return 0
    if args.artifact_command == "validate":
        rows = service.validate()
        output = settings.evaluation_path("artifact_manifest_validation.csv")
        with output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"manifest_validation={output}")
        return 0 if all(row["passed"] for row in rows) else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
