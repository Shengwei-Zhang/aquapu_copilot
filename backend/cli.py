"""Unified AquaPU Copilot command-line interface."""

import argparse
import csv
import json
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path

from backend.core.config import PathResolver, Settings
from backend.domain.single_document_pipeline import (
    PIPELINE_STAGES,
    PipelineMode,
    PipelineStage,
    RealAPIBudget,
)
from backend.services.artifact_manifest import ArtifactManifestService
from backend.services.literature.corpus_inventory import (
    inventory_corpus,
)
from backend.services.literature.corpus_inventory import (
    parse_one as parse_v2_one,
)
from backend.services.literature.corpus_manifest import (
    load_literature_v2_config,
    validate_manifest,
)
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
from backend.services.literature.stage2_pipeline import (
    Stage2BlockedError,
    Stage2PipelineService,
)
from backend.services.literature.stage3a_pipeline import (
    Stage3ABlockedError,
    Stage3APipelineService,
)
from backend.services.literature.stage3b_pipeline import (
    Stage3BBlockedError,
    Stage3BPipelineService,
)
from backend.services.literature.stage3c_pipeline import (
    Stage3CBlockedError,
    Stage3CPipelineService,
)
from backend.services.literature.stage4a2_pipeline import (
    Stage4A2BlockedError,
    Stage4A2PipelineService,
)
from backend.services.literature.stage4a_pipeline import (
    Stage4ABlockedError,
    Stage4APipelineService,
)
from backend.services.literature.stage4b1_pipeline import Stage4B1PipelineService


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    artifacts = ArtifactManifestService(settings)
    current_review = settings.review_path(settings.pilot_review_template_name)
    extraction_review = settings.review_path(settings.pilot_extraction_workbook_name)
    if artifacts.manifest_path.is_file():
        with suppress(LookupError):
            current_review = artifacts.resolve_path("human_review_template")
        with suppress(LookupError):
            extraction_review = artifacts.resolve_path("extraction_review")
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
    corpus = literature_commands.add_parser("corpus")
    corpus_commands = corpus.add_subparsers(
        dest="corpus_command",
        required=True,
    )
    validate_manifest_command = corpus_commands.add_parser("validate-manifest")
    validate_manifest_command.add_argument(
        "--manifest",
        type=Path,
        default=settings.literature_v2_manifest_path,
    )
    validate_manifest_command.add_argument("--json-output", action="store_true")
    inventory = corpus_commands.add_parser("inventory")
    inventory.add_argument(
        "--manifest",
        type=Path,
        default=settings.literature_v2_manifest_path,
    )
    inventory.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    inventory.add_argument("--json-output", action="store_true")
    parse_one_v2 = corpus_commands.add_parser("parse-one")
    parse_one_v2.add_argument(
        "--manifest",
        type=Path,
        default=settings.literature_v2_manifest_path,
    )
    parse_one_v2.add_argument("--document-id", required=True)
    parse_one_v2.add_argument(
        "--mode",
        choices=("dry-run", "mock-local", "real"),
        default="dry-run",
    )
    parse_one_v2.add_argument("--json-output", action="store_true")
    for command_name in ("profile-one", "classify-one"):
        stage2 = corpus_commands.add_parser(command_name)
        stage2.add_argument(
            "--manifest",
            type=Path,
            default=settings.literature_v2_manifest_path,
        )
        stage2.add_argument("--document-id", required=True)
        stage2.add_argument(
            "--mode",
            choices=("dry-run", "mock-local", "real"),
            default="dry-run",
        )
        stage2.add_argument(
            "--resume",
            action=argparse.BooleanOptionalAction,
            default=True,
        )
        stage2.add_argument("--allow-real-api", action="store_true")
        stage2.add_argument("--max-billable-calls", type=int)
        stage2.add_argument("--max-input-tokens", type=int)
        stage2.add_argument("--max-output-tokens", type=int)
        stage2.add_argument("--json-output", action="store_true")
    stage2_report = corpus_commands.add_parser("stage2-report")
    stage2_report.add_argument("--document-id", required=True)
    stage2_report.add_argument(
        "--mode",
        choices=("mock-local", "real"),
        default="mock-local",
    )
    stage2_report.add_argument("--json-output", action="store_true")
    stage2_pilot = corpus_commands.add_parser("stage2-pilot-one")
    stage2_pilot.add_argument(
        "--manifest",
        type=Path,
        default=settings.literature_v2_manifest_path,
    )
    stage2_pilot.add_argument("--document-id", required=True)
    stage2_pilot.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    stage2_pilot.add_argument("--allow-real-api", action="store_true")
    stage2_pilot.add_argument("--max-billable-calls", type=int, required=True)
    stage2_pilot.add_argument("--max-input-tokens", type=int, required=True)
    stage2_pilot.add_argument("--max-output-tokens", type=int, required=True)
    stage2_pilot.add_argument("--json-output", action="store_true")
    stage3a = corpus_commands.add_parser("stage3a-one")
    stage3a.add_argument("--document-id", required=True)
    stage3a.add_argument(
        "--mode",
        choices=("dry-run", "mock-local", "real"),
        default="dry-run",
    )
    stage3a.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    stage3a.add_argument("--allow-real-api", action="store_true")
    stage3a.add_argument("--max-billable-calls", type=int)
    stage3a.add_argument("--max-input-tokens", type=int)
    stage3a.add_argument("--max-output-tokens", type=int)
    stage3a.add_argument("--json-output", action="store_true")
    stage3a_pilot = corpus_commands.add_parser("stage3a-pilot-one")
    stage3a_pilot.add_argument("--document-id", required=True)
    stage3a_pilot.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    stage3a_pilot.add_argument("--allow-real-api", action="store_true")
    stage3a_pilot.add_argument("--max-billable-calls", type=int, required=True)
    stage3a_pilot.add_argument("--max-input-tokens", type=int, required=True)
    stage3a_pilot.add_argument("--max-output-tokens", type=int, required=True)
    stage3a_pilot.add_argument("--json-output", action="store_true")
    stage3a_report = corpus_commands.add_parser("stage3a-report")
    stage3a_report.add_argument("--document-id", required=True)
    stage3a_report.add_argument(
        "--mode",
        choices=("mock-local", "real"),
        default="mock-local",
    )
    stage3a_report.add_argument("--json-output", action="store_true")
    stage3b = corpus_commands.add_parser("stage3b-one")
    stage3b.add_argument("--document-id", required=True)
    stage3b.add_argument(
        "--mode",
        choices=("dry-run", "mock-local", "real"),
        default="dry-run",
    )
    stage3b.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    stage3b.add_argument("--allow-real-api", action="store_true")
    stage3b.add_argument("--max-billable-calls", type=int)
    stage3b.add_argument("--max-input-tokens", type=int)
    stage3b.add_argument("--max-output-tokens", type=int)
    stage3b.add_argument("--json-output", action="store_true")
    stage3b_pilot = corpus_commands.add_parser("stage3b-pilot-one")
    stage3b_pilot.add_argument("--document-id", required=True)
    stage3b_pilot.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    stage3b_pilot.add_argument("--allow-real-api", action="store_true")
    stage3b_pilot.add_argument("--max-billable-calls", type=int, required=True)
    stage3b_pilot.add_argument("--max-input-tokens", type=int, required=True)
    stage3b_pilot.add_argument("--max-output-tokens", type=int, required=True)
    stage3b_pilot.add_argument("--json-output", action="store_true")
    stage3b_report = corpus_commands.add_parser("stage3b-report")
    stage3b_report.add_argument("--document-id", required=True)
    stage3b_report.add_argument(
        "--mode",
        choices=("mock-local", "real"),
        default="mock-local",
    )
    stage3b_report.add_argument("--json-output", action="store_true")
    stage3c = corpus_commands.add_parser("stage3c-one")
    stage3c.add_argument("--document-id", required=True)
    stage3c.add_argument(
        "--mode",
        choices=("dry-run", "mock-local", "real"),
        default="dry-run",
    )
    stage3c.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    stage3c.add_argument("--allow-real-api", action="store_true")
    stage3c.add_argument("--max-billable-calls", type=int)
    stage3c.add_argument("--max-input-tokens", type=int)
    stage3c.add_argument("--max-output-tokens", type=int)
    stage3c.add_argument("--json-output", action="store_true")
    stage3c_pilot = corpus_commands.add_parser("stage3c-pilot-one")
    stage3c_pilot.add_argument("--document-id", required=True)
    stage3c_pilot.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    stage3c_pilot.add_argument("--allow-real-api", action="store_true")
    stage3c_pilot.add_argument("--max-billable-calls", type=int, required=True)
    stage3c_pilot.add_argument("--max-input-tokens", type=int, required=True)
    stage3c_pilot.add_argument("--max-output-tokens", type=int, required=True)
    stage3c_pilot.add_argument("--json-output", action="store_true")
    stage3c_report = corpus_commands.add_parser("stage3c-report")
    stage3c_report.add_argument("--document-id", required=True)
    stage3c_report.add_argument(
        "--mode",
        choices=("mock-local", "real"),
        default="mock-local",
    )
    stage3c_report.add_argument("--json-output", action="store_true")
    stage4b1 = corpus_commands.add_parser("stage4b1-one")
    stage4b1.add_argument("--document-id", required=True)
    stage4b1.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    stage4b1.add_argument("--allow-real-api", action="store_true")
    stage4b1.add_argument("--skip-llm-review", action="store_true")
    stage4b1.add_argument(
        "--stop-after-stage3a",
        action="store_true",
        help="Complete and validate Stage 3A, write a zero-call downstream plan, then stop.",
    )
    stage4b1.add_argument(
        "--deterministic-llm-review",
        action="store_true",
        help="Force offline deterministic suggestions (provider_calls=0)",
    )
    stage4b1.add_argument("--json-output", action="store_true")
    stage4b1_resume = corpus_commands.add_parser("stage4b1-resume-check")
    stage4b1_resume.add_argument("--document-id", required=True)
    stage4b1_resume.add_argument("--json-output", action="store_true")
    review = literature_commands.add_parser("review")
    review_commands = review.add_subparsers(
        dest="review_command",
        required=True,
    )
    export = review_commands.add_parser("export")
    export.add_argument(
        "--scope",
        choices=("pilot", "corpus-v2"),
        default="pilot",
    )
    export.add_argument(
        "--document-id",
        help="Required when --scope corpus-v2",
    )
    export.add_argument(
        "--mode",
        choices=("mock-local", "real"),
        default="real",
    )
    export.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional workbook path; corpus-v2 defaults under stage4a output dir",
    )
    validate = review_commands.add_parser("validate")
    validate.add_argument(
        "--scope",
        choices=("pilot", "corpus-v2"),
        default="pilot",
    )
    validate.add_argument(
        "--document-id",
        help="Required when --scope corpus-v2",
    )
    validate.add_argument(
        "--mode",
        choices=("mock-local", "real"),
        default="real",
    )
    validate.add_argument(
        "--workbook",
        type=Path,
        default=None,
    )
    import_review = review_commands.add_parser("import")
    import_review.add_argument(
        "--scope",
        choices=("corpus-v2",),
        required=True,
    )
    import_review.add_argument("--document-id", required=True)
    import_review.add_argument(
        "--mode",
        choices=("mock-local", "real"),
        default="real",
    )
    import_review.add_argument("--workbook", type=Path, required=True)
    import_review.add_argument("--json-output", action="store_true")
    reconcile = review_commands.add_parser("reconcile")
    reconcile.add_argument(
        "--scope",
        choices=("corpus-v2",),
        required=True,
    )
    reconcile.add_argument("--document-id", required=True)
    reconcile.add_argument(
        "--mode",
        choices=("mock-local", "real"),
        default="real",
    )
    reconcile.add_argument(
        "--skip-stage3a-repair",
        action="store_true",
        help="Skip Stage 3A candidate_id repair (reconciliation only)",
    )
    reconcile.add_argument("--json-output", action="store_true")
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
    if args.area == "literature" and args.literature_command == "corpus":
        return _corpus_command(args, settings)
    if args.area == "literature" and args.literature_command == "review":
        return _review_command(args, settings)
    if args.area == "llm" and args.llm_command == "route":
        csv_path, markdown_path = RouteValidationService(settings).export()
        print(f"route_validation_csv={csv_path}")
        print(f"route_validation_markdown={markdown_path}")
        return 0
    if args.area == "artifacts":
        return _artifact_command(args, settings)
    if args.area == "manifest":
        print(f"artifact_manifest={ArtifactManifestService(settings).write()}")
        return 0
    return 2


def _corpus_command(args: argparse.Namespace, settings: Settings) -> int:
    resolver = PathResolver(settings.project_root)
    manifest_path = resolver.resolve(
        getattr(args, "manifest", settings.literature_v2_manifest_path)
    )
    try:
        if args.corpus_command == "validate-manifest":
            config = load_literature_v2_config(settings.literature_v2_config)
            report, _ = validate_manifest(
                manifest_path=manifest_path,
                corpus_root=settings.literature_v2_corpus_root,
                config=config,
                project_root=settings.project_root,
            )
            if args.json_output:
                print(report.model_dump_json(indent=2))
            else:
                print(f"manifest={report.manifest_path}")
                print(f"valid={str(report.valid).lower()}")
                print(f"entries={report.entry_count}")
                print(f"issues={len(report.issues)}")
                for issue in report.issues:
                    print(f"{issue.code}: {issue.message}")
            return 0 if report.valid else 1
        if args.corpus_command == "inventory":
            inventory_result = inventory_corpus(
                settings=settings,
                manifest_path=manifest_path,
                dry_run=args.dry_run,
            )
            if args.json_output:
                print(
                    json.dumps(
                        inventory_result.json_payload(settings.project_root),
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                print(f"corpus={inventory_result.summary.corpus_name}")
                print(f"entries={inventory_result.summary.total_entries}")
                print(f"proposed_entries={inventory_result.summary.proposed_entries}")
                print(f"duplicates={inventory_result.summary.duplicate_entries}")
                print(f"proposed_manifest={inventory_result.proposed_manifest_path}")
                print(f"diff_report={inventory_result.diff_report_path}")
            return 0
        if args.corpus_command == "parse-one":
            parse_result = parse_v2_one(
                settings=settings,
                manifest_path=manifest_path,
                document_id=args.document_id,
                mode=args.mode,
            )
            if args.json_output:
                print(
                    json.dumps(
                        parse_result.json_payload(settings.project_root),
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                payload = parse_result.json_payload(settings.project_root)
                for key, value in payload.items():
                    print(f"{key}={value}")
            return 0 if parse_result.artifact.summary.status.value != "failed" else 1
        if args.corpus_command in {
            "profile-one",
            "classify-one",
            "stage2-pilot-one",
        }:
            budget = _stage2_budget(args)
            is_pilot = args.corpus_command == "stage2-pilot-one"
            result = Stage2PipelineService(settings).run(
                manifest_path=manifest_path,
                document_id=args.document_id,
                mode="real" if is_pilot else args.mode,
                stop_after=(
                    "profile" if args.corpus_command == "profile-one" else "classification"
                ),
                resume=args.resume,
                allow_real_api=args.allow_real_api,
                budget=budget,
            )
            payload = result.json_payload(settings.project_root)
            if args.json_output:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                for key, value in payload.items():
                    print(f"{key}={value}")
            return 0 if result.report.status not in {"blocked", "failed"} else 1
        if args.corpus_command == "stage2-report":
            result = Stage2PipelineService(settings).load_report(
                args.document_id,
                args.mode,
            )
            payload = result.json_payload(settings.project_root)
            if args.json_output:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                for key, value in payload.items():
                    print(f"{key}={value}")
            return 0
        if args.corpus_command in {"stage3a-one", "stage3a-pilot-one"}:
            budget = _stage2_budget(args)
            is_pilot = args.corpus_command == "stage3a-pilot-one"
            stage3a_result = Stage3APipelineService(settings).run(
                document_id=args.document_id,
                mode="real" if is_pilot else args.mode,
                resume=args.resume,
                allow_real_api=args.allow_real_api,
                budget=budget,
            )
            payload = stage3a_result.json_payload(settings.project_root)
            if args.json_output:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                for key, value in payload.items():
                    print(f"{key}={value}")
            return 0 if stage3a_result.report.status not in {"blocked", "failed"} else 1
        if args.corpus_command == "stage3a-report":
            stage3a_result = Stage3APipelineService(settings).load_report(
                args.document_id,
                args.mode,
            )
            payload = stage3a_result.json_payload(settings.project_root)
            if args.json_output:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                for key, value in payload.items():
                    print(f"{key}={value}")
            return 0
        if args.corpus_command in {"stage3b-one", "stage3b-pilot-one"}:
            budget = _stage2_budget(args)
            is_pilot = args.corpus_command == "stage3b-pilot-one"
            stage3b_result = Stage3BPipelineService(settings).run(
                document_id=args.document_id,
                mode="real" if is_pilot else args.mode,
                resume=args.resume,
                allow_real_api=args.allow_real_api,
                budget=budget,
            )
            payload = stage3b_result.json_payload(settings.project_root)
            if args.json_output:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                for key, value in payload.items():
                    print(f"{key}={value}")
            return 0 if stage3b_result.report.status not in {"blocked", "failed"} else 1
        if args.corpus_command == "stage3b-report":
            stage3b_result = Stage3BPipelineService(settings).load_report(
                args.document_id,
                args.mode,
            )
            payload = stage3b_result.json_payload(settings.project_root)
            if args.json_output:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                for key, value in payload.items():
                    print(f"{key}={value}")
            return 0
        if args.corpus_command in {"stage3c-one", "stage3c-pilot-one"}:
            budget = _stage2_budget(args)
            is_pilot = args.corpus_command == "stage3c-pilot-one"
            stage3c_result = Stage3CPipelineService(settings).run(
                document_id=args.document_id,
                mode="real" if is_pilot else args.mode,
                resume=args.resume,
                allow_real_api=args.allow_real_api,
                budget=budget,
            )
            payload = stage3c_result.json_payload(settings.project_root)
            if args.json_output:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                for key, value in payload.items():
                    print(f"{key}={value}")
            return 0 if stage3c_result.report.status not in {"blocked", "failed"} else 1
        if args.corpus_command == "stage3c-report":
            stage3c_result = Stage3CPipelineService(settings).load_report(
                args.document_id,
                args.mode,
            )
            payload = stage3c_result.json_payload(settings.project_root)
            if args.json_output:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                for key, value in payload.items():
                    print(f"{key}={value}")
            return 0
        if args.corpus_command == "stage4b1-one":
            # Real API also requires AQUAPU_ALLOW_REAL_API in environment/settings.
            stage4b1_report = Stage4B1PipelineService(settings).run(
                document_id=args.document_id,
                resume=args.resume,
                allow_real_api=args.allow_real_api,
                skip_llm_review=args.skip_llm_review,
                use_real_llm_review=not args.deterministic_llm_review,
                stop_after_stage3a=args.stop_after_stage3a,
            )
            payload = stage4b1_report.model_dump(mode="json")
            if args.json_output:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                for key, value in payload.items():
                    print(f"{key}={value}")
            return 0 if stage4b1_report.status in {"completed", "partial"} else 1
        if args.corpus_command == "stage4b1-resume-check":
            stage4b1_report = Stage4B1PipelineService(settings).resume_check(
                args.document_id
            )
            payload = stage4b1_report.model_dump(mode="json")
            if args.json_output:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                for key, value in payload.items():
                    print(f"{key}={value}")
            ok = (
                stage4b1_report.resumed
                and (stage4b1_report.resume_new_billable_calls or 0) == 0
                and stage4b1_report.status in {"completed", "partial"}
            )
            return 0 if ok else 1
    except (
        FileNotFoundError,
        OSError,
        ValueError,
        Stage2BlockedError,
        Stage3ABlockedError,
        Stage3BBlockedError,
        Stage3CBlockedError,
    ) as exc:
        payload = {
            "status": "refused",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "provider_calls": 0,
            "database_writes": 0,
        }
        if getattr(args, "json_output", False):
            print(json.dumps(payload, ensure_ascii=False))
        else:
            print(f"{type(exc).__name__}: {exc}")
        return 2
    return 2


def _stage2_budget(args: argparse.Namespace) -> RealAPIBudget | None:
    values = (
        args.max_billable_calls,
        args.max_input_tokens,
        args.max_output_tokens,
    )
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError(
            "Stage 2 real mode requires max-billable-calls, "
            "max-input-tokens, and max-output-tokens together."
        )
    return RealAPIBudget(
        max_billable_calls=args.max_billable_calls,
        max_input_tokens=args.max_input_tokens,
        max_output_tokens=args.max_output_tokens,
    )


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
    if getattr(args, "scope", "pilot") == "corpus-v2":
        return _review_corpus_v2_command(args, settings)
    review_service = HumanReviewService(settings)
    if args.review_command == "export":
        output = args.output or settings.review_path(settings.pilot_review_template_name)
        packages = PilotReportingService(settings).load_packages()
        review_service.export(packages, output)
        ArtifactManifestService(settings).write()
        print(f"review_workbook={output}")
        return 0
    if args.review_command == "validate":
        workbook = args.workbook or settings.review_path(settings.pilot_review_template_name)
        rows = review_service.validate(workbook)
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


def _review_corpus_v2_command(args: argparse.Namespace, settings: Settings) -> int:
    service = Stage4APipelineService(settings)
    if not args.document_id:
        print("error=--document-id is required for --scope corpus-v2")
        return 2
    try:
        if args.review_command == "export":
            report = service.export(
                document_id=args.document_id,
                mode=args.mode,
                output=args.output,
            )
            ArtifactManifestService(settings).write()
            print(f"document_id={report.document_id}")
            print(f"status={report.status}")
            print(f"review_workbook={report.workbook_path}")
            print(f"provider_calls={report.provider_calls}")
            print(f"summary_counts={report.summary_counts}")
            print(f"workbook_content_fingerprint={report.workbook_content_fingerprint}")
            print(f"patent_inheritance_status={report.patent_inheritance_status}")
            return 0
        if args.review_command == "validate":
            workbook = args.workbook
            if workbook is None:
                workbook = (
                    settings.literature_v2_stage4a_root
                    / args.mode
                    / args.document_id
                    / "review_workbook.xlsx"
                )
            result = service.validate(
                document_id=args.document_id,
                workbook=workbook,
                mode=args.mode,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["valid"] else 1
        if args.review_command == "import":
            report = service.import_decisions(
                document_id=args.document_id,
                workbook=args.workbook,
                mode=args.mode,
            )
            ArtifactManifestService(settings).write()
            payload = report.model_dump(mode="json")
            if args.json_output:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(f"document_id={report.document_id}")
                print(f"status={report.status}")
                print(f"decision_counts={report.decision_counts}")
                print(f"reviewed_package_counts={report.reviewed_package_counts}")
                print(f"stale_derived_feature_ids={report.stale_derived_feature_ids}")
                print(f"provider_calls={report.provider_calls}")
                print(f"patent_inheritance_status={report.patent_inheritance_status}")
            return 0
        if args.review_command == "reconcile":
            reconcile_service = Stage4A2PipelineService(settings)
            stage4a2_report = reconcile_service.reconcile(
                document_id=args.document_id,
                mode=args.mode,
                repair_stage3a=not args.skip_stage3a_repair,
            )
            ArtifactManifestService(settings).write()
            payload = stage4a2_report.model_dump(mode="json")
            if args.json_output:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(f"document_id={stage4a2_report.document_id}")
                print(f"status={stage4a2_report.status}")
                print(
                    f"orphan_measurement_count={stage4a2_report.orphan_measurement_count}"
                )
                print(f"candidate_migrations={stage4a2_report.candidate_migrations}")
                print(f"stale_derived_isolated={stage4a2_report.stale_derived_isolated}")
                print(f"recomputed_derived={stage4a2_report.recomputed_derived}")
                print(
                    "reviewed_reconciled_counts="
                    f"{stage4a2_report.reviewed_reconciled_counts}"
                )
                print(f"provider_calls={stage4a2_report.provider_calls}")
                print(f"stage3c_unchanged={stage4a2_report.stage3c_unchanged}")
                print(f"stage4b_recommended={stage4a2_report.stage4b_recommended}")
            return 0 if stage4a2_report.status == "reconciled" else 1
    except Stage4ABlockedError as exc:
        print(f"error={exc}")
        return 1
    except Stage4A2BlockedError as exc:
        print(f"error={exc}")
        return 1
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
            writer = csv.DictWriter(
                handle,
                fieldnames=list(rows[0]),
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
        print(f"manifest_validation={output}")
        return 0 if all(row["passed"] for row in rows) else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
