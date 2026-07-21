"""Unified multimodal v1 orchestration for the two approved pilot documents."""

import json
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.unified_extraction_schemas import DocumentPackage, ValidationIssue
from backend.llm.routing import create_routed_executor
from backend.services.literature.llm_runner import UnifiedStructuredExtractionRunner
from backend.services.literature.unified_linking import build_deterministic_entities
from backend.services.literature.unified_preprocessing import (
    PILOT_DOCUMENTS,
    LocalVisionProvider,
    NativeTextTableProvider,
    PyMuPDFDocumentParser,
)
from backend.services.literature.unified_router import classify_sections
from backend.services.literature.unified_tasks import (
    EvidenceAuditOutput,
    SampleDefinitionOutput,
    run_unified_task,
)

TASK_ORDER = (
    "document_classification",
    "metadata_extraction",
    "section_classification",
    "material_extraction",
    "sample_definition",
    "table_semantic_classification",
    "formulation_extraction",
    "procedure_extraction",
    "test_method_extraction",
    "measurement_extraction",
    "cross_table_linking",
    "evidence_audit",
)
COMPLEX_TASKS = {"procedure_extraction", "cross_table_linking", "evidence_audit"}


def run_unified_pipeline(
    *,
    document_ids: list[str],
    literature_dir: Path,
    settings: Settings,
    run_deepseek: bool,
) -> list[DocumentPackage]:
    invalid = set(document_ids) - set(PILOT_DOCUMENTS)
    if invalid:
        raise ValueError(f"Unified v1 refuses non-pilot documents: {sorted(invalid)}")
    parser = PyMuPDFDocumentParser(
        table_provider=NativeTextTableProvider(),
        vision_provider=LocalVisionProvider(settings.local_ocr_command),
    )
    runners = _runners(settings) if run_deepseek else {}
    packages: list[DocumentPackage] = []
    for document_id in document_ids:
        config = PILOT_DOCUMENTS[document_id]
        pdf_path = literature_dir / str(config["filename"])
        output_dir = settings.unified_interim_dir / document_id
        package = parser.parse(
            document_id=document_id,
            pdf_path=pdf_path,
            output_dir=output_dir,
        )
        pages = _read_jsonl(output_dir / "pages.jsonl")
        package.sections = classify_sections(package.document, pages)
        package = build_deterministic_entities(package, pages)
        if run_deepseek:
            for task_type in TASK_ORDER:
                for table_ids, task_instance in _task_invocations(
                    task_type, package
                ):
                    result = run_unified_task(
                        task_type=task_type,
                        package=package,
                        pages=pages,
                        runner=(
                            runners["complex"]
                            if task_type in COMPLEX_TASKS
                            else runners["extraction"]
                        ),
                        output_dir=output_dir,
                        table_ids=table_ids,
                        task_instance=task_instance,
                    )
                    _consume_review_only_result(package, task_type, result)
        (output_dir / "final_package.json").write_text(
            package.model_dump_json(indent=2),
            encoding="utf-8",
        )
        packages.append(package)
    return packages


def _runners(settings: Settings) -> dict[str, UnifiedStructuredExtractionRunner]:
    if not settings.deepseek_api_key:
        raise ValueError("DEEPSEEK_API_KEY is required; no mock fallback is allowed.")
    runner = UnifiedStructuredExtractionRunner(
        routed_executor=create_routed_executor(settings),
        cache_dir=settings.unified_cache_dir,
        usage_report_path=settings.unified_usage_report_path,
    )
    return {"extraction": runner, "complex": runner}


def _consume_review_only_result(
    package: DocumentPackage,
    task_type: str,
    result: Any,
) -> None:
    if isinstance(result, SampleDefinitionOutput):
        accepted = {sample.normalized_sample_code for sample in package.samples}
        suggestions = {
            item.sample_code
            for item in result.samples
            if item.sample_code.upper() not in accepted
        }
        if suggestions:
            package.validation_issues.append(
                ValidationIssue(
                    issue_id=f"ISSUE-{package.document.document_id}-UNPROMOTED-SAMPLES",
                    document_id=package.document.document_id,
                    severity="warning",
                    code="deepseek_sample_suggestions_not_promoted",
                    message=(
                        "Suggestions lacked deterministic sample evidence and remain review-only: "
                        + ", ".join(sorted(suggestions))
                    ),
                )
            )
    if isinstance(result, EvidenceAuditOutput):
        for index, code in enumerate(result.issue_codes, start=1):
            package.validation_issues.append(
                ValidationIssue(
                    issue_id=(
                        f"ISSUE-{package.document.document_id}-LLM-AUDIT-{index:03d}"
                    ),
                    document_id=package.document.document_id,
                    severity="warning",
                    code=f"llm_audit:{code}",
                    message="DeepSeek evidence-audit suggestion; human review required.",
                )
            )


def _task_invocations(
    task_type: str,
    package: DocumentPackage,
) -> list[tuple[list[str] | None, str | None]]:
    if task_type == "table_semantic_classification":
        tables = package.tables
    elif task_type == "formulation_extraction":
        tables = [
            table
            for table in package.tables
            if (
                package.document.document_id == "LIT-BCAE462C8926"
                and table.table_id.endswith("TABLE-1")
            )
            or (
                package.document.document_id == "LIT-BF8CB545F1A3"
                and len(table.headers) == 4
            )
        ]
    elif task_type == "measurement_extraction":
        tables = [
            table
            for table in package.tables
            if not (
                package.document.document_id == "LIT-BCAE462C8926"
                and table.table_id.endswith("TABLE-1")
            )
        ]
    else:
        return [(None, None)]
    return [
        ([table.table_id], table.table_id.rsplit("-", 1)[-1].replace(".", "_"))
        for table in tables
    ]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
