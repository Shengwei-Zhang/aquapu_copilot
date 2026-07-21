"""Independent DeepSeek task schemas and bounded text execution."""

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from backend.domain.unified_extraction_schemas import (
    UNIFIED_SCHEMA_VERSION,
    DocumentPackage,
    ValidationIssue,
)
from backend.services.literature.llm_runner import UnifiedStructuredExtractionRunner
from backend.services.literature.prompts import load_prompt


class EvidenceValue(BaseModel):
    value: str | float | int | list[str] | None = None
    pdf_page_index: int | None = Field(default=None, ge=0)
    source_quote: str | None = None
    status: str = "not_found"


class DocumentClassificationOutput(BaseModel):
    language: EvidenceValue
    document_type: EvidenceValue


class MetadataExtractionOutput(BaseModel):
    title: EvidenceValue
    authors: EvidenceValue
    year: EvidenceValue
    doi: EvidenceValue


class SectionItem(BaseModel):
    title: str
    kind: str
    page_start_index: int
    page_end_index: int
    author_experiment_eligible: bool


class SectionClassificationOutput(BaseModel):
    sections: list[SectionItem] = Field(default_factory=list)


class MaterialItem(BaseModel):
    name_raw: str
    role: str | None = None
    evidence: EvidenceValue


class MaterialExtractionOutput(BaseModel):
    materials: list[MaterialItem] = Field(default_factory=list)


class SampleItem(BaseModel):
    sample_code: str
    creation_basis: str
    evidence: EvidenceValue


class SampleDefinitionOutput(BaseModel):
    samples: list[SampleItem] = Field(default_factory=list)


class TableSemanticItem(BaseModel):
    table_id: str
    semantic_type: str
    sample_axis: str | None = None
    warnings: list[str] = Field(default_factory=list)


class TableSemanticClassificationOutput(BaseModel):
    tables: list[TableSemanticItem] = Field(default_factory=list)


class FormulationItem(BaseModel):
    sample_code: str
    material_name: str
    raw_value: str | float | int | None = None
    raw_unit: str | None = None
    evidence: EvidenceValue


class FormulationExtractionOutput(BaseModel):
    components: list[FormulationItem] = Field(default_factory=list)


class ProcedureItem(BaseModel):
    sequence: int
    action: str
    temperature_c: float | None = None
    duration_min: float | None = None
    evidence: EvidenceValue


class ProcedureExtractionOutput(BaseModel):
    steps: list[ProcedureItem] = Field(default_factory=list)


class TestMethodItem(BaseModel):
    property_name: str
    standard: str | None = None
    conditions: dict[str, str | float | int | None] = Field(default_factory=dict)
    evidence: EvidenceValue


class TestMethodExtractionOutput(BaseModel):
    methods: list[TestMethodItem] = Field(default_factory=list)


class MeasurementItem(BaseModel):
    sample_code: str
    property_name: str
    raw_value: str | float | int
    raw_unit: str | None = None
    temperature_c: float | None = None
    table_id: str | None = None
    figure_id: str | None = None
    estimated: bool = False
    evidence: EvidenceValue


class MeasurementExtractionOutput(BaseModel):
    measurements: list[MeasurementItem] = Field(default_factory=list)


class LinkItem(BaseModel):
    sample_code: str
    table_ids: list[str]
    basis: str
    ambiguous: bool = False


class CrossTableLinkingOutput(BaseModel):
    links: list[LinkItem] = Field(default_factory=list)


class EvidenceAuditOutput(BaseModel):
    issue_codes: list[str] = Field(default_factory=list)
    unsupported_entity_ids: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


TASK_MODELS: dict[str, type[BaseModel]] = {
    "document_classification": DocumentClassificationOutput,
    "metadata_extraction": MetadataExtractionOutput,
    "section_classification": SectionClassificationOutput,
    "material_extraction": MaterialExtractionOutput,
    "sample_definition": SampleDefinitionOutput,
    "table_semantic_classification": TableSemanticClassificationOutput,
    "formulation_extraction": FormulationExtractionOutput,
    "procedure_extraction": ProcedureExtractionOutput,
    "test_method_extraction": TestMethodExtractionOutput,
    "measurement_extraction": MeasurementExtractionOutput,
    "cross_table_linking": CrossTableLinkingOutput,
    "evidence_audit": EvidenceAuditOutput,
}


def run_unified_task(
    *,
    task_type: str,
    package: DocumentPackage,
    pages: list[dict[str, Any]],
    runner: UnifiedStructuredExtractionRunner,
    output_dir: Path,
    table_ids: list[str] | None = None,
    task_instance: str | None = None,
) -> BaseModel | None:
    """Run one bounded task, persist raw validated output, and isolate failure."""

    response_model = TASK_MODELS[task_type]
    prompt, prompt_version = load_prompt(f"unified/{task_type}.txt")
    context_pages = _task_pages(task_type, package, pages, table_ids)
    context = _context(task_type, package, context_pages, table_ids)
    selected_tables = [
        table
        for table in package.tables
        if table_ids is None or table.table_id in table_ids
    ]
    artifact_hashes = [
        hashlib.sha256(
            json.dumps(table.model_dump(mode="json"), sort_keys=True).encode()
        ).hexdigest()
        for table in selected_tables
    ]
    try:
        result = runner.run(
            document_id=package.document.document_id,
            task_type=task_type,
            prompt_version=prompt_version,
            schema_version=UNIFIED_SCHEMA_VERSION,
            source_pages=[int(page["pdf_page_index"]) for page in context_pages],
            artifact_hashes=artifact_hashes,
            system_prompt=prompt,
            user_prompt=context,
            response_model=response_model,
        )
    except Exception as exc:
        if runner.last_task_record is not None:
            package.extraction_tasks.append(runner.last_task_record)
        package.validation_issues.append(
            ValidationIssue(
                issue_id=(
                    f"ISSUE-{package.document.document_id}-"
                    f"{task_type.upper()}-{task_instance or 'DOCUMENT'}-FAILED"
                ),
                document_id=package.document.document_id,
                severity="error",
                code="deepseek_task_failed",
                message=f"{task_type}: {type(exc).__name__}",
            )
        )
        return None
    package.extraction_tasks.append(result.task_record)
    task_dir = output_dir / "llm_tasks"
    task_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"__{task_instance}" if task_instance else ""
    (task_dir / f"{task_type}{suffix}.json").write_text(
        result.value.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return result.value


def _task_pages(
    task_type: str,
    package: DocumentPackage,
    pages: list[dict[str, Any]],
    table_ids: list[str] | None,
) -> list[dict[str, Any]]:
    if table_ids:
        selected_indices = {
            table.pdf_page_index
            for table in package.tables
            if table.table_id in table_ids
        }
        return [
            page for page in pages if int(page["pdf_page_index"]) in selected_indices
        ]
    if task_type in {"document_classification", "metadata_extraction"}:
        return pages[:3]
    eligible = {
        page
        for section in package.sections
        if section.author_experiment_eligible
        for page in range(section.page_start_index, section.page_end_index + 1)
    }
    if task_type == "section_classification":
        return pages[: min(len(pages), 18)]
    selected = [page for page in pages if int(page["pdf_page_index"]) in eligible]
    return selected[:12]


def _context(
    task_type: str,
    package: DocumentPackage,
    pages: list[dict[str, Any]],
    table_ids: list[str] | None,
) -> str:
    blocks = [
        (
            f"[PDF_PAGE_INDEX {page['pdf_page_index']} | "
            f"PRINTED_PAGE_LABEL {page.get('printed_page_label') or 'unknown'}]\n"
            f"{str(page.get('cleaned_text') or '')[:7000]}"
        )
        for page in pages
    ]
    if task_type in {
        "table_semantic_classification",
        "formulation_extraction",
        "measurement_extraction",
        "cross_table_linking",
        "evidence_audit",
    }:
        blocks.extend(
            f"[TABLE {table.table_id}]\n{table.model_dump_json()[:10000]}"
            for table in package.tables
            if table_ids is None or table.table_id in table_ids
        )
    if task_type in {"procedure_extraction", "evidence_audit"}:
        blocks.extend(
            f"[FIGURE {figure.figure_id}]\n{figure.model_dump_json()[:6000]}"
            for figure in package.figures
            if figure.figure_type.value in {"flowchart", "reaction_scheme"}
        )
    return (
        f"TASK={task_type}\nDOCUMENT_ID={package.document.document_id}\n"
        + "\n\n".join(blocks)
    )[:50000]
