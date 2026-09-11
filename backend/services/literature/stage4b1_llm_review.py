"""Evidence-bound LLM review assistant (suggestions only; never human decisions)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from openpyxl import load_workbook
from pydantic import BaseModel, Field

from backend.core.config import Settings
from backend.domain.literature_stage4a import (
    ENTITY_SHEET_COLUMNS_WITH_LLM,
    LLM_SUGGESTION_COLUMNS,
)
from backend.domain.literature_stage4b1 import (
    LITERATURE_V2_STAGE4B1_SCHEMA_VERSION,
    LLMReviewSuggestion,
    LLMSuggestionStatus,
)
from backend.domain.pu_literature_fields import PU_FIELD_REGISTRY
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.domain.unified_extraction_schemas import (
    DocumentPackage,
    document_package_from_canonical_payload,
)
from backend.llm.budget import BudgetedRoutedProvider, ProviderBudgetExceeded
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing import create_routed_executor
from backend.llm.routing.executor import ContextWindowExceeded
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.task_types import TaskType
from backend.services.literature.provider_raw_capture import (
    RawCapturingRoutedProvider,
    RawRequestIdentityMismatch,
    RawResponseCaptureError,
)
from backend.services.literature.stage3b_validation import stable_id
from backend.services.literature.stage4b1_rules import human_review_sampling_plan

EVIDENCE_BOUND_REVIEW_PROMPT_VERSION = "literature-evidence-bound-review-v1"
_PROMPT_PATH = (
    Path("backend") / "prompts" / "literature_v2" / "evidence_bound_review_v1.txt"
)
_ENTITY_SHEETS = (
    "Samples",
    "Formulation",
    "Procedures",
    "Test_Methods",
    "Measurements",
    "Derived_Features",
)
_HUMAN_DECISION_COLUMNS = (
    "review_decision",
    "corrected_value",
    "corrected_unit",
    "corrected_field_code",
    "replacement_evidence_ids",
    "reviewer_comment",
)
_FORBIDDEN_SUGGESTION_STATUSES = frozenset({"human_accepted"})


class EvidenceBoundReviewItem(BaseModel):
    review_row_id: str
    suggested_decision: Literal["accept", "correct", "reject", "defer"]
    suggested_corrected_value: str | float | None = None
    suggested_corrected_unit: str | None = None
    suggested_corrected_field_code: str | None = None
    suggested_evidence_ids: list[str] = Field(default_factory=list)
    reason: str
    confidence: float = Field(ge=0, le=1)
    risk_flags: list[str] = Field(default_factory=list)


class EvidenceBoundReviewBatch(BaseModel):
    items: list[EvidenceBoundReviewItem] = Field(default_factory=list)


def _write_jsonl(path: Path, rows: list[Any]) -> None:
    _atomic_write_text(
        path,
        "".join(
            json.dumps(
                row.model_dump(mode="json") if hasattr(row, "model_dump") else row,
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n"
            for row in rows
        ),
    )


def _write_json(path: Path, payload: Any) -> None:
    data = payload.model_dump(mode="json") if hasattr(payload, "model_dump") else payload
    _atomic_write_text(
        path,
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def _atomic_write_text(path: Path, content: str) -> None:
    """Write review artifacts atomically so interrupted runs remain resumable."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def _parse_evidence_ids(value: Any) -> list[str]:
    return [
        part.strip()
        for part in str(value or "").replace(",", ";").split(";")
        if part.strip()
    ]


_EVIDENCE_WHITESPACE = re.compile(r"\s+")


def canonical_evidence_equivalence_key(anchor: Any) -> tuple[Any, ...]:
    """Identify aliases of the same source content without creating anchors."""

    locator = anchor.canonical_locator
    source_checksum = (
        str(getattr(locator, "source_checksum", None) or "") if locator else ""
    )
    source_table_id = (
        str(
            getattr(locator, "source_table_id", None)
            or getattr(locator, "table_id", None)
            or anchor.table_id
            or ""
        )
        if locator
        else str(anchor.table_id or "")
    )
    source_cell_ids = (
        tuple(
            sorted(
                str(value)
                for value in (
                    getattr(locator, "source_cell_ids", None) or []
                )
            )
        )
        if locator
        else ()
    )
    normalized_quote = _EVIDENCE_WHITESPACE.sub(
        " ", str(anchor.source_quote or "")
    ).strip().casefold()
    locator_identity = (
        str(getattr(locator, "source_page_id", None) or "") if locator else "",
        getattr(locator, "pdf_page_index", None) if locator else anchor.pdf_page_index,
        str(getattr(locator, "source_block_id", None) or "") if locator else "",
        getattr(locator, "line_start", None) if locator else None,
        getattr(locator, "line_end", None) if locator else None,
        getattr(locator, "character_start", None) if locator else None,
        getattr(locator, "character_end", None) if locator else None,
    )
    # Exact normalized quote is authoritative for legacy anchors that lack
    # canonical locators. Locator/checksum and table/cell identity disambiguate
    # physically distinct source content when available.
    return (
        str(anchor.document_id),
        source_checksum,
        normalized_quote,
        source_table_id,
        source_cell_ids,
        locator_identity if locator else (),
    )


def canonicalize_evidence_ids(
    package: DocumentPackage,
    evidence_ids: list[str] | set[str],
) -> tuple[list[str], dict[str, list[str]]]:
    """Return stable representatives plus representative -> alias IDs."""

    wanted = {str(value) for value in evidence_ids if value}
    by_id = {
        str(anchor.evidence_id): anchor
        for anchor in package.evidence_anchors
        if anchor.evidence_id and str(anchor.evidence_id) in wanted
    }
    groups: dict[tuple[Any, ...], list[str]] = {}
    raw_order = [str(value) for value in evidence_ids if value]
    order = [evidence_id for evidence_id in raw_order if evidence_id in by_id]
    for evidence_id in order:
        key = canonical_evidence_equivalence_key(by_id[evidence_id])
        if evidence_id not in groups.setdefault(key, []):
            groups[key].append(evidence_id)
    representatives: list[str] = []
    aliases: dict[str, list[str]] = {}
    for ids in groups.values():
        representative = ids[0]
        representatives.append(representative)
        aliases[representative] = ids[1:]
    for evidence_id in raw_order:
        if evidence_id not in by_id and evidence_id not in representatives:
            representatives.append(evidence_id)
            aliases[evidence_id] = []
    return representatives, aliases


def llm_review_dependency_hash(stage3c_package_path: Path) -> str:
    return hashlib.sha256(
        stage3c_package_path.read_bytes()
        + EVIDENCE_BOUND_REVIEW_PROMPT_VERSION.encode("utf-8")
        + LITERATURE_V2_STAGE4B1_SCHEMA_VERSION.encode("utf-8")
    ).hexdigest()


def llm_review_artifacts_stale(
    *,
    stage3c_package_path: Path,
    report_path: Path,
) -> bool:
    if not stage3c_package_path.is_file() or not report_path.is_file():
        return True
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    return bool(
        report.get("dependency_hash")
        != llm_review_dependency_hash(stage3c_package_path)
    )


def _quote_supports_value(quote: str, value: Any) -> bool:
    if value is None or value == "":
        return True
    text = str(quote or "")
    token = str(value).strip()
    if not token:
        return True
    if token in text:
        return True
    compact = text.replace(" ", "")
    return token.replace(" ", "") in compact


def _row_is_ambiguous(row: dict[str, Any]) -> bool:
    evidence = _parse_evidence_ids(row.get("evidence_ids"))
    entity = str(row.get("entity_type") or "")
    blob = " ".join(
        str(row.get(key) or "")
        for key in (
            "header_path",
            "section_path",
            "validation_status",
            "relation_type",
            "inheritance_status",
            "context_pack_ids",
            "table_id",
            "cell_id",
        )
    ).lower()
    if entity in {"derived_feature", "test_method"}:
        return True
    if len(evidence) > 1:
        return True
    return any(
        token in blob
        for token in (
            "table",
            "inherit",
            "实施例",
            "对比例",
            "cross",
            "method_identity",
            "context_pack",
            "pack-",
        )
    )


def _entity_evidence_ids(package: DocumentPackage, row: dict[str, Any]) -> set[str]:
    """Evidence IDs already attached to the entity (or workbook row)."""

    attached = set(_parse_evidence_ids(row.get("evidence_ids")))
    entity_id = str(row.get("entity_id") or "")
    entity_type = str(row.get("entity_type") or "")
    if entity_type == "sample":
        for sample in package.samples:
            if sample.sample_id == entity_id:
                attached.update(sample.identity_evidence_ids or [])
                attached.update(a.evidence_id for a in sample.evidence if a.evidence_id)
    elif entity_type == "formulation_fact":
        for fact in package.formulation_facts:
            if fact.fact_id == entity_id:
                attached.update(fact.evidence_ids or [])
    elif entity_type == "measurement":
        for measurement in package.measurements:
            if measurement.measurement_id == entity_id:
                attached.update(measurement.evidence_ids or [])
    elif entity_type == "test_method":
        for method in package.test_methods:
            if method.test_method_id == entity_id:
                attached.update(method.evidence_ids or [])
    elif entity_type == "derived_feature":
        for feature in package.derived_features:
            if feature.feature_id == entity_id:
                attached.update(getattr(feature, "evidence_ids", None) or [])
    return {item for item in attached if item}


def _linked_sample_payload(
    package: DocumentPackage, sample_id: str | None
) -> dict[str, Any] | None:
    if not sample_id:
        return None
    for sample in package.samples:
        if sample.sample_id == sample_id:
            return {
                "sample_id": sample.sample_id,
                "sample_code": sample.sample_code,
                "normalized_sample_code": sample.normalized_sample_code,
                "identity_evidence_ids": list(sample.identity_evidence_ids or []),
            }
    return None


def _linked_method_payload(
    package: DocumentPackage, test_method_id: str | None
) -> dict[str, Any] | None:
    if not test_method_id:
        return None
    for method in package.test_methods:
        if method.test_method_id == test_method_id:
            return {
                "test_method_id": method.test_method_id,
                "property_name": method.property_name,
                "canonical_property_code": method.canonical_property_code,
                "evidence_ids": list(method.evidence_ids or []),
            }
    return None


def _evidence_index_for_row(
    package: DocumentPackage, row: dict[str, Any]
) -> list[dict[str, Any]]:
    wanted = _entity_evidence_ids(package, row)
    representatives, aliases = canonicalize_evidence_ids(package, sorted(wanted))
    representative_set = set(representatives)
    index: list[dict[str, Any]] = []
    for anchor in package.evidence_anchors:
        if anchor.evidence_id not in representative_set:
            continue
        locator = anchor.canonical_locator
        index.append(
            {
                "evidence_id": anchor.evidence_id,
                "source_quote": anchor.source_quote,
                "pdf_page_index": anchor.pdf_page_index,
                "locator_type": locator.locator_type.value if locator else None,
                "source_page_id": locator.source_page_id if locator else None,
                "source_block_id": locator.source_block_id if locator else None,
                "table_id": (
                    locator.source_table_id or locator.table_id if locator else anchor.table_id
                ),
                "cell_ids": list(locator.source_cell_ids) if locator else [],
                "table_row_index": locator.table_row_index if locator else None,
                "table_column_index": locator.table_column_index if locator else None,
                "character_start": locator.character_start if locator else None,
                "character_end": locator.character_end if locator else None,
                "line_start": locator.line_start if locator else None,
                "line_end": locator.line_end if locator else None,
                "header_path": list(getattr(locator, "table_header_path", None) or [])
                if locator
                else [],
                "alias_evidence_ids": aliases.get(str(anchor.evidence_id), []),
            }
        )
    return index


def _allowed_units_for_field(field_code: str | None) -> list[str]:
    if not field_code or field_code not in PU_FIELD_REGISTRY:
        return []
    unit = PU_FIELD_REGISTRY[field_code].canonical_unit
    return [unit] if unit else []


def _build_row_payload(package: DocumentPackage, row: dict[str, Any]) -> dict[str, Any]:
    field_code = str(row.get("canonical_field_code") or "")
    return {
        "review_row_id": row.get("review_row_id"),
        "entity": {
            "entity_id": row.get("entity_id"),
            "entity_type": row.get("entity_type"),
            "raw_value": row.get("raw_value"),
            "raw_unit": row.get("raw_unit"),
            "normalized_value": row.get("normalized_value"),
            "normalized_unit": row.get("normalized_unit"),
            "canonical_field_code": field_code,
            "material_name_raw": row.get("material_name_raw"),
            "property_name": row.get("property_name"),
            "sample_id": row.get("sample_id"),
            "test_method_id": row.get("test_method_id"),
            "formula_rule_version": row.get("formula_rule_version"),
            "calculation_status": row.get("calculation_status"),
            "validation_status": row.get("validation_status"),
            "inheritance_status": row.get("inheritance_status"),
            "prompt_version": row.get("prompt_version") or row.get("extraction_prompt_version"),
            "routing_policy_version": row.get("routing_policy_version"),
        },
        "provenance": {
            "source_quote": row.get("source_quote"),
            "pdf_page_index": row.get("pdf_page_index"),
            "table_id": row.get("table_id"),
            "cell_id": row.get("cell_id"),
            "header_path": row.get("header_path"),
            "section_path": row.get("section_path"),
            "evidence_ids": _parse_evidence_ids(row.get("evidence_ids")),
        },
        "linked_sample": _linked_sample_payload(package, str(row.get("sample_id") or "") or None),
        "linked_test_method": _linked_method_payload(
            package, str(row.get("test_method_id") or "") or None
        ),
        "Evidence_Index": _evidence_index_for_row(package, row),
        "Allowed_Field_Codes": [field_code] if field_code in PU_FIELD_REGISTRY else [],
        "Allowed_Units": _allowed_units_for_field(field_code),
        "validation_issues": row.get("validation_issues") or row.get("issue_codes") or [],
        "adjacent_context": {
            "section_path": row.get("section_path"),
            "header_path": row.get("header_path"),
            "context_pack_ids": row.get("context_pack_ids"),
        },
    }


def validate_suggestion(
    suggestion: LLMReviewSuggestion,
    *,
    package: DocumentPackage,
    row: dict[str, Any],
) -> LLMReviewSuggestion:
    """Python gate: invalid suggestions become unresolved defers plus issues."""

    if suggestion.suggestion_status.value in _FORBIDDEN_SUGGESTION_STATUSES:
        suggestion = suggestion.model_copy(
            update={"suggestion_status": LLMSuggestionStatus.LLM_SUGGESTED}
        )

    package_evidence = {a.evidence_id for a in package.evidence_anchors if a.evidence_id}
    entity_evidence = _entity_evidence_ids(package, row)
    flags = [flag for flag in suggestion.risk_flags if flag != "human_accepted"]
    if suggestion.suggested_evidence_ids:
        representatives, aliases = canonicalize_evidence_ids(
            package, suggestion.suggested_evidence_ids
        )
        if representatives != suggestion.suggested_evidence_ids:
            suggestion = suggestion.model_copy(
                update={"suggested_evidence_ids": representatives}
            )
            flags.append("canonical_evidence_aliases_collapsed")
            flags.append(
                "canonical_evidence_alias_count:"
                + str(sum(len(values) for values in aliases.values()))
            )
    status = LLMSuggestionStatus.LLM_VALIDATED_PROVISIONAL
    decision = suggestion.suggested_decision
    quote = str(row.get("source_quote") or "")
    evidence_quotes = " ".join(
        str(anchor.source_quote or "")
        for anchor in package.evidence_anchors
        if anchor.evidence_id in set(suggestion.suggested_evidence_ids)
    )
    support_text = quote + " " + evidence_quotes

    if not suggestion.suggested_evidence_ids and decision in {"accept", "correct"}:
        if entity_evidence:
            representatives, aliases = canonicalize_evidence_ids(
                package, sorted(entity_evidence)
            )
            suggestion = suggestion.model_copy(
                update={"suggested_evidence_ids": representatives}
            )
            flags.append("evidence_ids_recovered_from_entity_binding")
            if any(aliases.values()):
                flags.append("canonical_evidence_aliases_collapsed")
                flags.append(
                    "canonical_evidence_alias_count:"
                    + str(sum(len(values) for values in aliases.values()))
                )
            evidence_quotes = " ".join(
                str(anchor.source_quote or "")
                for anchor in package.evidence_anchors
                if anchor.evidence_id in set(representatives)
            )
            support_text = quote + " " + evidence_quotes
        else:
            flags.append("missing_suggested_evidence")
            decision = "defer"
            status = LLMSuggestionStatus.REJECTED_BY_VALIDATOR

    for eid in suggestion.suggested_evidence_ids:
        if eid not in package_evidence:
            flags.append("unknown_evidence")
            decision = "defer"
            status = LLMSuggestionStatus.REJECTED_BY_VALIDATOR
        elif eid not in entity_evidence:
            flags.append("evidence_not_bound_to_entity")
            decision = "defer"
            status = LLMSuggestionStatus.REJECTED_BY_VALIDATOR

    if decision == "correct":
        if suggestion.suggested_corrected_field_code and (
            suggestion.suggested_corrected_field_code not in PU_FIELD_REGISTRY
        ):
            flags.append("illegal_field_code")
            decision = "defer"
            status = LLMSuggestionStatus.REJECTED_BY_VALIDATOR
        if suggestion.suggested_corrected_unit:
            field = suggestion.suggested_corrected_field_code or str(
                row.get("canonical_field_code") or ""
            )
            allowed = set(_allowed_units_for_field(field))
            if allowed and suggestion.suggested_corrected_unit not in allowed:
                flags.append("illegal_unit")
                decision = "defer"
                status = LLMSuggestionStatus.REJECTED_BY_VALIDATOR
        if not _quote_supports_value(support_text, suggestion.suggested_corrected_value):
            flags.append("corrected_value_not_in_evidence")
            decision = "defer"
            status = LLMSuggestionStatus.REJECTED_BY_VALIDATOR

    entity_type = str(row.get("entity_type") or "")
    if entity_type == "measurement":
        sample_ids = {s.sample_id for s in package.samples}
        method_ids = {m.test_method_id for m in package.test_methods}
        if row.get("sample_id") and row.get("sample_id") not in sample_ids:
            flags.append("orphan_sample")
            decision = "defer"
            status = LLMSuggestionStatus.REJECTED_BY_VALIDATOR
        if row.get("test_method_id") and row.get("test_method_id") not in method_ids:
            flags.append("orphan_method")
            decision = "defer"
            status = LLMSuggestionStatus.REJECTED_BY_VALIDATOR

    if entity_type == "derived_feature":
        flags.append("derived_requires_trace_check")
        feature = next(
            (
                item
                for item in package.derived_features
                if item.feature_id == row.get("entity_id")
            ),
            None,
        )
        has_trace = bool(
            row.get("formula_rule_version")
            or (feature and feature.formula_version)
            or row.get("evidence_ids")
        )
        if not has_trace:
            decision = "defer"
            status = LLMSuggestionStatus.UNRESOLVED
        elif decision == "accept" and feature is not None:
            calc = str(feature.calculation_status.value if feature.calculation_status else "")
            if calc in {"stale", "failed", "not_computable"}:
                flags.append("derived_not_computable_or_stale")
                decision = "defer"
                status = LLMSuggestionStatus.UNRESOLVED

    section = " ".join(
        str(row.get(key) or "") for key in ("header_path", "section_path", "source_quote")
    ).lower()
    if any(
        token in section
        for token in ("claim", "权利要求", "参考文献", "综述", "abstract", "reference")
    ):
        flags.append("secondary_or_claims_context")
        decision = "defer"
        status = LLMSuggestionStatus.UNRESOLVED

    raw = row.get("raw_value")
    agree = None
    quote_ok = _quote_supports_value(support_text, raw)
    if (decision == "accept" and raw is not None and quote_ok) or (
        decision in {"reject", "correct", "defer"} and not quote_ok
    ):
        agree = True
    elif decision == "accept" and raw is not None and not quote_ok:
        agree = False
        flags.append("extractor_reviewer_disagree")

    if status.value in _FORBIDDEN_SUGGESTION_STATUSES:
        status = LLMSuggestionStatus.LLM_VALIDATED_PROVISIONAL
    if status == LLMSuggestionStatus.REJECTED_BY_VALIDATOR:
        # Public artifacts use the four-state review vocabulary. Preserve the
        # Python rejection as an issue/risk flag while making the suggestion
        # an unresolved defer.
        flags.append("python_rejected_suggestion")
        status = LLMSuggestionStatus.UNRESOLVED

    return suggestion.model_copy(
        update={
            "suggested_decision": decision,
            "risk_flags": list(dict.fromkeys(flags)),
            "suggestion_status": status,
            "extractor_reviewer_agree": agree,
        }
    )


def deterministic_suggestion_for_row(
    *,
    document_id: str,
    row: dict[str, Any],
    package: DocumentPackage,
) -> LLMReviewSuggestion:
    """Offline/default assistant: never invents evidence; provider_calls=0 path."""

    entity_id = str(row.get("entity_id") or "")
    review_row_id = str(row.get("review_row_id") or "")
    evidence = _parse_evidence_ids(row.get("evidence_ids"))
    quote = str(row.get("source_quote") or "")
    raw = row.get("raw_value")
    validation = str(row.get("validation_status") or "")
    risk: list[str] = []
    decision: Literal["accept", "correct", "reject", "defer"] = "defer"
    conf = 0.4

    if not evidence:
        risk.append("missing_evidence")
        decision = "defer"
    elif validation.lower() in {"failed", "quarantined"}:
        risk.append("validation_failed")
        decision = "reject"
        conf = 0.55
    elif raw is not None and _quote_supports_value(quote, raw) and evidence:
        decision = "accept"
        conf = 0.7
        risk.append("low_risk")
    else:
        risk.append("needs_human_or_model")
        decision = "defer"
        conf = 0.35

    if _row_is_ambiguous(row):
        risk.append("high_risk")

    suggestion = LLMReviewSuggestion(
        suggestion_id=stable_id("LLMSUG", document_id, review_row_id),
        document_id=document_id,
        review_row_id=review_row_id,
        entity_id=entity_id,
        entity_type=str(row.get("entity_type") or ""),
        suggested_decision=decision,
        suggested_evidence_ids=evidence,
        reason="deterministic evidence-bound heuristic (no model call)",
        confidence=conf,
        risk_flags=risk,
        suggestion_status=LLMSuggestionStatus.LLM_SUGGESTED,
        provider_route="deterministic_local",
    )
    return validate_suggestion(suggestion, package=package, row=row)


def _snapshot_human_columns(workbook_path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    workbook = load_workbook(workbook_path, data_only=False)
    snapshot: dict[tuple[str, int], dict[str, Any]] = {}
    for sheet_name in _ENTITY_SHEETS:
        if sheet_name not in workbook.sheetnames:
            continue
        sheet = workbook[sheet_name]
        headers = {
            cell.value: idx for idx, cell in enumerate(sheet[1], start=1) if cell.value
        }
        for row_idx in range(2, (sheet.max_row or 1) + 1):
            snapshot[(sheet_name, row_idx)] = {
                column: sheet.cell(row_idx, headers[column]).value
                for column in _HUMAN_DECISION_COLUMNS
                if column in headers
            }
    return snapshot


def apply_suggestions_to_workbook(
    workbook_path: Path,
    suggestions: list[LLMReviewSuggestion],
) -> None:
    """Write LLM suggestion columns without touching human review_decision."""

    before = _snapshot_human_columns(workbook_path)
    by_row = {item.review_row_id: item for item in suggestions}
    workbook = load_workbook(workbook_path)
    for sheet_name in _ENTITY_SHEETS:
        if sheet_name not in workbook.sheetnames:
            continue
        sheet = workbook[sheet_name]
        headers = {
            cell.value: idx for idx, cell in enumerate(sheet[1], start=1) if cell.value
        }
        next_col = (sheet.max_column or 0) + 1
        for column in LLM_SUGGESTION_COLUMNS:
            if column not in headers:
                sheet.cell(1, next_col).value = column
                headers[column] = next_col
                next_col += 1
        if "review_row_id" not in headers:
            continue
        for row_idx in range(2, (sheet.max_row or 1) + 1):
            rr = sheet.cell(row_idx, headers["review_row_id"]).value
            if not rr or str(rr) not in by_row:
                continue
            item = by_row[str(rr)]
            if item.suggestion_status.value in _FORBIDDEN_SUGGESTION_STATUSES:
                raise ValueError("llm suggestion status must never be human_accepted")
            sheet.cell(row_idx, headers["llm_suggested_decision"]).value = (
                item.suggested_decision
            )
            sheet.cell(row_idx, headers["llm_suggested_corrected_value"]).value = (
                item.suggested_corrected_value
            )
            sheet.cell(row_idx, headers["llm_suggested_corrected_unit"]).value = (
                item.suggested_corrected_unit
            )
            sheet.cell(row_idx, headers["llm_suggested_corrected_field_code"]).value = (
                item.suggested_corrected_field_code
            )
            sheet.cell(row_idx, headers["llm_suggested_evidence_ids"]).value = ";".join(
                item.suggested_evidence_ids
            )
            sheet.cell(row_idx, headers["llm_suggestion_reason"]).value = item.reason
            sheet.cell(row_idx, headers["llm_suggestion_confidence"]).value = (
                item.confidence
            )
            sheet.cell(row_idx, headers["llm_suggestion_risk_flags"]).value = ";".join(
                item.risk_flags
            )
            sheet.cell(row_idx, headers["llm_suggestion_status"]).value = (
                item.suggestion_status.value
            )
    workbook.save(workbook_path)
    after = _snapshot_human_columns(workbook_path)
    if before != after:
        raise RuntimeError(
            "Evidence-bound review mutated human decision columns; aborting write."
        )


def _load_rows(workbook_path: Path) -> list[dict[str, Any]]:
    workbook = load_workbook(workbook_path, data_only=True)
    rows: list[dict[str, Any]] = []
    for sheet_name in _ENTITY_SHEETS:
        if sheet_name not in workbook.sheetnames:
            continue
        sheet = workbook[sheet_name]
        headers = {
            cell.value: idx for idx, cell in enumerate(sheet[1], start=1) if cell.value
        }
        if "review_row_id" not in headers:
            continue
        for row_idx in range(2, (sheet.max_row or 1) + 1):
            rr = sheet.cell(row_idx, headers["review_row_id"]).value
            if not rr:
                continue
            row: dict[str, Any] = {
                str(key): sheet.cell(row_idx, col).value
                for key, col in headers.items()
                if key
            }
            rows.append(row)
    return rows


def _suggestion_from_model_item(
    *,
    document_id: str,
    row: dict[str, Any],
    package: DocumentPackage,
    item: EvidenceBoundReviewItem,
    route: str,
) -> LLMReviewSuggestion:
    suggestion = LLMReviewSuggestion(
        suggestion_id=stable_id("LLMSUG", document_id, item.review_row_id),
        document_id=document_id,
        review_row_id=item.review_row_id,
        entity_id=str(row.get("entity_id") or ""),
        entity_type=str(row.get("entity_type") or ""),
        suggested_decision=item.suggested_decision,
        suggested_corrected_value=item.suggested_corrected_value,
        suggested_corrected_unit=item.suggested_corrected_unit,
        suggested_corrected_field_code=item.suggested_corrected_field_code,
        suggested_evidence_ids=list(item.suggested_evidence_ids),
        reason=item.reason,
        confidence=item.confidence,
        risk_flags=list(item.risk_flags),
        suggestion_status=LLMSuggestionStatus.LLM_SUGGESTED,
        provider_route=route,
    )
    validated = validate_suggestion(suggestion, package=package, row=row)
    # Risk level is a Python-owned routing fact, not an optional model label.
    # Ambiguous/table/multi-evidence/method/derived rows are sent through the
    # Pro/high route and must therefore remain mandatory human-review rows.
    route_risk = (
        "high_risk"
        if route == TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS.value
        else "low_risk"
    )
    flags = [
        flag
        for flag in validated.risk_flags
        if flag not in {"high_risk", "low_risk"}
    ]
    flags.append(route_risk)
    return validated.model_copy(update={"risk_flags": list(dict.fromkeys(flags))})


def _run_llm_batches(
    *,
    settings: Settings,
    document_id: str,
    rows: list[dict[str, Any]],
    package: DocumentPackage,
    budget: RealAPIBudget,
    capture_root: Path,
    checkpoint_path: Path | None = None,
    on_usage: Callable[[dict[str, int]], None] | None = None,
    on_progress: Callable[[float, str, int, int, str], None] | None = None,
    initial_usage: dict[str, int] | None = None,
    enforce_cumulative_budget: bool = True,
) -> tuple[list[LLMReviewSuggestion], dict[str, int]]:
    routed_settings = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
        }
    )
    raw_capturing_provider = RawCapturingRoutedProvider(
        DeepSeekClient(routed_settings, MockLLMClient()),
        capture_root=capture_root,
        forbidden_secrets=(str(routed_settings.deepseek_api_key or ""),),
    )
    by_id = {str(row.get("review_row_id")): row for row in rows}
    suggestions: list[LLMReviewSuggestion] = []
    usage = {"provider_calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_hits": 0}
    prompt = (settings.project_root / _PROMPT_PATH).read_text(encoding="utf-8")
    allowed_field_codes = sorted(PU_FIELD_REGISTRY.keys())
    allowed_units = sorted(
        {
            field.canonical_unit
            for field in PU_FIELD_REGISTRY.values()
            if field.canonical_unit
        }
    )
    checkpoint_contract_payload: dict[str, Any] = {
        "version": "literature-evidence-review-checkpoint-v1",
        "document_id": document_id,
        "prompt_version": EVIDENCE_BOUND_REVIEW_PROMPT_VERSION,
        "review_row_ids": sorted(by_id),
        "review_payload_sha256": hashlib.sha256(
            json.dumps(
                [
                    _build_row_payload(package, by_id[review_row_id])
                    for review_row_id in sorted(by_id)
                ],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "package_sha256": hashlib.sha256(
            json.dumps(
                package.model_dump(mode="json"),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
    }
    # Preserve the legacy checkpoint identity for the default capped mode.
    # Accounting-only execution gets a distinct identity so it can never
    # silently reuse a checkpoint created under an enforced ceiling.
    if not enforce_cumulative_budget:
        checkpoint_contract_payload["cumulative_budget_enforcement"] = "disabled"
    checkpoint_contract = hashlib.sha256(
        json.dumps(
            checkpoint_contract_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    baseline_usage = {
        key: int((initial_usage or {}).get(key, 0))
        for key in (
            "billable_calls",
            "input_tokens",
            "output_tokens",
            "semantic_calls",
            "transport_retry_attempts",
        )
    }
    provider_initial_usage = dict(baseline_usage)
    if checkpoint_path is not None and checkpoint_path.is_file():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("contract_sha256") != checkpoint_contract:
            raise RawRequestIdentityMismatch(
                "LLM review checkpoint does not match the frozen review rows/package"
            )
        suggestions = [
            LLMReviewSuggestion.model_validate(item)
            for item in checkpoint.get("suggestions") or []
        ]
        checkpoint_baseline = {
            key: int(value)
            for key, value in (checkpoint.get("baseline_usage") or {}).items()
            if key in baseline_usage
        }
        if checkpoint_baseline:
            baseline_usage.update(checkpoint_baseline)
        provider_initial_usage = {
            key: int(value)
            for key, value in (checkpoint.get("usage") or {}).items()
            if key
            in {
                "billable_calls",
                "input_tokens",
                "output_tokens",
                "semantic_calls",
                "transport_retry_attempts",
            }
        }
        usage["cache_hits"] = int((checkpoint.get("usage") or {}).get("cache_hits") or 0)

    def _persist_checkpoint(snapshot: dict[str, int]) -> None:
        if on_usage is not None:
            on_usage(dict(snapshot))
        completed = sorted({item.review_row_id for item in suggestions})
        if on_progress is not None:
            on_progress(
                10.0 + 75.0 * len(completed) / max(1, len(by_id)),
                "Evidence-bound AI review",
                len(completed),
                len(by_id),
                "review rows",
            )
        if checkpoint_path is None:
            return
        _write_json(
            checkpoint_path,
            {
                "version": "literature-evidence-review-checkpoint-v1",
                "contract_sha256": checkpoint_contract,
                "document_id": document_id,
                "completed_review_row_ids": completed,
                "remaining_review_row_ids": sorted(set(by_id) - set(completed)),
                "suggestions": [item.model_dump(mode="json") for item in suggestions],
                "baseline_usage": baseline_usage,
                "usage": {**snapshot, "cache_hits": usage["cache_hits"]},
                "terminal": len(completed) == len(by_id),
            },
        )

    provider = BudgetedRoutedProvider(
        raw_capturing_provider,
        budget,
        enforce_cumulative_budget=enforce_cumulative_budget,
        preserve_max_output_tokens=True,
        initial_usage=provider_initial_usage,
        on_snapshot=_persist_checkpoint,
    )
    executor = create_routed_executor(routed_settings, provider=provider)
    run_start_usage = provider.snapshot()
    run_start_cache_hits = usage["cache_hits"]
    completed_ids = {item.review_row_id for item in suggestions}
    simple = [
        row
        for row in rows
        if str(row.get("review_row_id")) not in completed_ids
        and not _row_is_ambiguous(row)
    ]
    ambiguous = [
        row
        for row in rows
        if str(row.get("review_row_id")) not in completed_ids
        and _row_is_ambiguous(row)
    ]

    def _defer_rows(
        items: list[dict[str, Any]],
        *,
        reason: str,
        risk_flag: str,
        route: str | None = None,
    ) -> None:
        nonlocal suggestions
        for row in items:
            suggestions.append(
                deterministic_suggestion_for_row(
                    document_id=document_id, row=row, package=package
                ).model_copy(
                    update={
                        "reason": reason,
                        "suggested_decision": "defer",
                        "risk_flags": [risk_flag],
                        "suggestion_status": LLMSuggestionStatus.UNRESOLVED,
                        "provider_route": route,
                    }
                )
            )
        _persist_checkpoint(provider.snapshot())

    def _execute_chunk(
        chunk: list[dict[str, Any]],
        *,
        ambiguous_batch: bool,
    ) -> None:
        nonlocal suggestions
        task_type = (
            TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS
            if ambiguous_batch
            else TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW
        )
        # Keep field/unit catalogs compact; full dictionary is already in the workbook.
        row_payloads = [_build_row_payload(package, row) for row in chunk]
        field_hints = sorted(
            {
                str(item.get("canonical_field_code") or item.get("field_code") or "")
                for item in row_payloads
                if item.get("canonical_field_code") or item.get("field_code")
            }
        )
        payload = {
            "document_id": document_id,
            "Allowed_Field_Codes": field_hints or allowed_field_codes[:40],
            "Allowed_Units": allowed_units[:40],
            "extraction_prompt_version": EVIDENCE_BOUND_REVIEW_PROMPT_VERSION,
            "rows": row_payloads,
            "constraints": {
                "never_write_human_review_decision": True,
                "never_mark_human_accepted": True,
                "evidence_must_exist_in_Evidence_Index": True,
            },
        }
        try:
            result = executor.execute(
                context=TaskContext(
                    task_type=task_type,
                    complexity=(
                        TaskComplexity.COMPLEX
                        if ambiguous_batch
                        else TaskComplexity.SIMPLE
                    ),
                    document_id=document_id,
                    input_token_estimate=max(500, len(json.dumps(payload)) // 4),
                    has_ambiguous_fields=ambiguous_batch,
                    has_cross_table_context=ambiguous_batch,
                    risk_level=RiskLevel.HIGH if ambiguous_batch else RiskLevel.LOW,
                    metadata={"recovery_branch": "llm_review_chunk"},
                ),
                messages=[
                    {"role": "system", "content": prompt},
                    {
                        "role": "user",
                        "content": json.dumps(payload, ensure_ascii=False),
                    },
                ],
                response_model=EvidenceBoundReviewBatch,
                prompt_version=EVIDENCE_BOUND_REVIEW_PROMPT_VERSION,
                schema_version=LITERATURE_V2_STAGE4B1_SCHEMA_VERSION,
                allow_model_fallback=False,
            )
        except ContextWindowExceeded:
            if len(chunk) == 1:
                _defer_rows(
                    chunk,
                    reason="context_window_exceeded for single review row; deferred",
                    risk_flag="context_window_exceeded",
                    route=task_type.value,
                )
                return
            mid = max(1, len(chunk) // 2)
            _execute_chunk(chunk[:mid], ambiguous_batch=ambiguous_batch)
            _execute_chunk(chunk[mid:], ambiguous_batch=ambiguous_batch)
            return
        except (RawRequestIdentityMismatch, RawResponseCaptureError):
            # Request identity or capture persistence failures compromise the
            # audit trail and therefore remain global fail-closed conditions.
            raise
        except Exception as exc:
            _defer_rows(
                chunk,
                reason=(
                    "provider batch failed and was isolated as unresolved: "
                    f"{type(exc).__name__}"
                ),
                risk_flag="provider_batch_failed",
                route=task_type.value,
            )
            return
        usage["cache_hits"] += 1 if result.cache_hit else 0
        usage["input_tokens"] += int(result.input_tokens or 0)
        usage["output_tokens"] += int(result.output_tokens or 0)
        parsed = result.parsed_result
        if parsed is None:
            raise RuntimeError("evidence-bound review returned no parsed result")
        if not isinstance(parsed, EvidenceBoundReviewBatch):
            parsed = EvidenceBoundReviewBatch.model_validate(parsed)
        seen = {item.review_row_id for item in parsed.items}
        for item in parsed.items:
            row = by_id.get(item.review_row_id)
            if row is None:
                continue
            suggestions.append(
                _suggestion_from_model_item(
                    document_id=document_id,
                    row=row,
                    package=package,
                    item=item,
                    route=task_type.value,
                )
            )
        for row in chunk:
            rid = str(row.get("review_row_id"))
            if rid not in seen:
                suggestions.append(
                    deterministic_suggestion_for_row(
                        document_id=document_id, row=row, package=package
                    ).model_copy(
                        update={
                            "reason": "model omitted row; deferred via Python",
                            "suggested_decision": "defer",
                            "risk_flags": ["model_omitted_row"],
                            "suggestion_status": LLMSuggestionStatus.UNRESOLVED,
                            "provider_route": task_type.value,
                        }
                    )
                )
        _persist_checkpoint(provider.snapshot())

    def _batch(items: list[dict[str, Any]], *, ambiguous_batch: bool) -> None:
        if not items:
            return
        chunk_size = 2 if ambiguous_batch else 4
        for start in range(0, len(items), chunk_size):
            _execute_chunk(
                items[start : start + chunk_size],
                ambiguous_batch=ambiguous_batch,
            )

    try:
        _batch(simple, ambiguous_batch=False)
        _batch(ambiguous, ambiguous_batch=True)
    except ProviderBudgetExceeded:
        covered = {item.review_row_id for item in suggestions}
        _defer_rows(
            [row for row in rows if str(row.get("review_row_id")) not in covered],
            reason="budget_blocked during LLM review; deferred",
            risk_flag="budget_blocked",
        )
    usage["provider_calls"] = provider.billable_calls - run_start_usage["billable_calls"]
    usage["input_tokens"] = provider.input_tokens - run_start_usage["input_tokens"]
    usage["output_tokens"] = provider.output_tokens - run_start_usage["output_tokens"]
    usage["cache_hits"] -= run_start_cache_hits
    usage["cumulative_provider_calls"] = (
        provider.billable_calls - baseline_usage["billable_calls"]
    )
    usage["cumulative_input_tokens"] = provider.input_tokens - baseline_usage["input_tokens"]
    usage["cumulative_output_tokens"] = (
        provider.output_tokens - baseline_usage["output_tokens"]
    )
    usage["cumulative_cache_hits"] = run_start_cache_hits + usage["cache_hits"]
    _persist_checkpoint(provider.snapshot())
    return suggestions, usage


def generate_llm_review_artifacts(
    *,
    document_id: str,
    workbook_path: Path,
    stage3c_package_path: Path,
    output_dir: Path,
    allow_real_llm: bool = False,
    settings: Settings | None = None,
    budget: RealAPIBudget | None = None,
    on_usage: Callable[[dict[str, int]], None] | None = None,
    on_progress: Callable[[float, str, int, int, str], None] | None = None,
    initial_usage: dict[str, int] | None = None,
    enforce_cumulative_budget: bool = True,
) -> dict[str, Any]:
    """Produce suggestion sidecars + annotate workbook."""

    report_path = output_dir / "llm_review_report.json"
    prior_report: dict[str, Any] = {}
    if report_path.is_file():
        try:
            prior_report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prior_report = {}

    package = document_package_from_canonical_payload(
        json.loads(stage3c_package_path.read_text(encoding="utf-8"))
    )
    rows = _load_rows(workbook_path)
    usage = {"provider_calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_hits": 0}
    if allow_real_llm:
        if settings is None or budget is None:
            raise ValueError("real LLM review requires settings and budget")
        suggestions, usage = _run_llm_batches(
            settings=settings,
            document_id=document_id,
            rows=rows,
            package=package,
            budget=budget,
            capture_root=output_dir / "raw_provider_responses",
            checkpoint_path=output_dir / "llm_review_checkpoint.json",
            on_usage=on_usage,
            on_progress=on_progress,
            initial_usage=initial_usage,
            enforce_cumulative_budget=enforce_cumulative_budget,
        )
    else:
        suggestions = [
            deterministic_suggestion_for_row(
                document_id=document_id, row=row, package=package
            )
            for row in rows
        ]

    if on_progress is not None:
        on_progress(
            88.0,
            "Building provisional review artifacts",
            len(rows),
            len(rows),
            "review rows",
        )

    if any(item.suggestion_status.value in _FORBIDDEN_SUGGESTION_STATUSES for item in suggestions):
        raise RuntimeError("llm_validated_provisional must never be labeled human_accepted")

    suggested_evidence_ids = [
        evidence_id
        for suggestion in suggestions
        for evidence_id in suggestion.suggested_evidence_ids
    ]
    canonical_representatives, canonical_aliases = canonicalize_evidence_ids(
        package, suggested_evidence_ids
    )
    canonicalization = {
        "input_reference_count": len(suggested_evidence_ids),
        "unique_input_evidence_count": len(set(suggested_evidence_ids)),
        "canonical_representative_count": len(canonical_representatives),
        "alias_count": sum(len(values) for values in canonical_aliases.values()),
        "aliases_by_representative": {
            key: value for key, value in canonical_aliases.items() if value
        },
        "created_evidence_anchor_count": 0,
    }
    dependency_hash = llm_review_dependency_hash(stage3c_package_path)

    issues: list[dict[str, Any]] = []
    for suggestion in suggestions:
        if "python_rejected_suggestion" in suggestion.risk_flags:
            issues.append(
                {
                    "issue_code": "llm_suggestion_rejected",
                    "review_row_id": suggestion.review_row_id,
                    "flags": suggestion.risk_flags,
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "llm_review_suggestions.jsonl", suggestions)
    _write_jsonl(output_dir / "llm_review_issues.jsonl", issues)
    provisional = {
        "document_id": document_id,
        "status": "llm_validated_provisional",
        "note": "Suggestions only; not human_accepted",
        "human_accepted": False,
        "suggestion_count": len(suggestions),
        "package_ref": stage3c_package_path.as_posix(),
        "dependency_hash": dependency_hash,
        "evidence_canonicalization": canonicalization,
        "document_package": package.model_dump(mode="json"),
        "llm_review_suggestions": [
            item.model_dump(mode="json") for item in suggestions
        ],
    }
    _write_json(output_dir / "llm_provisional_document_package.json", provisional)

    decision_counts = Counter(item.suggested_decision for item in suggestions)
    status_counts = Counter(item.suggestion_status.value for item in suggestions)
    risk_counts = Counter(
        flag
        for item in suggestions
        for flag in item.risk_flags
        if flag in {"high_risk", "low_risk", "extractor_reviewer_disagree"}
        or flag.endswith("_risk")
    )
    # Also count generic high/low from flags.
    risk_level_counts = {
        "high": sum(1 for item in suggestions if "high_risk" in item.risk_flags),
        "low": sum(1 for item in suggestions if "low_risk" in item.risk_flags),
        "unspecified": sum(
            1
            for item in suggestions
            if "high_risk" not in item.risk_flags and "low_risk" not in item.risk_flags
        ),
        "flag_histogram": dict(risk_counts),
    }
    agree = sum(1 for item in suggestions if item.extractor_reviewer_agree is True)
    disagree = sum(1 for item in suggestions if item.extractor_reviewer_agree is False)

    sampling = human_review_sampling_plan(
        [item.model_dump(mode="json") for item in suggestions]
    )
    prior_provider_calls = int(
        prior_report.get("cumulative_provider_calls")
        or prior_report.get("provider_calls")
        or 0
    )
    prior_input_tokens = int(
        prior_report.get("cumulative_input_tokens")
        or prior_report.get("input_tokens")
        or 0
    )
    prior_output_tokens = int(
        prior_report.get("cumulative_output_tokens")
        or prior_report.get("output_tokens")
        or 0
    )
    prior_cache_hits = int(
        prior_report.get("cumulative_cache_hits")
        or prior_report.get("cache_hits")
        or 0
    )
    current_provider_calls = int(usage["provider_calls"])
    current_input_tokens = int(usage["input_tokens"])
    current_output_tokens = int(usage["output_tokens"])
    current_cache_hits = int(usage["cache_hits"])
    cumulative_provider_calls = int(
        usage.get("cumulative_provider_calls", prior_provider_calls + current_provider_calls)
    )
    cumulative_input_tokens = int(
        usage.get("cumulative_input_tokens", prior_input_tokens + current_input_tokens)
    )
    cumulative_output_tokens = int(
        usage.get("cumulative_output_tokens", prior_output_tokens + current_output_tokens)
    )
    cumulative_cache_hits = int(
        usage.get("cumulative_cache_hits", prior_cache_hits + current_cache_hits)
    )
    report = {
        "document_id": document_id,
        "provider_calls": cumulative_provider_calls,
        "input_tokens": cumulative_input_tokens,
        "output_tokens": cumulative_output_tokens,
        "cache_hits": cumulative_cache_hits,
        "cumulative_provider_calls": cumulative_provider_calls,
        "cumulative_input_tokens": cumulative_input_tokens,
        "cumulative_output_tokens": cumulative_output_tokens,
        "cumulative_cache_hits": cumulative_cache_hits,
        "current_run_provider_calls": current_provider_calls,
        "current_run_input_tokens": current_input_tokens,
        "current_run_output_tokens": current_output_tokens,
        "current_run_cache_hits": current_cache_hits,
        "mock_calls": 0,
        "fallback_calls": 0,
        "suggestion_counts": {
            **{str(k): int(v) for k, v in decision_counts.items()},
            **{str(k): int(v) for k, v in status_counts.items()},
        },
        "llm_accept": decision_counts.get("accept", 0),
        "llm_correct": decision_counts.get("correct", 0),
        "llm_reject": decision_counts.get("reject", 0),
        "llm_defer": decision_counts.get("defer", 0),
        "extractor_reviewer_agree": agree,
        "extractor_reviewer_disagree": disagree,
        "python_rejected_suggestions": len(issues),
        "risk_level_counts": risk_level_counts,
        "human_review_required_rows": sampling["human_review_required_rows"],
        "human_review_policy": sampling,
        "never_wrote_human_review_decision": True,
        "never_marked_llm_as_human_accepted": True,
        "status_vocabulary": [
            "human_accepted",
            "llm_suggested",
            "llm_validated_provisional",
            "unresolved",
        ],
        "schema_columns": list(ENTITY_SHEET_COLUMNS_WITH_LLM),
        "allow_real_llm": allow_real_llm,
        "enforce_cumulative_budget": enforce_cumulative_budget,
        "dependency_hash": dependency_hash,
        "evidence_canonicalization": canonicalization,
        "routes": {
            "simple": TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW.value,
            "ambiguous": TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS.value,
        },
    }
    _write_json(report_path, report)
    apply_suggestions_to_workbook(workbook_path, suggestions)
    return report
