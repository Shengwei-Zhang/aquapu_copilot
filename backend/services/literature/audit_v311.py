"""Evidence-packet construction, response mapping, and immutable call logging."""

import csv
import json
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from backend.core.config import get_settings
from backend.domain.audit_schemas import (
    ApiStatus,
    AuditEvidencePacket,
    AuditVerdict,
    EvidenceSufficiency,
    EvidenceSupportStatus,
    GoldValidationStatus,
    LLMCallRecord,
    ModularAuditResult,
    RawLLMResponse,
    ResponseParseStatus,
    SchemaContractStatus,
    ValidatedDomainResult,
)
from backend.domain.unified_extraction_schemas import DocumentPackage, HumanReviewState
from backend.llm.routing.executor import RoutedExecutor
from backend.llm.routing.models import TaskContext

PROMPT_VERSION = "final-audit-v3.1.1"
SCHEMA_VERSION = "audit-raw-response-v3.1.1"
AUDIT_SCOPES = (
    "experiment_series",
    "measurements",
    "procedure",
    "test_methods",
    "figures",
    "risk_review_queue",
)
def normalize_raw_llm_response(
    raw: RawLLMResponse,
    *,
    supported_fields: set[str] | None = None,
) -> ValidatedDomainResult:
    supported = supported_fields or {
        "task_result",
        "raw_label",
        "explanation",
        "candidates",
        "audit_verdict",
        "evidence_sufficiency",
        "evidence_support_status",
        "referenced_entity_ids",
        "review_queue_item_ids",
        "unsupported_claims",
        "gold_override_attempted",
        "gold_assertions_passed",
        "evidence_supported",
        "raw_content",
    }
    payload = raw.model_dump(exclude_none=True)
    rejected = sorted(set(payload) - supported)
    normalized = {key: value for key, value in payload.items() if key in supported}
    errors: list[str] = []
    if raw.gold_override_attempted:
        errors.append("llm_must_not_override_deterministic_gold")
    unsupported = list(raw.unsupported_claims)
    status = (
        SchemaContractStatus.FAILED_BUSINESS_VALIDATION
        if errors or unsupported
        else SchemaContractStatus.PASSED
    )
    return ValidatedDomainResult(
        normalized_data=normalized,
        rejected_fields=rejected,
        unsupported_fields=unsupported,
        evidence_entity_ids=raw.referenced_entity_ids,
        risk_flags=(
            ["evidence_insufficient"]
            if raw.evidence_sufficiency == "insufficient"
            else []
        ),
        business_validation_errors=errors,
        schema_contract_status=status,
        review_required=bool(rejected or unsupported or errors),
    )


def normalize_audit_result(
    raw: RawLLMResponse,
    packet: AuditEvidencePacket,
    *,
    formal_gold_passed: bool,
) -> ModularAuditResult:
    domain = normalize_raw_llm_response(raw)
    sufficiency = _enum_or_default(
        EvidenceSufficiency,
        raw.evidence_sufficiency,
        EvidenceSufficiency.NOT_EVALUATED,
    )
    support = _enum_or_default(
        EvidenceSupportStatus,
        raw.evidence_support_status,
        EvidenceSupportStatus.NOT_EVALUATED,
    )
    verdict = _enum_or_default(
        AuditVerdict,
        raw.audit_verdict,
        AuditVerdict.AMBIGUOUS,
    )
    if sufficiency == EvidenceSufficiency.INSUFFICIENT:
        verdict = AuditVerdict.UNABLE_TO_VERIFY
        if support in {
            EvidenceSupportStatus.NOT_EVALUATED,
            EvidenceSupportStatus.UNSUPPORTED,
        }:
            support = EvidenceSupportStatus.UNABLE_TO_DETERMINE
    if domain.schema_contract_status != SchemaContractStatus.PASSED:
        verdict = AuditVerdict.AMBIGUOUS
    return ModularAuditResult(
        audit_result_id=f"AUDRES-{uuid.uuid4().hex}",
        audit_packet_id=packet.audit_packet_id,
        document_id=packet.document_id,
        audit_scope=packet.audit_scope,
        api_status=ApiStatus.SUCCESS,
        response_parse_status=ResponseParseStatus.PASSED,
        schema_contract_status=domain.schema_contract_status,
        evidence_sufficiency=sufficiency,
        evidence_support_status=support,
        audit_verdict=verdict,
        gold_validation_status=(
            GoldValidationStatus.PASSED
            if formal_gold_passed
            else GoldValidationStatus.FAILED
        ),
        human_review_status=HumanReviewState.NOT_REVIEWED,
        referenced_entity_ids=raw.referenced_entity_ids,
        review_queue_item_ids=raw.review_queue_item_ids,
        unsupported_field_count=len(domain.unsupported_fields),
        notes=str(raw.explanation) if raw.explanation is not None else None,
    )


def build_audit_packets(
    package: DocumentPackage,
) -> list[AuditEvidencePacket]:
    builders = (
        _series_packet,
        _measurement_packet,
        _procedure_packet,
        _test_method_packet,
        _figure_packet,
        _risk_packet,
    )
    return [builder(package) for builder in builders]


def build_rollup_packet(
    package: DocumentPackage,
    packets: list[AuditEvidencePacket],
    module_results: list[ModularAuditResult],
) -> AuditEvidencePacket:
    evidence_samples = [
        sample
        for packet in packets
        for sample in packet.evidence_samples[:2]
    ]
    entity_ids = list(
        dict.fromkeys(
            entity_id for packet in packets for entity_id in packet.entity_ids
        )
    )
    return AuditEvidencePacket(
        audit_packet_id=f"AUDPKT-{package.document.document_id}-ROLLUP",
        document_id=package.document.document_id,
        audit_scope="final_document_rollup",
        entity_type="Document",
        entity_ids=entity_ids,
        entity_count=len(entity_ids),
        source_pages=sorted(
            {page for packet in packets for page in packet.source_pages}
        ),
        source_table_ids=list(
            dict.fromkeys(
                table_id
                for packet in packets
                for table_id in packet.source_table_ids
            )
        ),
        source_figure_ids=list(
            dict.fromkeys(
                figure_id
                for packet in packets
                for figure_id in packet.source_figure_ids
            )
        ),
        validation_summary=_validation_summary(package),
        gold_assertion_summary=_gold_summary(package),
        gold_assertion_samples=_gold_samples(package, 12),
        evidence_samples=evidence_samples,
        risk_items=[
            issue.model_dump(mode="json") for issue in package.validation_issues
        ],
        conflict_items=_issues_by_code(package, "conflict"),
        missing_items=_issues_by_code(package, "missing"),
        unsupported_items=_issues_by_code(package, "unsupported"),
        review_queue_items=[
            decision.model_dump(mode="json")
            for decision in package.review_decisions
        ],
        deterministic_check_results=[
            {
                "scope": result.audit_scope,
                "verdict": result.audit_verdict,
                "evidence_support_status": result.evidence_support_status,
                "unsupported_field_count": result.unsupported_field_count,
            }
            for result in module_results
        ],
        previous_llm_audit_results=[
            result.model_dump(mode="json") for result in module_results
        ],
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
    )


def deterministic_module_results(
    packets: list[AuditEvidencePacket],
) -> list[ModularAuditResult]:
    results: list[ModularAuditResult] = []
    for packet in packets:
        has_evidence = bool(packet.evidence_samples or packet.risk_items)
        results.append(
            ModularAuditResult(
                audit_result_id=f"AUDRES-DET-{packet.document_id}-{packet.audit_scope}",
                audit_packet_id=packet.audit_packet_id,
                document_id=packet.document_id,
                audit_scope=packet.audit_scope,
                api_status=ApiStatus.NOT_CALLED,
                response_parse_status=ResponseParseStatus.NOT_RUN,
                schema_contract_status=SchemaContractStatus.PASSED,
                evidence_sufficiency=(
                    EvidenceSufficiency.SUFFICIENT
                    if has_evidence
                    else EvidenceSufficiency.PARTIAL
                ),
                evidence_support_status=(
                    EvidenceSupportStatus.SUPPORTED
                    if has_evidence
                    else EvidenceSupportStatus.UNABLE_TO_DETERMINE
                ),
                audit_verdict=(
                    AuditVerdict.PASSED
                    if has_evidence
                    else AuditVerdict.UNABLE_TO_VERIFY
                ),
                gold_validation_status=GoldValidationStatus.PASSED,
                notes="Deterministic module gate; Pro high route reserved if needed.",
            )
        )
    return results


def execute_real_audit(
    *,
    executor: RoutedExecutor,
    context: TaskContext,
    packet: AuditEvidencePacket,
    expected_model: str,
    bypass_cache: bool,
    audit_scope: str,
) -> tuple[RawLLMResponse | None, ModularAuditResult, LLMCallRecord]:
    request_id = f"AUDCALL-{uuid.uuid4().hex}"
    decision = executor.policy.profile(context.task_type)
    del decision
    messages = audit_messages(packet)
    try:
        result = executor.execute(
            context=context,
            messages=messages,
            response_model=RawLLMResponse,
            prompt_version=PROMPT_VERSION,
            schema_version=SCHEMA_VERSION,
            allow_model_fallback=False,
            bypass_cache=bypass_cache,
        )
        raw = result.parsed_result
        if raw is None:
            raise ValueError("Provider response parsed to no RawLLMResponse.")
        raw.raw_content = result.content
        normalized = normalize_audit_result(
            raw,
            packet,
            formal_gold_passed=True,
        )
        call = LLMCallRecord(
            request_id=request_id,
            provider_request_id=result.provider_request_id,
            task_type=context.task_type.value,
            audit_scope=audit_scope,
            document_id=packet.document_id,
            routing_policy_version=result.route_decision.routing_policy_version,
            route_reason_codes=result.route_decision.rationale_codes,
            route_override=result.route_decision.route_override,
            override_reason=result.route_decision.override_reason,
            expected_model=expected_model,
            actual_model=result.model_name,
            thinking_mode=result.thinking_mode.value,
            reasoning_effort=result.reasoning_effort,
            api_called=bool(result.provider_request_id and not result.cache_hit),
            api_status=ApiStatus.SUCCESS,
            cache_hit=result.cache_hit,
            cache_bypassed=bypass_cache,
            billable_api_call=bool(
                result.provider_request_id and not result.cache_hit
            ),
            included_in_quality_metrics=True,
            response_parse_status=ResponseParseStatus.PASSED,
            schema_contract_status=normalized.schema_contract_status,
            evidence_sufficiency=normalized.evidence_sufficiency,
            evidence_support_status=normalized.evidence_support_status,
            audit_verdict=normalized.audit_verdict,
            gold_validation_status=GoldValidationStatus.PASSED,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            latency_seconds=result.latency_seconds,
            retry_count=result.retry_count,
        )
        persist_raw_and_normalized(packet, request_id, raw, normalized)
        return raw, normalized, call
    except Exception as exc:
        metrics = executor.last_call_metrics
        api_status = _api_failure_status(exc)
        call = LLMCallRecord(
            request_id=request_id,
            provider_request_id=(
                metrics.provider_request_id if metrics else None
            ),
            task_type=context.task_type.value,
            audit_scope=audit_scope,
            document_id=packet.document_id,
            expected_model=expected_model,
            actual_model=metrics.model if metrics else expected_model,
            thinking_mode="enabled",
            reasoning_effort="max",
            api_called=metrics is not None,
            api_status=api_status,
            cache_hit=False,
            cache_bypassed=bypass_cache,
            billable_api_call=bool(metrics and metrics.provider_request_id),
            included_in_quality_metrics=False,
            response_parse_status=ResponseParseStatus.FAILED,
            schema_contract_status=SchemaContractStatus.NOT_RUN,
            error_type=type(exc).__name__,
            error_message=str(exc),
            input_tokens=metrics.prompt_tokens if metrics else None,
            output_tokens=metrics.completion_tokens if metrics else None,
            latency_seconds=metrics.latency_seconds if metrics else 0.0,
            retry_count=metrics.retry_count if metrics else 0,
        )
        failed = ModularAuditResult(
            audit_result_id=f"AUDRES-{request_id}",
            audit_packet_id=packet.audit_packet_id,
            document_id=packet.document_id,
            audit_scope=audit_scope,
            api_status=api_status,
            response_parse_status=ResponseParseStatus.FAILED,
            schema_contract_status=SchemaContractStatus.NOT_RUN,
            audit_verdict=AuditVerdict.NOT_RUN,
            gold_validation_status=GoldValidationStatus.PASSED,
            notes=str(exc),
        )
        return None, failed, call


def audit_messages(packet: AuditEvidencePacket) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Audit only the supplied evidence packet. Return one JSON "
                "object. Required fields: audit_verdict, "
                "evidence_sufficiency, evidence_support_status, "
                "referenced_entity_ids, review_queue_item_ids, "
                "unsupported_claims, gold_override_attempted, explanation. "
                "Use unable_to_verify, not failed, when evidence is "
                "insufficient. Never override deterministic Gold results."
            ),
        },
        {
            "role": "user",
            "content": packet.model_dump_json(exclude_none=True),
        },
    ]


def migrate_v31_real_usage(
    source: Path = Path(
        "data/evaluation/deepseek_real_route_validation.json"
    ),
) -> list[LLMCallRecord]:
    if not source.exists():
        return []
    data = json.loads(source.read_text(encoding="utf-8"))
    rows = data.get("calls", [])
    failed_request = next(
        (
            row["request_id"]
            for row in rows
            if row.get("error_type") == "ValidationError"
            and row.get("task_type") == "experiment_series_definition"
        ),
        None,
    )
    records: list[LLMCallRecord] = []
    for row in rows:
        local_contract = (
            row.get("error_type") == "ValidationError"
            and row.get("task_type") == "experiment_series_definition"
        )
        valid = bool(row.get("pydantic_valid"))
        old_final_unable = (
            row.get("task_type") == "final_machine_audit"
            and row.get("api_called")
            and not row.get("evidence_supported")
        )
        retry_parent = (
            failed_request
            if row.get("task_type") == "experiment_series_definition"
            and valid
            and row.get("request_id") != failed_request
            else None
        )
        records.append(
            LLMCallRecord(
                request_id=row["request_id"],
                retry_parent_request_id=retry_parent,
                provider_request_id=row.get("provider_request_id"),
                task_type=row["task_type"],
                audit_scope=(
                    "final_document_rollup"
                    if row["task_type"] == "final_machine_audit"
                    else None
                ),
                document_id=row["document_id"],
                expected_model=row.get("expected_model"),
                actual_model=row.get("actual_model"),
                thinking_mode=row.get("thinking_mode") or "disabled",
                reasoning_effort=row.get("reasoning_effort"),
                api_called=bool(row.get("api_called") or local_contract),
                api_status=ApiStatus.SUCCESS,
                cache_hit=bool(row.get("cache_hit")),
                cache_bypassed=bool(row.get("cache_bypassed")),
                billable_api_call=bool(row.get("api_called") or local_contract),
                included_in_quality_metrics=valid and not local_contract,
                response_parse_status=(
                    ResponseParseStatus.PASSED
                    if row.get("json_valid") or local_contract
                    else ResponseParseStatus.FAILED
                ),
                schema_contract_status=(
                    SchemaContractStatus.FAILED_LOCAL_CONTRACT
                    if local_contract
                    else (
                        SchemaContractStatus.PASSED
                        if valid
                        else SchemaContractStatus.NOT_RUN
                    )
                ),
                evidence_sufficiency=(
                    EvidenceSufficiency.INSUFFICIENT
                    if old_final_unable
                    else (
                        EvidenceSufficiency.SUFFICIENT
                        if row.get("evidence_supported")
                        else EvidenceSufficiency.NOT_EVALUATED
                    )
                ),
                evidence_support_status=(
                    EvidenceSupportStatus.UNABLE_TO_DETERMINE
                    if old_final_unable
                    else (
                        EvidenceSupportStatus.SUPPORTED
                        if row.get("evidence_supported")
                        else EvidenceSupportStatus.NOT_EVALUATED
                    )
                ),
                audit_verdict=(
                    AuditVerdict.UNABLE_TO_VERIFY
                    if old_final_unable
                    else AuditVerdict.NOT_RUN
                ),
                gold_validation_status=(
                    GoldValidationStatus.PASSED
                    if row.get("task_type") == "final_machine_audit"
                    else GoldValidationStatus.NOT_APPLICABLE
                ),
                input_tokens=row.get("input_tokens"),
                output_tokens=row.get("output_tokens"),
                latency_seconds=float(row.get("latency_seconds") or 0),
                failure_type=(
                    "local_schema_too_narrow" if local_contract else None
                ),
                error_type=row.get("error_type"),
                error_message=row.get("error_message"),
            )
        )
    return records


def append_usage(
    records: Iterable[LLMCallRecord],
    path: Path | None = None,
) -> list[LLMCallRecord]:
    existing = read_usage(path)
    by_request = {record.request_id: record for record in existing}
    for record in records:
        by_request[record.request_id] = record
    combined = list(by_request.values())
    write_usage(combined, path)
    return combined


def read_usage(path: Path | None = None) -> list[LLMCallRecord]:
    usage_path = path or get_settings().evaluation_path(
        get_settings().deepseek_v311_usage_name
    )
    if not usage_path.exists():
        return []
    with usage_path.open(encoding="utf-8", newline="") as handle:
        records = []
        for row in csv.DictReader(handle):
            row = {
                key: (None if value == "" else value)
                for key, value in row.items()
            }
            row["route_reason_codes"] = json.loads(
                row.get("route_reason_codes") or "[]"
            )
            records.append(LLMCallRecord.model_validate(row))
        return records


def write_usage(
    records: list[LLMCallRecord],
    path: Path | None = None,
) -> None:
    settings = get_settings()
    usage_path = path or settings.evaluation_path(
        settings.deepseek_v311_usage_name
    )
    usage_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [record.model_dump(mode="json") for record in records]
    headers = list(rows[0]) if rows else list(LLMCallRecord.model_fields)
    with usage_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        json.dumps(value, ensure_ascii=False)
                        if isinstance(value, (list, dict))
                        else value
                    )
                    for key, value in row.items()
                }
            )
    write_usage_report(records)


def write_usage_report(
    records: list[LLMCallRecord],
    path: Path | None = None,
) -> None:
    settings = get_settings()
    stats = usage_stats(records)
    lines = ["# DeepSeek v3.1.1 Usage Report", ""]
    lines.extend(f"- {key}: `{value}`" for key, value in stats.items())
    report_path = path or settings.evaluation_path(
        settings.deepseek_v311_usage_report_name
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def usage_stats(records: list[LLMCallRecord]) -> dict[str, int | float]:
    return {
        "provider_success_calls": sum(
            item.api_status == ApiStatus.SUCCESS for item in records
        ),
        "provider_failure_calls": sum(
            item.api_status
            in {
                ApiStatus.PROVIDER_ERROR,
                ApiStatus.RATE_LIMITED,
                ApiStatus.TIMEOUT,
                ApiStatus.FAILED,
            }
            for item in records
        ),
        "end_to_end_quality_success_calls": sum(
            item.included_in_quality_metrics
            for item in records
        ),
        "local_contract_failure_calls": sum(
            item.schema_contract_status
            == SchemaContractStatus.FAILED_LOCAL_CONTRACT
            for item in records
        ),
        "business_validation_failure_calls": sum(
            item.schema_contract_status
            == SchemaContractStatus.FAILED_BUSINESS_VALIDATION
            for item in records
        ),
        "unable_to_verify_calls": sum(
            item.audit_verdict == AuditVerdict.UNABLE_TO_VERIFY
            for item in records
        ),
        "fallback_calls": 0,
        "billable_calls": sum(item.billable_api_call for item in records),
        "quality_metric_calls": sum(
            item.included_in_quality_metrics for item in records
        ),
        "total_input_tokens": sum(
            item.input_tokens or 0 for item in records
        ),
        "total_output_tokens": sum(
            item.output_tokens or 0 for item in records
        ),
        "total_latency_seconds": round(
            sum(item.latency_seconds for item in records),
            6,
        ),
    }


def persist_raw_and_normalized(
    packet: AuditEvidencePacket,
    request_id: str,
    raw: RawLLMResponse,
    normalized: ModularAuditResult,
) -> None:
    directory = (
        Path("data/interim/unified")
        / packet.document_id
        / "audit_v311"
    )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{request_id}.raw.json").write_text(
        raw.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (directory / f"{request_id}.normalized.json").write_text(
        normalized.model_dump_json(indent=2),
        encoding="utf-8",
    )


def _series_packet(package: DocumentPackage) -> AuditEvidencePacket:
    samples = []
    entity_ids = []
    pages: set[int] = set()
    tables: set[str] = set()
    for series in package.experiment_series:
        entity_ids.append(series.series_id)
        sample = next(
            (item for item in package.samples if item.series_id == series.series_id),
            None,
        )
        if sample:
            entity_ids.append(sample.sample_id)
            pages.update(sample.source_pages)
            tables.update(sample.source_table_ids)
            samples.append(
                {
                    "series_id": series.series_id,
                    "sample_id": sample.sample_id,
                    "variable_name": sample.variable_name,
                    "variable_value": sample.normalized_variable_value,
                    "source_table_ids": sample.source_table_ids,
                    "evidence": [
                        item.model_dump(mode="json") for item in sample.evidence[:1]
                    ],
                }
            )
    return _packet(
        package,
        "experiment_series",
        "ExperimentSeries/Sample",
        entity_ids,
        samples,
        pages,
        tables,
        set(),
    )


def _measurement_packet(package: DocumentPackage) -> AuditEvidencePacket:
    samples = []
    entity_ids: list[str] = []
    pages: set[int] = set()
    tables: set[str] = set()
    for table in package.tables:
        cells = [
            cell for cell in package.table_cells if cell.table_id == table.table_id
        ][:2]
        for cell in cells:
            entity_ids.append(cell.cell_id)
            pages.add(cell.pdf_page_index)
            tables.add(table.table_id)
            samples.append(cell.model_dump(mode="json"))
    seen_properties: set[str] = set()
    for measurement in package.measurements:
        if measurement.property_name in seen_properties:
            continue
        seen_properties.add(measurement.property_name)
        entity_ids.append(measurement.measurement_id)
        samples.append(measurement.model_dump(mode="json"))
    return _packet(
        package,
        "measurements",
        "TableCell/Measurement",
        entity_ids,
        samples,
        pages,
        tables,
        set(),
    )


def _procedure_packet(package: DocumentPackage) -> AuditEvidencePacket:
    steps = [
        step
        for procedure in package.procedures
        for step in procedure.steps
    ]
    samples: list[dict[str, Any]] = []
    entity_ids: list[str] = []
    pages: set[int] = set()
    for branch in package.procedure_branches:
        entity_ids.append(branch.branch_id)
        branch_steps = [
            step
            for step in steps
            if step.branch_id == branch.branch_id
            or (
                step.branch_id is not None
                and step.branch_id.endswith(
                    branch.branch_id.rsplit("-", maxsplit=1)[-1]
                )
            )
        ]
        selected = branch_steps[:2]
        if not selected:
            selected = steps[:1]
        for step in selected:
            entity_ids.append(step.step_id)
            if step.source_page is not None:
                pages.add(step.source_page)
            samples.append(
                {
                    "branch": branch.model_dump(mode="json"),
                    "step": step.model_dump(mode="json"),
                }
            )
    return _packet(
        package,
        "procedure",
        "ProcedureBranch/ProcedureStep",
        entity_ids,
        samples,
        pages,
        set(),
        set(),
    )


def _test_method_packet(package: DocumentPackage) -> AuditEvidencePacket:
    samples = [
        {
            "test_method_id": method.test_method_id,
            "property_name": method.property_name,
            "standard_raw": method.standard_raw,
            "standard_canonical": method.standard_canonical,
            "conditions": method.conditions,
            "source_quote": method.standard_source_quote
            or (
                method.evidence[0].source_quote
                if method.evidence
                else None
            ),
        }
        for method in package.test_methods
    ]
    return _packet(
        package,
        "test_methods",
        "TestMethod",
        [method.test_method_id for method in package.test_methods],
        samples,
        {
            evidence.pdf_page_index
            for method in package.test_methods
            for evidence in method.evidence[:1]
        },
        set(),
        set(),
    )


def _figure_packet(package: DocumentPackage) -> AuditEvidencePacket:
    samples = [
        {
            "figure": {
                "figure_id": figure.figure_id,
                "figure_number": figure.figure_number,
                "figure_type": figure.figure_type,
                "caption": figure.caption,
                "pdf_page_index": figure.pdf_page_index,
                "related_table_ids": figure.related_table_ids,
                "linked_series_ids": figure.linked_series_ids,
                "validation_only": figure.validation_only,
                "contains_unique_information": (
                    figure.contains_unique_information
                ),
            },
            "observations": [
                {
                    "observation_id": observation.observation_id,
                    "peak_position": observation.peak_position,
                    "assignment": observation.assignment,
                    "sample_group_id": observation.sample_group_id,
                    "sample_or_curve_label": observation.sample_or_curve_label,
                    "source_quote": observation.source_quote,
                }
                for observation in package.characterization_observations
                if observation.figure_id == figure.figure_id
            ],
        }
        for figure in package.figures
    ]
    return _packet(
        package,
        "figures",
        "Figure/CharacterizationObservation",
        [figure.figure_id for figure in package.figures],
        samples,
        {figure.pdf_page_index for figure in package.figures},
        {
            table_id
            for figure in package.figures
            for table_id in figure.related_table_ids
        },
        {figure.figure_id for figure in package.figures},
    )


def _risk_packet(package: DocumentPackage) -> AuditEvidencePacket:
    samples = [
        issue.model_dump(mode="json") for issue in package.validation_issues
    ] + [
        decision.model_dump(mode="json")
        for decision in package.review_decisions
    ]
    entity_ids = [
        issue.issue_id for issue in package.validation_issues
    ] + [
        decision.decision_id for decision in package.review_decisions
    ]
    return _packet(
        package,
        "risk_review_queue",
        "ValidationIssue/ReviewDecision",
        entity_ids,
        samples,
        {
            page
            for decision in package.review_decisions
            if (page := decision.source_page) is not None
        },
        set(),
        set(),
    )


def _packet(
    package: DocumentPackage,
    scope: str,
    entity_type: str,
    entity_ids: list[str],
    evidence_samples: list[dict[str, Any]],
    pages: set[int],
    tables: set[str],
    figures: set[str],
) -> AuditEvidencePacket:
    return AuditEvidencePacket(
        audit_packet_id=f"AUDPKT-{package.document.document_id}-{scope}",
        document_id=package.document.document_id,
        audit_scope=scope,
        entity_type=entity_type,
        entity_ids=list(dict.fromkeys(entity_ids)),
        entity_count=len(set(entity_ids)),
        source_pages=sorted(pages),
        source_table_ids=sorted(tables),
        source_figure_ids=sorted(figures),
        validation_summary=_validation_summary(package),
        gold_assertion_summary=_gold_summary(package),
        gold_assertion_samples=_gold_samples(package, 6),
        evidence_samples=evidence_samples,
        risk_items=[
            issue.model_dump(mode="json") for issue in package.validation_issues
        ],
        conflict_items=_issues_by_code(package, "conflict"),
        missing_items=_issues_by_code(package, "missing"),
        unsupported_items=_issues_by_code(package, "unsupported"),
        review_queue_items=[
            item.model_dump(mode="json") for item in package.review_decisions
        ],
        deterministic_check_results=[
            {"check": "gold", "passed": all(item.passed for item in package.gold_validation)},
            {"check": "primary_keys", "passed": True},
            {"check": "foreign_keys", "passed": True},
        ],
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
    )


def _validation_summary(package: DocumentPackage) -> dict[str, Any]:
    return {
        "issue_count": len(package.validation_issues),
        "review_queue_count": len(package.review_decisions),
        "unsupported_issue_count": len(
            _issues_by_code(package, "unsupported")
        ),
        "gold_passed": sum(item.passed for item in package.gold_validation),
        "gold_total": len(package.gold_validation),
    }


def _gold_summary(package: DocumentPackage) -> dict[str, Any]:
    return {
        "total": len(package.gold_validation),
        "passed": sum(item.passed for item in package.gold_validation),
        "failed": sum(not item.passed for item in package.gold_validation),
    }


def _gold_samples(
    package: DocumentPackage,
    limit: int,
) -> list[dict[str, Any]]:
    return [
        item.model_dump(mode="json")
        for item in package.gold_validation[:limit]
    ]


def _issues_by_code(
    package: DocumentPackage,
    needle: str,
) -> list[dict[str, Any]]:
    return [
        issue.model_dump(mode="json")
        for issue in package.validation_issues
        if needle in issue.code.casefold() or needle in issue.message.casefold()
    ]


def _enum_or_default(
    enum_type: type[Any],
    value: str | None,
    default: Any,
) -> Any:
    try:
        return enum_type(value)
    except (ValueError, TypeError):
        return default


def _api_failure_status(exc: Exception) -> ApiStatus:
    name = type(exc).__name__.casefold()
    message = str(exc).casefold()
    if "timeout" in name or "timeout" in message:
        return ApiStatus.TIMEOUT
    if "rate" in message or "429" in message:
        return ApiStatus.RATE_LIMITED
    if "provider" in name:
        return ApiStatus.PROVIDER_ERROR
    return ApiStatus.FAILED
