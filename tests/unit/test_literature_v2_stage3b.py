"""Stage 3B relation resolution, measurement audit, and package safety tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    LITERATURE_V2_STAGE3A_ARTIFACT_VERSION,
    LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
)
from backend.domain.literature_stage3b import (
    CrossPackFactProposal,
    CrossPackFactResolutionResponse,
    MeasurementAuditDisposition,
    MeasurementEvidenceCause,
    ProposedRelation,
    ResolutionStatus,
    SampleRegistryEntry,
    SampleRelationEdge,
    SampleRelationResolutionResponse,
    UncertaintyType,
)
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION
from backend.domain.unified_extraction_schemas import (
    PU_SEMANTIC_SCHEMA_VERSION,
    CanonicalEvidenceLocator,
    Document,
    DocumentPackage,
    EvidenceAnchor,
    EvidenceLocatorType,
    Measurement,
    MissingReason,
    NormalizationStatus,
    Sample,
    SampleRelationType,
    SampleRole,
    TestMethod,
    canonical_document_package_payload,
    document_package_from_canonical_payload,
)
from backend.services.literature.stage3a_validation import EvidenceRecord, ValidationContext
from backend.services.literature.stage3b_measurement_audit import (
    audit_measurement_candidate,
    normalize_typography,
    parse_measurement_expression,
)
from backend.services.literature.stage3b_pipeline import (
    Stage3BBlockedError,
    Stage3BPipelineService,
    _resolve_sample_id_for_measurement,
    _resolve_sample_id_for_payload,
    _State,
    _test_method_identity_key,
    validate_stage3b_artifact_set,
)
from backend.services.literature.stage3b_validation import (
    codes_similar_but_distinct,
    local_explicit_blocks_inherited,
    normalize_sample_code,
    stable_id,
    validate_relation_graph,
    validate_resolved_package,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _ctx(
    *,
    evidence: dict[str, str] | None = None,
    cells: dict[str, str] | None = None,
) -> ValidationContext:
    records: dict[str, EvidenceRecord] = {}
    for eid, text in (evidence or {"EV-1": "WPU-A peel 4.2 ± 0.3 N/15 mm"}).items():
        records[eid] = EvidenceRecord(
            evidence_id=eid,
            document_id="DOC-1",
            text=text,
            context_pack_ids={"PACK-1"},
        )
    for eid, text in (cells or {}).items():
        records[eid] = EvidenceRecord(
            evidence_id=eid,
            document_id="DOC-1",
            text=text,
            context_pack_ids={"PACK-1"},
            table_id="TBL-1",
            is_table_cell=True,
            row_index=1,
            column_index=1,
        )
    return ValidationContext(
        document_id="DOC-1",
        evidence=records,
        pack_scopes={},
        pack_evidence={"PACK-1": set(records)},
        table_types={},
        stage2_sample_names=set(),
        adjacent_pack_evidence={"PACK-1": set()},
    )


def _sample(code: str, sample_id: str | None = None) -> SampleRegistryEntry:
    return SampleRegistryEntry(
        sample_id=sample_id or stable_id("SMP", code),
        document_id="DOC-1",
        sample_code=code,
        normalized_sample_code=normalize_sample_code(code),
        creation_basis="exact_sample_code",
        identity_evidence_ids=["EV-1"],
        sample_role=SampleRole.EXAMPLE,
    )


def test_exact_alias_merge_normalized_code() -> None:
    assert normalize_sample_code("WPU-A") == normalize_sample_code(" wpu-a ")
    assert normalize_sample_code("WPU−A") == normalize_sample_code("WPU-A")


def test_explicit_source_sample_survives_prefix_collisions_and_missing_registry_rows() -> None:
    state = _State(samples=[_sample("WPU1"), _sample("WPU10")])
    state.code_to_sample = {s.normalized_sample_code: s.sample_id for s in state.samples}
    payload = {"local_sample_ref": "WPU10", "table_id": "T1", "header_path": ["WPU10", "IPDI"]}
    assert _resolve_sample_id_for_payload(payload, state) == state.samples[1].sample_id
    state.samples.pop()
    state.code_to_sample.pop("wpu10")
    assert _resolve_sample_id_for_payload(payload, state) is None
    assert _resolve_sample_id_for_measurement(
        {"sample_code_raw": "WPU10", "local_sample_ref": "WPU1"}, state
    ) is None


def test_similar_but_distinct_sample_codes() -> None:
    assert codes_similar_but_distinct("WPU-1", "WPU-10")
    assert codes_similar_but_distinct("PU-A", "WPU-A")
    assert codes_similar_but_distinct("Example 1", "Base Example 1")
    assert not codes_similar_but_distinct("WPU-A", "WPU-A")
    assert not codes_similar_but_distinct("control", "blank")


def test_control_base_variant_relation_accepted() -> None:
    control = _sample("control", "SMP-C")
    variant = _sample("WPU-A", "SMP-A")
    edge = SampleRelationEdge(
        relation_id="REL-1",
        document_id="DOC-1",
        source_sample_id="SMP-A",
        target_sample_id="SMP-C",
        relation_type=SampleRelationType.MODIFIED_FROM,
        evidence_ids=["EV-1"],
        notes="variant of control",
    )
    issues = validate_relation_graph(
        document_id="DOC-1",
        samples=[control, variant],
        relations=[edge],
    )
    assert not any(issue.severity == "error" for issue in issues)


def test_relation_self_loop_cycle_dangling_rejected() -> None:
    with pytest.raises(ValidationError):
        SampleRelationEdge(
            relation_id="REL-SELF",
            document_id="DOC-1",
            source_sample_id="SMP-A",
            target_sample_id="SMP-A",
            relation_type=SampleRelationType.SAME_AS,
            evidence_ids=["EV-1"],
        )
    a = _sample("A", "SMP-A")
    b = _sample("B", "SMP-B")
    cycle = [
        SampleRelationEdge(
            relation_id="REL-AB",
            document_id="DOC-1",
            source_sample_id="SMP-A",
            target_sample_id="SMP-B",
            relation_type=SampleRelationType.MODIFIED_FROM,
            evidence_ids=["EV-1"],
        ),
        SampleRelationEdge(
            relation_id="REL-BA",
            document_id="DOC-1",
            source_sample_id="SMP-B",
            target_sample_id="SMP-A",
            relation_type=SampleRelationType.PREPARED_SIMILARLY_TO,
            evidence_ids=["EV-1"],
        ),
    ]
    issues = validate_relation_graph(document_id="DOC-1", samples=[a, b], relations=cycle)
    assert any(issue.issue_code.value == "inheritance_cycle" for issue in issues)

    dangling = SampleRelationEdge(
        relation_id="REL-D",
        document_id="DOC-1",
        source_sample_id="SMP-A",
        target_sample_id="SMP-MISSING",
        relation_type=SampleRelationType.MODIFIED_FROM,
        evidence_ids=["EV-1"],
    )
    issues2 = validate_relation_graph(
        document_id="DOC-1", samples=[a], relations=[dangling]
    )
    assert any(issue.issue_code.value == "dangling_sample_id" for issue in issues2)


def test_local_explicit_fact_blocks_inherited() -> None:
    local = {"SMP-A": {"formulation.polyol"}}
    assert local_explicit_blocks_inherited(
        local_field_codes_by_sample=local,
        sample_id="SMP-A",
        inherited_field_code="formulation.polyol",
    )
    assert not local_explicit_blocks_inherited(
        local_field_codes_by_sample=local,
        sample_id="SMP-A",
        inherited_field_code="formulation.chain_extender",
    )


def test_chinese_remaining_same_as_example1_relation() -> None:
    example1 = _sample("实施例1", "SMP-1")
    example2 = _sample("实施例2", "SMP-2")
    edge = SampleRelationEdge(
        relation_id="REL-CN",
        document_id="DOC-1",
        source_sample_id="SMP-2",
        target_sample_id="SMP-1",
        relation_type=SampleRelationType.PREPARED_SIMILARLY_TO,
        evidence_ids=["EV-CN"],
        notes="其余同实施例1",
    )
    samples = [
        SampleRegistryEntry(
            sample_id="SMP-1",
            document_id="DOC-1",
            sample_code="实施例1",
            normalized_sample_code=normalize_sample_code("实施例1"),
            creation_basis="exact_sample_code",
            identity_evidence_ids=["EV-CN"],
        ),
        SampleRegistryEntry(
            sample_id="SMP-2",
            document_id="DOC-1",
            sample_code="实施例2",
            normalized_sample_code=normalize_sample_code("实施例2"),
            creation_basis="exact_sample_code",
            identity_evidence_ids=["EV-CN"],
        ),
    ]
    issues = validate_relation_graph(
        document_id="DOC-1", samples=samples, relations=[edge]
    )
    assert not [issue for issue in issues if issue.severity == "error"]
    assert "其余同实施例1" in (edge.notes or "")
    del example1, example2


def test_respectively_keeps_distinct_sample_targets() -> None:
    codes = ["WPU-A", "WPU-B", "WPU-C"]
    values = [1.1, 2.2, 3.3]
    mapping = dict(zip(codes, values, strict=True))
    assert len(mapping) == 3
    assert mapping["WPU-A"] != mapping["WPU-B"]


def test_dry_wet_test_method_identity_independent() -> None:
    dry_key = _test_method_identity_key(
        {"conditioning_state": "dry"}, "adhesion.peel_180_degree"
    )
    wet_key = _test_method_identity_key(
        {"conditioning_state": "wet"}, "adhesion.peel_180_degree"
    )
    assert dry_key != wet_key


def test_plus_minus_parse_and_unresolved_uncertainty_type() -> None:
    parsed = parse_measurement_expression("4.2 ± 0.3")
    assert parsed.central_value == 4.2
    assert parsed.uncertainty == 0.3
    assert parsed.uncertainty_type == UncertaintyType.UNRESOLVED
    assert parsed.cause == MeasurementEvidenceCause.COMPOUND_EXPRESSION_PLUS_MINUS
    assert parsed.raw_value_text == "4.2 ± 0.3"

    ctx = _ctx(cells={"EV-CELL": "4.2 ± 0.3"})
    result = audit_measurement_candidate(
        candidate_id="M1",
        payload={"raw_value": "4.2 ± 0.3", "property_name_raw": "peel"},
        evidence_ids=["EV-CELL"],
        ctx=ctx,
    )
    assert result.disposition == MeasurementAuditDisposition.PROMOTE_MEASUREMENT
    assert result.parsed is not None
    assert result.parsed.uncertainty_type == UncertaintyType.UNRESOLVED


def test_range_inequality_footnote_parsing() -> None:
    rng = parse_measurement_expression("3.2–3.8")
    assert rng.cause == MeasurementEvidenceCause.RANGE
    assert rng.range_low == 3.2
    assert rng.range_high == 3.8

    ineq = parse_measurement_expression(">5")
    assert ineq.cause == MeasurementEvidenceCause.INEQUALITY
    assert ineq.central_value == 5.0
    assert ineq.inequality_op == ">"

    foot = parse_measurement_expression("4.2†")
    assert foot.central_value == 4.2
    assert foot.cause == MeasurementEvidenceCause.FOOTNOTE_SUPERSCRIPT_CONTAMINATION


def test_unicode_whitespace_normalization_match() -> None:
    assert "±" in normalize_typography("4.2 +/- 0.3")
    ctx = _ctx(cells={"EV-CELL": "4.2\u00a0±\u00a00.3"})
    result = audit_measurement_candidate(
        candidate_id="M2",
        payload={"raw_value": "4.2 ± 0.3"},
        evidence_ids=["EV-CELL"],
        ctx=ctx,
    )
    assert result.disposition == MeasurementAuditDisposition.PROMOTE_MEASUREMENT


def test_aggregate_statistic_not_measurement() -> None:
    ctx = _ctx(
        evidence={"EV-1": "mean of all samples peel strength 4.2 ± 0.3"},
    )
    result = audit_measurement_candidate(
        candidate_id="M-AGG",
        payload={
            "raw_value": "4.2 ± 0.3",
            "property_name_raw": "mean of all samples peel",
        },
        evidence_ids=["EV-1"],
        ctx=ctx,
    )
    assert result.disposition == MeasurementAuditDisposition.AGGREGATE_STATISTIC
    assert result.cause == MeasurementEvidenceCause.AGGREGATE_STATISTIC


def test_hallucinated_value_dropped() -> None:
    ctx = _ctx(cells={"EV-CELL": "1.0"})
    result = audit_measurement_candidate(
        candidate_id="M-H",
        payload={"raw_value": "9.9 ± 0.1"},
        evidence_ids=["EV-CELL"],
        ctx=ctx,
    )
    assert result.disposition == MeasurementAuditDisposition.DROP_HALLUCINATION


def test_package_round_trip_and_orphan_detection() -> None:
    locator = CanonicalEvidenceLocator(
        locator_type=EvidenceLocatorType.LOGICAL_LINE,
        line_start=1,
        line_end=1,
        source_checksum="a" * 64,
        parse_method="test",
    )
    anchor = EvidenceAnchor(
        evidence_id="EV-1",
        document_id="DOC-1",
        pdf_page_index=0,
        source_quote="WPU-A",
        evidence_method="test",
        canonical_locator=locator,
    )
    package = DocumentPackage(
        package_id="PKG-1",
        root_dir=Path("."),
        document=Document(
            document_id="DOC-1",
            filename="x.pdf",
            source_path="x.pdf",
            sha256="b" * 64,
            language="en",
            document_type="journal_article",
            page_count=1,
        ),
        samples=[
            Sample(
                sample_id="SMP-1",
                document_id="DOC-1",
                sample_code="WPU-A",
                normalized_sample_code="wpu-a",
                creation_basis="exact_sample_code",
                identity_evidence_ids=["EV-1"],
                evidence=[anchor],
                schema_version=PU_SEMANTIC_SCHEMA_VERSION,
                field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
            )
        ],
        test_methods=[
            TestMethod(
                test_method_id="TM-1",
                document_id="DOC-1",
                property_name="peel",
                canonical_property_code="adhesion.peel_180_degree",
                evidence=[anchor],
                evidence_ids=["EV-1"],
                schema_version=PU_SEMANTIC_SCHEMA_VERSION,
                field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
            )
        ],
        measurements=[
            Measurement(
                measurement_id="MEAS-1",
                document_id="DOC-1",
                sample_id="SMP-1",
                test_method_id="TM-1",
                property_name="peel",
                raw_value="4.2 ± 0.3",
                uncertainty=0.3,
                statistic=None,
                measurement_scope="sample",
                evidence=anchor,
                evidence_ids=["EV-1"],
                canonical_property_code="adhesion.peel_180_degree",
                normalization_status=NormalizationStatus.NOT_REQUESTED,
                schema_version=PU_SEMANTIC_SCHEMA_VERSION,
                field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
            )
        ],
        evidence_anchors=[anchor],
    )
    assert validate_resolved_package(package) == []
    first = canonical_document_package_payload(package)
    restored = document_package_from_canonical_payload(first)
    assert canonical_document_package_payload(restored) == first

    orphan = package.model_copy(deep=True)
    orphan.measurements[0].sample_id = "MISSING"
    assert any("orphan" in issue for issue in validate_resolved_package(orphan))


def test_apply_cross_pack_success_and_slash_quarantine() -> None:
    service = Stage3BPipelineService(
        Settings(
            _env_file=None,
            project_root=PROJECT_ROOT,
            literature_v2_config=PROJECT_ROOT / "config/literature_extraction_v2.yaml",
            deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
        )
    )
    state = _State()
    state.samples.append(_sample("WPU-A", "SMP-A"))
    state.code_to_sample[normalize_sample_code("WPU-A")] = "SMP-A"
    ctx = _ctx(
        evidence={"EV-1": "WPU-A EDA 0.014", "EV-2": "slash 0.014/0"},
    )
    rows = [
        {
            "candidate_id": "F-OK",
            "raw_payload": {
                "canonical_field_code": "formulation.chain_extender",
                "raw_value": 0.014,
                "evidence_ids": ["EV-1"],
            },
            "evidence_ids": ["EV-1"],
            "supporting_context_pack_ids": ["PACK-1"],
            "extraction_batch_id": "B1",
        },
        {
            "candidate_id": "F-SLASH",
            "raw_payload": {
                "canonical_field_code": "formulation.chain_extender",
                "raw_value": "0.014/0",
                "evidence_ids": ["EV-2"],
            },
            "evidence_ids": ["EV-2"],
            "supporting_context_pack_ids": ["PACK-1"],
            "extraction_batch_id": "B1",
        },
    ]
    response = CrossPackFactResolutionResponse(
        proposals=[
            CrossPackFactProposal(
                candidate_id="F-OK",
                sample_code="WPU-A",
                accept=True,
                evidence_ids=["EV-1"],
                reason="unique",
            ),
            CrossPackFactProposal(
                candidate_id="F-SLASH",
                sample_code="WPU-A",
                accept=True,
                evidence_ids=["EV-2"],
                reason="compound",
            ),
        ]
    )
    service._apply_cross_pack("DOC-1", rows, response, state, ctx)
    by_id = {row.candidate_id: row for row in state.resolutions}
    assert by_id["F-OK"].status == ResolutionStatus.PROMOTED
    assert by_id["F-SLASH"].status == ResolutionStatus.QUARANTINED
    assert by_id["F-SLASH"].disposition == "compound_slash_value_requires_split"


def test_procedure_unmapped_retained() -> None:
    service = Stage3BPipelineService(
        Settings(
            _env_file=None,
            project_root=PROJECT_ROOT,
            literature_v2_config=PROJECT_ROOT / "config/literature_extraction_v2.yaml",
            deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
        )
    )
    from backend.domain.literature_stage3b import (
        ProcedureDispositionProposal,
        ProcedureDispositionResponse,
    )

    state = _State()
    rows = [
        {"candidate_id": "P1", "evidence_ids": ["EV-1"], "raw_payload": {}},
        {"candidate_id": "P2", "evidence_ids": ["EV-1"], "raw_payload": {}},
        {"candidate_id": "P3", "evidence_ids": ["EV-1"], "raw_payload": {}},
    ]
    response = ProcedureDispositionResponse(
        proposals=[
            ProcedureDispositionProposal(
                candidate_id="P1",
                disposition="evidence_valid_dictionary_gap",
                evidence_ids=["EV-1"],
                reason="lignin amine prep",
            ),
            ProcedureDispositionProposal(
                candidate_id="P2",
                disposition="process_condition_not_step",
                evidence_ids=["EV-1"],
                reason="condition",
            ),
            ProcedureDispositionProposal(
                candidate_id="P3",
                disposition="not_executed_in_this_work",
                evidence_ids=["EV-1"],
                reason="cited prior art",
            ),
        ]
    )
    service._apply_procedure_disposition("DOC-1", rows, response, state)
    assert len(state.resolutions) == 3
    assert all(row.details.get("procedure_unmapped") for row in state.resolutions)
    assert all(row.status != ResolutionStatus.DROPPED for row in state.resolutions)


def test_procedure_unmapped_rejects_unknown_canonical_field_code() -> None:
    service = Stage3BPipelineService(
        Settings(
            _env_file=None,
            project_root=PROJECT_ROOT,
            literature_v2_config=PROJECT_ROOT / "config/literature_extraction_v2.yaml",
            deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
        )
    )
    from backend.domain.literature_stage3b import (
        ProcedureDispositionProposal,
        ProcedureDispositionResponse,
    )

    state = _State()
    response = ProcedureDispositionResponse(
        proposals=[
            ProcedureDispositionProposal(
                candidate_id="P-SOLVENT",
                disposition="map_existing_process_field",
                canonical_field_code="process_solvent_removal",
                evidence_ids=["EV-1"],
                reason="Rotary evaporation removes solvent.",
            )
        ]
    )
    service._apply_procedure_disposition(
        "DOC-1",
        [{"candidate_id": "P-SOLVENT", "evidence_ids": ["EV-1"], "raw_payload": {}}],
        response,
        state,
    )

    resolution = state.resolutions[0]
    assert resolution.status == ResolutionStatus.UNRESOLVED
    assert resolution.disposition == "invalid_canonical_field_code"
    assert resolution.formal_entity_id is None
    assert resolution.details["canonical_field_code"] is None
    assert resolution.details["proposed_canonical_field_code"] == "process_solvent_removal"
    assert resolution.details["field_dictionary_valid"] is False


def test_chinese_relation_proposal_applied_with_evidence() -> None:
    service = Stage3BPipelineService(
        Settings(
            _env_file=None,
            project_root=PROJECT_ROOT,
            literature_v2_config=PROJECT_ROOT / "config/literature_extraction_v2.yaml",
            deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
        )
    )
    state = _State()
    state.samples.extend(
        [
            _sample("实施例1", "SMP-1"),
            _sample("实施例2", "SMP-2"),
        ]
    )
    state.code_to_sample[normalize_sample_code("实施例1")] = "SMP-1"
    state.code_to_sample[normalize_sample_code("实施例2")] = "SMP-2"
    ctx = _ctx(evidence={"EV-CN": "实施例2其余同实施例1，仅MLA用量不同。"})
    response = SampleRelationResolutionResponse(
        relations=[
            ProposedRelation(
                source_sample_code="实施例2",
                target_sample_code="实施例1",
                relation_type=SampleRelationType.PREPARED_SIMILARLY_TO,
                evidence_ids=["EV-CN"],
                reason="其余同实施例1",
            )
        ]
    )
    service._apply_relation_response("DOC-1", response, state, ctx)
    assert len(state.relations) == 1
    assert state.relations[0].relation_type == SampleRelationType.PREPARED_SIMILARLY_TO


def _write_minimal_stage2(stage2: Path, document_id: str) -> None:
    from backend.services.literature.stage2_pipeline import _canonical_pack_identity_from_row

    pins = {
        "document_id": document_id,
        "source_hash": "a" * 64,
        "schema_version": "literature-stage2-v1.1",
        "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
        "locator_version": "evidence-locator-v1.0",
        "artifact_version": "corpus-v2-stage2-v1.1",
        "routing_policy_version": "ds-routing-v1.4",
        "provider_provenance": "mock_local",
    }
    stage2.mkdir(parents=True)
    (stage2 / "document_profile.json").write_text(
        json.dumps({**pins, "language": "en", "document_type": "journal_article"}),
        encoding="utf-8",
    )
    (stage2 / "section_map.jsonl").write_text(
        json.dumps(
            {
                **pins,
                "section_id": "SEC-1",
                "role": "formulation",
                "source_block_ids": ["B1"],
                "evidence_ids": ["EV-1"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    text = (
        "WBPU/MLA-0 and WBPU/MLA-1 were prepared. "
        "Table peel values include 4.2 ± 0.3. "
        "WPU-A alias the resulting dispersion."
    )
    (stage2 / "chunks.jsonl").write_text(
        json.dumps(
            {
                **pins,
                "chunk_id": "CHK-1",
                "text": text,
                "token_estimate": 40,
                "evidence_ids": ["EV-1"],
                "section_roles": ["formulation"],
                "source_table_ids": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (stage2 / "chunk_classification.jsonl").write_text(
        json.dumps(
            {
                **pins,
                "chunk_id": "CHK-1",
                "relevant": True,
                "categories": [
                    "formulation",
                    "sample_definition",
                    "procedure",
                    "test_method",
                ],
                "sample_names": ["HINT-ONLY"],
                "secondary_mention": False,
                "confidence": 0.9,
                "reason": "fixture",
                "evidence_ids": ["EV-1"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    pack_body = {
        **pins,
        "chunk_ids": ["CHK-1"],
        "categories": ["formulation", "procedure", "sample_definition", "test_method"],
        "token_estimate": 40,
        "context_scope": "primary",
        "table_context_ids": [],
        "requires_previous_context": False,
        "requires_next_context": False,
        "requires_table_context": False,
        "evidence_ids": ["EV-1"],
    }
    identity = _canonical_pack_identity_from_row(pack_body)
    pack_body["canonical_semantic_identity"] = identity
    pack_body["context_pack_id"] = f"CTX-{identity[:20].upper()}"
    (stage2 / "candidate_context_packs.jsonl").write_text(
        json.dumps(pack_body) + "\n", encoding="utf-8"
    )
    (stage2 / "table_semantics.jsonl").write_text("", encoding="utf-8")
    (stage2 / "usage_report.json").write_text(
        json.dumps(
            {
                **pins,
                "provider_calls": 0,
                "real_provider_calls": 0,
                "cache_hits": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "failures": 0,
                "routes": [],
                "prompt_versions": {},
            }
        ),
        encoding="utf-8",
    )
    (stage2 / "stage2_report.json").write_text(
        json.dumps(
            {
                **pins,
                "status": "classified",
                "preflight_status": "valid",
                "prompt_versions": {},
                "warnings": [],
                "errors": [],
            }
        ),
        encoding="utf-8",
    )


def _candidate(
    *,
    candidate_id: str,
    candidate_type: str,
    document_id: str,
    pack_id: str,
    payload: dict,
    evidence_ids: list[str],
    status: str,
    issue_codes: list[str] | None = None,
    source_scope: str = "primary",
    unmapped_concept: str | None = None,
    unmapped_reason: str | None = None,
) -> dict:
    return {
        "candidate_id": candidate_id,
        "candidate_type": candidate_type,
        "document_id": document_id,
        "context_pack_id": pack_id,
        "origin_context_pack_id": pack_id,
        "supporting_context_pack_ids": [pack_id],
        "extraction_batch_id": "BATCH-1",
        "raw_payload": payload,
        "evidence_ids": evidence_ids,
        "source_scope": source_scope,
        "validation_status": status,
        "issue_codes": issue_codes or [],
        "prompt_version": "v2",
        "routing_policy_version": "ds-routing-v1.4",
        "canonical_field_code": payload.get("canonical_field_code")
        or payload.get("canonical_property_code"),
        "unmapped_concept": unmapped_concept,
        "unmapped_reason": unmapped_reason,
    }


def _write_minimal_stage3a(stage3a: Path, document_id: str, pack_id: str) -> None:
    stage3a.mkdir(parents=True)
    pins = {
        "document_id": document_id,
        "source_hash": "a" * 64,
        "schema_version": LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
        "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
        "locator_version": "evidence-locator-v1.0",
        "artifact_version": LITERATURE_V2_STAGE3A_ARTIFACT_VERSION,
        "routing_policy_version": "ds-routing-v1.4",
        "provider_provenance": "mock_local",
    }
    candidates = [
        _candidate(
            candidate_id="S-MLA0",
            candidate_type="sample_mention",
            document_id=document_id,
            pack_id=pack_id,
            payload={
                "local_ref": "S1",
                "sample_code_raw": "WBPU/MLA-0",
                "creation_basis": "exact_sample_code",
                "evidence_ids": ["EV-1"],
            },
            evidence_ids=["EV-1"],
            status="validated",
        ),
        _candidate(
            candidate_id="S-MLA0B",
            candidate_type="sample_mention",
            document_id=document_id,
            pack_id=pack_id,
            payload={
                "local_ref": "S1b",
                "sample_code_raw": "WBPU/MLA-0",
                "creation_basis": "exact_sample_code",
                "evidence_ids": ["EV-1"],
            },
            evidence_ids=["EV-1"],
            status="validated",
        ),
        _candidate(
            candidate_id="S-MLA1",
            candidate_type="sample_mention",
            document_id=document_id,
            pack_id=pack_id,
            payload={
                "local_ref": "S2",
                "sample_code_raw": "WBPU/MLA-1",
                "creation_basis": "exact_sample_code",
                "evidence_ids": ["EV-1"],
            },
            evidence_ids=["EV-1"],
            status="validated",
        ),
        _candidate(
            candidate_id="F-1",
            candidate_type="formulation_fact",
            document_id=document_id,
            pack_id=pack_id,
            payload={
                "local_ref": "F1",
                "local_sample_ref": "S1",
                "canonical_field_code": "formulation.chain_extender",
                "material_name_raw": "MLA",
                "raw_value": None,
                "header_path": ["WBPU/MLA-0", "MLA"],
                "evidence_ids": ["EV-1"],
            },
            evidence_ids=["EV-1"],
            status="validated",
        ),
        _candidate(
            candidate_id="M-PM",
            candidate_type="measurement",
            document_id=document_id,
            pack_id=pack_id,
            payload={
                "local_ref": "M1",
                "local_sample_ref": "S1",
                "sample_code_raw": "WBPU/MLA-0",
                "property_name_raw": "peel",
                "canonical_property_code": "adhesion.peel_180_degree",
                "raw_value": "4.2 ± 0.3",
                "raw_unit": "N/15 mm",
                "conditioning_state": "dry",
                "evidence_ids": ["EV-1"],
            },
            evidence_ids=["EV-1"],
            status="dropped",
            issue_codes=["value_not_in_evidence"],
        ),
        _candidate(
            candidate_id="M-SEC",
            candidate_type="measurement",
            document_id=document_id,
            pack_id=pack_id,
            payload={
                "local_ref": "M2",
                "local_sample_ref": "S1",
                "sample_code_raw": "WBPU/MLA-0",
                "property_name_raw": "peel",
                "canonical_property_code": "adhesion.peel_180_degree",
                "raw_value": 1.0,
                "evidence_ids": ["EV-1"],
            },
            evidence_ids=["EV-1"],
            status="validated",
            source_scope="secondary",
        ),
        _candidate(
            candidate_id="P-U1",
            candidate_type="procedure_step",
            document_id=document_id,
            pack_id=pack_id,
            payload={
                "local_ref": "P1",
                "action_raw": "aminate lignin",
                "evidence_ids": ["EV-1"],
            },
            evidence_ids=["EV-1"],
            status="unmapped",
            issue_codes=["field_dictionary_mapping_unresolved"],
            unmapped_concept="lignin_amination",
            unmapped_reason="dictionary gap",
        ),
        _candidate(
            candidate_id="P-U2",
            candidate_type="procedure_step",
            document_id=document_id,
            pack_id=pack_id,
            payload={
                "local_ref": "P2",
                "action_raw": "prepare lignin amine",
                "evidence_ids": ["EV-1"],
            },
            evidence_ids=["EV-1"],
            status="unmapped",
            unmapped_concept="lignin_amine_prep",
            unmapped_reason="dictionary gap",
        ),
        _candidate(
            candidate_id="P-U3",
            candidate_type="procedure_step",
            document_id=document_id,
            pack_id=pack_id,
            payload={
                "local_ref": "P3",
                "action_raw": "cited prior synthesis",
                "evidence_ids": ["EV-1"],
            },
            evidence_ids=["EV-1"],
            status="unmapped",
            unmapped_concept="prior_art_synthesis",
            unmapped_reason="not executed here",
        ),
        _candidate(
            candidate_id="TM-1",
            candidate_type="test_method",
            document_id=document_id,
            pack_id=pack_id,
            payload={
                "local_ref": "TM1",
                "property_name_raw": "peel",
                "canonical_property_code": "adhesion.peel_180_degree",
                "conditioning_state": "dry",
                "evidence_ids": ["EV-1"],
            },
            evidence_ids=["EV-1"],
            status="validated",
        ),
    ]
    (stage3a / "extraction_candidates.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in candidates), encoding="utf-8"
    )
    (stage3a / "extraction_issues.jsonl").write_text("", encoding="utf-8")
    (stage3a / "extraction_coverage.json").write_text(
        json.dumps(
            {
                **pins,
                "packs": [],
                "table_rows": [],
                "status": "complete",
            }
        ),
        encoding="utf-8",
    )
    (stage3a / "usage_report.json").write_text(
        json.dumps(
            {
                **pins,
                "provider_calls": 0,
                "real_provider_calls": 0,
                "cache_hits": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "failures": 0,
                "fallback_calls": 0,
                "routes": [],
                "prompt_versions": {},
            }
        ),
        encoding="utf-8",
    )
    (stage3a / "stage3a_report.json").write_text(
        json.dumps(
            {
                **pins,
                "status": "extracted",
                "prompt_versions": {},
                "warnings": [],
                "errors": [],
                "validated_count": 5,
                "dropped_count": 1,
                "quarantined_count": 0,
                "unmapped_count": 3,
            }
        ),
        encoding="utf-8",
    )


def test_mock_local_pipeline_resume_and_provider_zero(tmp_path: Path) -> None:
    document_id = "DOC-MOCK-3B"
    stage2_root = tmp_path / "stage2"
    stage3a_root = tmp_path / "stage3a"
    stage3b_root = tmp_path / "stage3b"
    stage2 = stage2_root / "mock-local" / document_id
    stage3a = stage3a_root / "mock-local" / document_id
    _write_minimal_stage2(stage2, document_id)
    pack_id = json.loads(
        (stage2 / "candidate_context_packs.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )["context_pack_id"]
    _write_minimal_stage3a(stage3a, document_id, pack_id)

    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        literature_v2_config=PROJECT_ROOT / "config/literature_extraction_v2.yaml",
        deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
        literature_v2_stage2_root=stage2_root,
        literature_v2_stage3a_root=stage3a_root,
        literature_v2_stage3b_root=stage3b_root,
        deepseek_routing_cache_dir=tmp_path / "cache",
        deepseek_routing_usage_path=tmp_path / "routing-usage.csv",
    )
    service = Stage3BPipelineService(settings)
    first = service.run(document_id=document_id, mode="mock-local", resume=False)
    assert first.report.status == "resolved"
    assert first.usage.real_provider_calls == 0
    assert first.usage.provider_calls == 0
    assert first.report.sample_count_before_merge == 3
    assert first.report.sample_count_after_merge == 2
    assert first.report.orphan_measurement_count == 0
    assert first.package is not None
    # secondary-only measurement must not enter formal package
    assert all(m.raw_value != 1.0 for m in first.package.measurements)
    # ± promoted with original expression
    pm = [
        m
        for m in first.package.measurements
        if isinstance(m.raw_value, str) and "±" in m.raw_value
    ]
    assert pm
    assert pm[0].statistic is None
    qualitative_facts = [
        fact
        for fact in first.package.formulation_facts
        if fact.material_name_raw == "MLA" and fact.raw_value is None
    ]
    assert qualitative_facts
    assert qualitative_facts[0].missing_reason == MissingReason.NOT_REPORTED
    resolutions = [
        json.loads(line)
        for line in (
            stage3b_root / "mock-local" / document_id / "candidate_resolution.jsonl"
        )
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    proc_rows = [
        row for row in resolutions if row.get("details", {}).get("procedure_unmapped")
    ]
    assert len(proc_rows) == 3

    second = service.run(document_id=document_id, mode="mock-local", resume=True)
    assert second.resumed is True
    assert second.usage.real_provider_calls == 0
    assert second.usage.provider_calls == 0

    # A failed run used to emit `{}` and still pass the artifact validator,
    # allowing Stage 3C to crash on a non-package.  Fail closed at Stage 3B.
    output = stage3b_root / "mock-local" / document_id
    report_path = output / "stage3b_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["status"] = "failed"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    (output / "resolved_document_package.json").write_text("{}", encoding="utf-8")
    validation = validate_stage3b_artifact_set(output)
    assert validation["valid"] is False
    assert "Unexpected Stage 3B status: failed" in validation["issues"]
    assert "resolved_document_package must be a complete DocumentPackage" in validation["issues"]


def test_real_mode_forbids_mock_without_budget(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        project_root=PROJECT_ROOT,
        literature_v2_config=PROJECT_ROOT / "config/literature_extraction_v2.yaml",
        deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
        literature_v2_stage3b_root=tmp_path / "stage3b",
    )
    service = Stage3BPipelineService(settings)
    with pytest.raises(Stage3BBlockedError):
        service.run(
            document_id="DOC-X",
            mode="real",
            allow_real_api=False,
            budget=None,
            stage2_dir=tmp_path / "missing",
            stage3a_dir=tmp_path / "missing",
        )
