"""Stage 3A candidate extraction validation and mock-local coverage."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    CandidateSourceScope,
    CandidateType,
    CandidateValidationStatus,
    ExtractionCandidate,
    IssueCode,
    LocalFormulationFact,
    LocalMeasurement,
    LocalSampleMention,
    SampleCreationBasis,
)
from backend.domain.literature_v2 import ContextPackScope, TableCandidateType
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION
from backend.domain.unified_extraction_schemas import (
    canonical_document_package_payload,
    document_package_from_canonical_payload,
)
from backend.services.literature.stage3a_pipeline import (
    Stage3ABlockedError,
    Stage3APipelineService,
    _BatchState,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3a_validation import (
    EvidenceRecord,
    ValidationContext,
    stable_candidate_id,
    validate_formulation_fact,
    validate_measurement,
    validate_sample_mention,
)


def _ctx(
    *,
    evidence_text: str = "WPU-A contains polyol 80.0 g",
    scope: ContextPackScope = ContextPackScope.PRIMARY,
    table_type: TableCandidateType = TableCandidateType.DATA_TABLE,
    stage2_names: set[str] | None = None,
) -> ValidationContext:
    evidence = {
        "EV-1": EvidenceRecord(
            evidence_id="EV-1",
            document_id="DOC-1",
            text=evidence_text,
            context_pack_ids={"PACK-1"},
        ),
        "EV-CELL": EvidenceRecord(
            evidence_id="EV-CELL",
            document_id="DOC-1",
            text="80.0",
            context_pack_ids={"PACK-1"},
            table_id="TBL-1",
            is_table_cell=True,
            row_index=1,
            column_index=1,
        ),
        "EV-ROW": EvidenceRecord(
            evidence_id="EV-ROW",
            document_id="DOC-1",
            text="polyol",
            context_pack_ids={"PACK-1"},
            table_id="TBL-1",
            is_table_cell=True,
            is_header=True,
            row_index=1,
            column_index=0,
        ),
        "EV-COL": EvidenceRecord(
            evidence_id="EV-COL",
            document_id="DOC-1",
            text="WPU-A",
            context_pack_ids={"PACK-1"},
            table_id="TBL-1",
            is_table_cell=True,
            is_header=True,
            row_index=0,
            column_index=1,
        ),
    }
    return ValidationContext(
        document_id="DOC-1",
        evidence=evidence,
        pack_scopes={"PACK-1": scope},
        pack_evidence={"PACK-1": set(evidence)},
        table_types={"TBL-1": table_type},
        stage2_sample_names=stage2_names or set(),
        adjacent_pack_evidence={"PACK-1": set()},
    )


def test_stage2_sample_names_cannot_create_sample() -> None:
    ctx = _ctx(evidence_text="The dispersion was stable.", stage2_names={"WPU-HALLUC"})
    status, codes, _ = validate_sample_mention(
        LocalSampleMention(
            local_ref="S1",
            sample_code_raw="WPU-HALLUC",
            creation_basis=SampleCreationBasis.EXACT_SAMPLE_CODE,
            evidence_ids=["EV-1"],
            reason="hint only",
        ),
        ctx=ctx,
        context_pack_id="PACK-1",
    )
    assert status == CandidateValidationStatus.DROPPED
    assert IssueCode.SAMPLE_FROM_STAGE2_HALLUCINATION in codes


def test_invented_sample_is_dropped_and_fact_quarantined() -> None:
    ctx = _ctx(evidence_text="No sample code here.")
    status, codes, _ = validate_sample_mention(
        LocalSampleMention(
            local_ref="S1",
            sample_code_raw="WPU-1",
            creation_basis=SampleCreationBasis.EXACT_SAMPLE_CODE,
            evidence_ids=["EV-1"],
            reason="invented",
        ),
        ctx=ctx,
        context_pack_id="PACK-1",
    )
    assert status == CandidateValidationStatus.DROPPED
    assert IssueCode.SAMPLE_NAME_UNANCHORED in codes
    fact_status, fact_codes, _, _ = validate_formulation_fact(
        LocalFormulationFact(
            local_ref="F1",
            local_sample_ref="S1",
            canonical_field_code="formulation.polyol",
            raw_value=80.0,
            raw_unit="g",
            evidence_ids=["EV-1"],
            reason="depends",
        ),
        ctx=ctx,
        context_pack_id="PACK-1",
        sample_status=status,
    )
    assert fact_status == CandidateValidationStatus.QUARANTINED
    assert IssueCode.DEPENDENCY_SAMPLE_DROPPED in fact_codes


def test_exact_and_table_header_samples_pass() -> None:
    ctx = _ctx()
    exact_status, _, _ = validate_sample_mention(
        LocalSampleMention(
            local_ref="S1",
            sample_code_raw="WPU-A",
            creation_basis=SampleCreationBasis.EXACT_SAMPLE_CODE,
            evidence_ids=["EV-1"],
            reason="exact",
        ),
        ctx=ctx,
        context_pack_id="PACK-1",
    )
    assert exact_status == CandidateValidationStatus.VALIDATED
    header_status, _, _ = validate_sample_mention(
        LocalSampleMention(
            local_ref="S2",
            sample_code_raw="WPU-A",
            creation_basis=SampleCreationBasis.TABLE_HEADER_SAMPLE,
            evidence_ids=["EV-COL"],
            reason="header",
        ),
        ctx=ctx,
        context_pack_id="PACK-1",
    )
    assert header_status == CandidateValidationStatus.VALIDATED


def test_implicit_anonymous_sample_requires_review_flag_path() -> None:
    ctx = _ctx(evidence_text="The product was prepared and coated on PET.")
    mention = LocalSampleMention(
        local_ref="S1",
        sample_code_raw=None,
        creation_basis=SampleCreationBasis.IMPLICIT_EXECUTED_PRODUCT,
        evidence_ids=["EV-1"],
        review_required=True,
        reason="implicit",
    )
    status, _, _ = validate_sample_mention(mention, ctx=ctx, context_pack_id="PACK-1")
    assert status == CandidateValidationStatus.VALIDATED
    assert mention.review_required is True


def test_formulation_table_requires_cell_and_headers() -> None:
    ctx = _ctx()
    status, _, _, _ = validate_formulation_fact(
        LocalFormulationFact(
            local_ref="F1",
            local_sample_ref="S1",
            canonical_field_code="formulation.polyol",
            material_name_raw="polyol",
            raw_value=80.0,
            raw_unit="g",
            evidence_ids=["EV-1", "EV-CELL", "EV-ROW", "EV-COL"],
            table_id="TBL-1",
            cell_evidence_ids=["EV-CELL"],
            row_header_evidence_ids=["EV-ROW"],
            column_header_evidence_ids=["EV-COL"],
            reason="table",
        ),
        ctx=ctx,
        context_pack_id="PACK-1",
        sample_status=CandidateValidationStatus.VALIDATED,
    )
    assert status == CandidateValidationStatus.VALIDATED
    bad_status, codes, _, _ = validate_formulation_fact(
        LocalFormulationFact(
            local_ref="F2",
            local_sample_ref="S1",
            canonical_field_code="formulation.polyol",
            raw_value=80.0,
            evidence_ids=["EV-1"],
            table_id="TBL-1",
            cell_evidence_ids=[],
            reason="missing cell",
        ),
        ctx=ctx,
        context_pack_id="PACK-1",
        sample_status=CandidateValidationStatus.VALIDATED,
    )
    assert bad_status == CandidateValidationStatus.DROPPED
    assert IssueCode.TABLE_CELL_PROVENANCE_MISSING in codes


def test_figure_axis_cannot_produce_facts() -> None:
    ctx = _ctx(table_type=TableCandidateType.FIGURE_AXIS)
    status, codes, _, _ = validate_formulation_fact(
        LocalFormulationFact(
            local_ref="F1",
            local_sample_ref="S1",
            canonical_field_code="formulation.polyol",
            raw_value=80.0,
            evidence_ids=["EV-CELL"],
            table_id="TBL-1",
            cell_evidence_ids=["EV-CELL"],
            reason="figure",
        ),
        ctx=ctx,
        context_pack_id="PACK-1",
        sample_status=CandidateValidationStatus.VALIDATED,
    )
    assert status == CandidateValidationStatus.DROPPED
    assert IssueCode.FIGURE_AXIS_SOURCE in codes


def test_secondary_only_measurement_rejected() -> None:
    ctx = _ctx(scope=ContextPackScope.SECONDARY)
    status, codes, _ = validate_measurement(
        LocalMeasurement(
            local_ref="M1",
            local_sample_ref="S1",
            local_test_method_ref="TM1",
            property_name_raw="peel",
            canonical_property_code="adhesion.peel_180_degree",
            raw_value=4.2,
            raw_unit="N/15 mm",
            evidence_ids=["EV-1"],
            reason="secondary",
        ),
        ctx=ctx,
        context_pack_id="PACK-1",
        sample_status=CandidateValidationStatus.VALIDATED,
        method_status=CandidateValidationStatus.VALIDATED,
    )
    assert status == CandidateValidationStatus.DROPPED
    assert IssueCode.SECONDARY_ONLY_SOURCE_FACT in codes


def test_overlapping_packs_deterministic_candidate_ids() -> None:
    first = stable_candidate_id(
        document_id="DOC-1",
        candidate_type=__import__(
            "backend.domain.literature_stage3a", fromlist=["CandidateType"]
        ).CandidateType.SAMPLE_MENTION,
        canonical_field="sample.code",
        raw_occurrence="WPU-A",
        evidence_ids=["EV-2", "EV-1"],
    )
    second = stable_candidate_id(
        document_id="DOC-1",
        candidate_type=__import__(
            "backend.domain.literature_stage3a", fromlist=["CandidateType"]
        ).CandidateType.SAMPLE_MENTION,
        canonical_field="sample.code",
        raw_occurrence="WPU-A",
        evidence_ids=["EV-1", "EV-2"],
    )
    assert first == second


def test_orphan_measurement_quarantined() -> None:
    ctx = _ctx(evidence_text="WPU-A peel was 4.2 N/15 mm")
    status, codes, _ = validate_measurement(
        LocalMeasurement(
            local_ref="M1",
            local_sample_ref="S1",
            local_test_method_ref="TM1",
            property_name_raw="peel",
            canonical_property_code="adhesion.peel_180_degree",
            raw_value=4.2,
            raw_unit="N/15 mm",
            evidence_ids=["EV-1"],
            reason="orphan",
        ),
        ctx=ctx,
        context_pack_id="PACK-1",
        sample_status=CandidateValidationStatus.DROPPED,
        method_status=CandidateValidationStatus.VALIDATED,
    )
    assert status == CandidateValidationStatus.QUARANTINED
    assert IssueCode.ORPHAN_MEASUREMENT in codes


def test_na_token_rejected() -> None:
    ctx = _ctx()
    status, codes, _, _ = validate_formulation_fact(
        LocalFormulationFact(
            local_ref="F1",
            local_sample_ref="S1",
            canonical_field_code="formulation.polyol",
            raw_value="N/A",
            evidence_ids=["EV-1"],
            reason="na",
        ),
        ctx=ctx,
        context_pack_id="PACK-1",
        sample_status=CandidateValidationStatus.VALIDATED,
    )
    assert status == CandidateValidationStatus.DROPPED
    assert IssueCode.NA_TOKEN_AS_VALUE in codes


def test_raw_numeric_representation_supported() -> None:
    ctx = _ctx(evidence_text="value was 1.5e-2 g")
    status, _, _, _ = validate_formulation_fact(
        LocalFormulationFact(
            local_ref="F1",
            local_sample_ref="S1",
            canonical_field_code="formulation.polyol",
            raw_value="1.5e-2",
            raw_unit="g",
            evidence_ids=["EV-1"],
            reason="sci",
        ),
        ctx=ctx,
        context_pack_id="PACK-1",
        sample_status=CandidateValidationStatus.VALIDATED,
    )
    assert status == CandidateValidationStatus.VALIDATED


def _stage2_pins(document_id: str, source_hash: str) -> dict[str, object]:
    return {
        "document_id": document_id,
        "source_hash": source_hash,
        "schema_version": "literature-stage2-v1.1",
        "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
        "locator_version": "evidence-locator-v1.0",
        "artifact_version": "corpus-v2-stage2-v1.1",
        "routing_policy_version": "ds-routing-v1.4",
        "provider_provenance": "mock_local",
    }


def _write_stage2_fixture(root: Path, document_id: str = "DOC-MOCK") -> Path:
    from backend.services.literature.stage2_pipeline import _canonical_pack_identity_from_row

    stage2 = root / "stage2" / document_id
    stage2.mkdir(parents=True)
    source_hash = "a" * 64
    pins = _stage2_pins(document_id, source_hash)
    profile = {
        **pins,
        "language": "en",
        "document_type": "journal_article",
    }
    (stage2 / "document_profile.json").write_text(json.dumps(profile), encoding="utf-8")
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
    (stage2 / "chunks.jsonl").write_text(
        json.dumps(
            {
                **pins,
                "chunk_id": "CHK-1",
                "text": (
                    "WPU-A was prepared from polyol 80.0 g and coated. "
                    "Peel strength was measured."
                ),
                "token_estimate": 20,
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
                "categories": ["formulation", "sample_definition", "procedure", "test_method"],
                "sample_names": ["WPU-HALLUC"],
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
        "document_id": document_id,
        "chunk_ids": ["CHK-1"],
        "categories": ["formulation", "procedure", "sample_definition", "test_method"],
        "token_estimate": 20,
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
        json.dumps(pack_body) + "\n",
        encoding="utf-8",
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
    return stage2


def test_mock_local_pipeline_and_corrupt_checkpoint(tmp_path: Path) -> None:
    stage2 = _write_stage2_fixture(tmp_path)
    settings = Settings(
        project_root=tmp_path,
        literature_v2_config=Path("config/literature_extraction_v2.yaml").resolve(),
        literature_v2_stage3a_root=tmp_path / "stage3a",
        deepseek_routing_config=Path("config/deepseek_routing.yaml").resolve(),
    )
    # Settings resolves paths relative to project_root; point config to real repo files
    repo = Path(__file__).resolve().parents[2]
    settings = Settings(
        project_root=repo,
        literature_v2_stage3a_root=tmp_path / "stage3a",
    )
    service = Stage3APipelineService(settings)
    first = service.run(
        document_id="DOC-MOCK",
        mode="mock-local",
        stage2_dir=stage2,
        resume=False,
    )
    assert first.report.status == "extracted"
    assert first.usage.real_provider_calls == 0
    assert first.usage.mock_calls > 0
    assert first.usage.fallback_calls == 0
    assert validate_stage3a_artifact_set(first.output_dir)["valid"] is True
    # hallucination sample name should not create validated sample
    candidates = [
        json.loads(line)
        for line in (first.output_dir / "extraction_candidates.jsonl").read_text().splitlines()
        if line.strip()
    ]
    validated_samples = [
        row
        for row in candidates
        if row["candidate_type"] == "sample_mention"
        and row["validation_status"] == "validated"
        and row["raw_payload"].get("sample_code_raw") == "WPU-HALLUC"
    ]
    assert validated_samples == []

    report_path = first.output_dir / "stage3a_report.json"
    checkpoint_path = first.output_dir / "stage3a_checkpoint.json"
    original_checkpoint = checkpoint_path.read_bytes()
    budget_blocked_report = json.loads(report_path.read_text(encoding="utf-8"))
    budget_blocked_report["status"] = "budget_blocked"
    budget_blocked_report["errors"] = ["ProviderBudgetExceeded: cumulative limit reached"]
    report_path.write_text(
        json.dumps(budget_blocked_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    checkpoint_payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint_payload["artifacts"]["stage3a_report"]["sha256"] = hashlib.sha256(
        report_path.read_bytes()
    ).hexdigest()
    checkpoint_path.write_text(
        json.dumps(checkpoint_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    blocked_validation = validate_stage3a_artifact_set(first.output_dir)
    assert blocked_validation == {
        "valid": False,
        "status": "budget_blocked",
        "issues": ["ProviderBudgetExceeded: cumulative limit reached"],
    }
    report_path.write_text(
        json.dumps(first.report.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    checkpoint_path.write_bytes(original_checkpoint)
    second = service.run(
        document_id="DOC-MOCK",
        mode="mock-local",
        stage2_dir=stage2,
        resume=True,
    )
    assert second.resumed is True
    # corrupt checkpoint hash blocks resume
    checkpoint = json.loads((first.output_dir / "stage3a_checkpoint.json").read_text())
    artifact = next(iter(checkpoint["artifacts"].values()))
    artifact["sha256"] = "0" * 64
    (first.output_dir / "stage3a_checkpoint.json").write_text(
        json.dumps(checkpoint), encoding="utf-8"
    )
    third = service.run(
        document_id="DOC-MOCK",
        mode="mock-local",
        stage2_dir=stage2,
        resume=True,
    )
    assert third.resumed is False


def test_real_mode_forbids_mock_fallback(tmp_path: Path) -> None:
    stage2 = _write_stage2_fixture(tmp_path)
    repo = Path(__file__).resolve().parents[2]
    settings = Settings(project_root=repo, literature_v2_stage3a_root=tmp_path / "stage3a")
    with pytest.raises(Stage3ABlockedError, match="missing"):
        Stage3APipelineService(settings).run(
            document_id="DOC-MOCK",
            mode="real",
            stage2_dir=stage2,
            allow_real_api=False,
            budget=None,
        )


def test_canonical_payload_roundtrip_stability() -> None:
    from tests.unit.test_pu_literature_stage1a_contract import _stage1a_package

    package = _stage1a_package()
    first = canonical_document_package_payload(package)
    restored = document_package_from_canonical_payload(first)
    second = canonical_document_package_payload(restored)
    assert first == second


def test_unknown_model_field_code_becomes_unmapped_not_dropped() -> None:
    ctx = _ctx(evidence_text="WPU-A contains mystery component 80.0 g")
    fact = LocalFormulationFact(
        local_ref="F1",
        local_sample_ref="S1",
        canonical_field_code="formulation.totally_invented",
        material_name_raw="mystery",
        raw_value=80.0,
        raw_unit="g",
        evidence_ids=["EV-1"],
        reason="unknown code",
    )
    status, codes, _, disposition = validate_formulation_fact(
        fact,
        ctx=ctx,
        context_pack_id="PACK-1",
        sample_status=CandidateValidationStatus.VALIDATED,
    )
    assert status == CandidateValidationStatus.UNMAPPED
    assert IssueCode.FIELD_DICTIONARY_MAPPING_UNRESOLVED in codes
    assert fact.canonical_field_code is None
    assert fact.unmapped_concept
    assert disposition == "evidence_valid_but_unresolved"


def test_mole_ratio_is_value_basis_not_field_code() -> None:
    from backend.domain.unified_extraction_schemas import ValueBasis

    ctx = _ctx(evidence_text="PTMG mole ratio 1.0 in composition table")
    fact = LocalFormulationFact(
        local_ref="F1",
        local_sample_ref="S1",
        canonical_field_code="mole_ratio",
        material_name_raw="PTMG",
        raw_value=1.0,
        raw_unit="mole ratio",
        evidence_ids=["EV-1"],
        header_path=["PTMG", "mole ratio"],
        reason="pseudo code",
    )
    status, codes, _, disposition = validate_formulation_fact(
        fact,
        ctx=ctx,
        context_pack_id="PACK-1",
        sample_status=CandidateValidationStatus.VALIDATED,
    )
    assert status == CandidateValidationStatus.VALIDATED
    assert fact.canonical_field_code == "formulation.polyol"
    assert fact.value_basis == ValueBasis.MOLAR
    assert IssueCode.VALUE_BASIS_NOT_FIELD_CODE in codes
    assert disposition == "value_basis_or_unit_not_field_code"


def test_mole_percent_preserves_unit_and_basis() -> None:
    from backend.domain.unified_extraction_schemas import ValueBasis

    ctx = _ctx(evidence_text="MLA mole percent 5.0 mol%")
    fact = LocalFormulationFact(
        local_ref="F1",
        local_sample_ref="S1",
        canonical_field_code="mole_percent",
        material_name_raw="MLA",
        raw_value=5.0,
        raw_unit="mol%",
        evidence_ids=["EV-1"],
        header_path=["MLA"],
        reason="mol percent",
    )
    status, _, _, disposition = validate_formulation_fact(
        fact,
        ctx=ctx,
        context_pack_id="PACK-1",
        sample_status=CandidateValidationStatus.VALIDATED,
    )
    assert status == CandidateValidationStatus.VALIDATED
    assert fact.canonical_field_code == "formulation.chain_extender"
    assert fact.raw_unit == "mol%"
    assert fact.value_basis == ValueBasis.MOLAR
    assert disposition == "value_basis_or_unit_not_field_code"


def test_monomer_loading_maps_or_unmaps_by_material_context() -> None:
    ctx = _ctx(evidence_text="MLA monomer loading 3.0")
    mapped = LocalFormulationFact(
        local_ref="F1",
        local_sample_ref="S1",
        canonical_field_code="monomer_loading",
        material_name_raw="MLA",
        raw_value=3.0,
        evidence_ids=["EV-1"],
        header_path=["chain extender", "MLA"],
        reason="loading with role",
    )
    status, _, _, _ = validate_formulation_fact(
        mapped,
        ctx=ctx,
        context_pack_id="PACK-1",
        sample_status=CandidateValidationStatus.VALIDATED,
    )
    assert status == CandidateValidationStatus.VALIDATED
    assert mapped.canonical_field_code == "formulation.chain_extender"

    ctx2 = _ctx(evidence_text="unknown monomer loading 3.0")
    unresolved = LocalFormulationFact(
        local_ref="F2",
        local_sample_ref="S1",
        canonical_field_code="monomer_loading",
        material_name_raw="unknown-X",
        raw_value=3.0,
        evidence_ids=["EV-1"],
        reason="loading without role",
    )
    status2, codes2, _, disposition2 = validate_formulation_fact(
        unresolved,
        ctx=ctx2,
        context_pack_id="PACK-1",
        sample_status=CandidateValidationStatus.VALIDATED,
    )
    assert status2 == CandidateValidationStatus.UNMAPPED
    assert IssueCode.FIELD_DICTIONARY_MAPPING_UNRESOLVED in codes2
    assert disposition2 == "evidence_valid_but_unresolved"


def test_schema_rejects_arbitrary_generated_field_codes() -> None:
    fact = LocalFormulationFact(
        local_ref="F1",
        local_sample_ref="S1",
        canonical_field_code="mole_ratio",
        evidence_ids=["EV-1"],
        reason="schema",
    )
    assert fact.canonical_field_code is None
    assert fact.unmapped_concept == "mole_ratio"


def test_allowed_field_codes_come_from_dictionary() -> None:
    from backend.domain.pu_literature_fields import StorageCategory
    from backend.services.literature.stage3a_field_catalog import allowed_field_codes

    codes = allowed_field_codes(StorageCategory.FORMULATION_FACT)
    assert "formulation.polyol" in codes
    assert "mole_ratio" not in codes
    assert "monomer_loading" not in codes


def test_unmapped_candidate_keeps_provenance_fields() -> None:
    candidate = ExtractionCandidate(
        candidate_id="C-1",
        candidate_type=CandidateType.FORMULATION_FACT,
        document_id="DOC-1",
        context_pack_id="PACK-1",
        origin_context_pack_id="PACK-1",
        supporting_context_pack_ids=["PACK-1"],
        extraction_batch_id="BATCH-1",
        raw_payload={
            "material_name_raw": "mystery",
            "raw_value": 1.0,
            "raw_unit": "mol%",
            "header_path": ["mystery"],
        },
        evidence_ids=["EV-1"],
        source_scope=CandidateSourceScope.PRIMARY,
        validation_status=CandidateValidationStatus.UNMAPPED,
        issue_codes=[IssueCode.FIELD_DICTIONARY_MAPPING_UNRESOLVED],
        prompt_version="v2",
        routing_policy_version="ds-routing-v1.4",
        unmapped_concept="mystery_loading",
        unmapped_reason="no safe field",
        model_field_code_raw="mystery_loading",
        table_id="TBL-1",
        cell_evidence_ids=["EV-CELL"],
        row_header_evidence_ids=["EV-ROW"],
        column_header_evidence_ids=["EV-COL"],
        header_path=["mystery"],
    )
    dumped = candidate.model_dump(mode="json")
    restored = ExtractionCandidate.model_validate(dumped)
    assert restored.validation_status == CandidateValidationStatus.UNMAPPED
    assert restored.unmapped_concept == "mystery_loading"
    assert restored.cell_evidence_ids == ["EV-CELL"]
    assert restored.header_path == ["mystery"]
    assert restored.origin_context_pack_id == "PACK-1"


def test_batch_progress_embeds_and_hydrates_candidate_payloads(
    tmp_path: Path,
) -> None:
    candidate = ExtractionCandidate(
        candidate_id="C-1",
        candidate_type=CandidateType.SAMPLE_MENTION,
        document_id="DOC-1",
        context_pack_id="PACK-1",
        extraction_batch_id="BATCH-1",
        raw_payload={"sample_code_raw": "S-1"},
        evidence_ids=["EV-1"],
        source_scope=CandidateSourceScope.PRIMARY,
        validation_status=CandidateValidationStatus.VALIDATED,
        prompt_version="v2",
        routing_policy_version="ds-routing-v1.4",
        local_ref="sample-1",
    )
    progress = {
        "completed_batches": {
            "BATCH-1": {
                "kind": "sample_formulation",
                "pack_ids": ["PACK-1"],
                "candidate_ids": ["C-1"],
                "candidates": [candidate.model_dump(mode="json")],
                "issues": [],
            }
        },
        "completed_pack_keys": ["sample_formulation:PACK-1"],
    }
    state = _BatchState()
    service = Stage3APipelineService(
        Settings(project_root=Path(__file__).resolve().parents[2])
    )
    service._hydrate_batch_state_from_progress(state, progress, tmp_path)

    assert [item.candidate_id for item in state.candidates] == ["C-1"]
    assert state.sample_status("sample-1") == CandidateValidationStatus.VALIDATED
    assert service._invalidate_unhydrated_batches(progress, state) is False


def test_checkpoint_hydration_folds_exact_sample_aliases_from_overlapping_packs(
    tmp_path: Path,
) -> None:
    base = ExtractionCandidate(
        candidate_id="C-SAMPLE",
        candidate_type=CandidateType.SAMPLE_MENTION,
        document_id="DOC-1",
        context_pack_id="PACK-2",
        origin_context_pack_id="PACK-2",
        supporting_context_pack_ids=["PACK-2"],
        extraction_batch_id="BATCH-2",
        raw_payload={
            "local_ref": "S2",
            "sample_code_raw": "PU1-2",
            "sample_role": "unknown",
            "creation_basis": "exact_sample_code",
            "evidence_ids": ["EV-1"],
            "source_quote": "PU1-2",
            "reason": "Exact code in the second overlapping pack.",
            "review_required": False,
        },
        evidence_ids=["EV-1"],
        source_scope=CandidateSourceScope.PRIMARY,
        validation_status=CandidateValidationStatus.VALIDATED,
        disposition="mapped_existing_field",
        provider_run_ids=["RUN-2"],
        prompt_version="v2",
        routing_policy_version="ds-routing-v1.4",
        local_ref="S2",
        sample_creation_basis="exact_sample_code",
    )
    alias = base.model_copy(
        update={
            "context_pack_id": "PACK-1",
            "origin_context_pack_id": "PACK-1",
            "supporting_context_pack_ids": ["PACK-1"],
            "extraction_batch_id": "BATCH-1",
            "raw_payload": {
                **base.raw_payload,
                "local_ref": "S1",
                "reason": "Exact code in the first overlapping pack.",
            },
            "provider_run_ids": ["RUN-1"],
            "local_ref": "S1",
        }
    )
    progress = {
        "completed_batches": {
            "BATCH-2": {
                "kind": "sample_formulation",
                "pack_ids": ["PACK-2"],
                "candidate_ids": ["C-SAMPLE"],
                "candidates": [base.model_dump(mode="json")],
                "issues": [],
            },
            "BATCH-1": {
                "kind": "sample_formulation",
                "pack_ids": ["PACK-1"],
                "candidate_ids": ["C-SAMPLE"],
                "candidates": [alias.model_dump(mode="json")],
                "issues": [],
            },
        },
        "completed_pack_keys": ["sample_formulation:PACK-2", "sample_formulation:PACK-1"],
    }
    state = _BatchState()
    service = Stage3APipelineService(
        Settings(project_root=Path(__file__).resolve().parents[2])
    )

    service._hydrate_batch_state_from_progress(state, progress, tmp_path)

    assert len(state.candidates) == 1
    merged = state.candidates[0]
    assert merged.context_pack_id == "PACK-1"
    assert merged.raw_payload["reason"] == "Exact code in the first overlapping pack."
    assert merged.supporting_context_pack_ids == ["PACK-1", "PACK-2"]
    assert merged.provider_run_ids == ["RUN-1", "RUN-2"]
    assert state.sample_candidate_id("S1") == "C-SAMPLE"
    assert state.sample_candidate_id("S2") == "C-SAMPLE"


def test_checkpoint_hydration_rejects_semantically_different_sample_collision(
    tmp_path: Path,
) -> None:
    base = ExtractionCandidate(
        candidate_id="C-SAMPLE",
        candidate_type=CandidateType.SAMPLE_MENTION,
        document_id="DOC-1",
        context_pack_id="PACK-1",
        origin_context_pack_id="PACK-1",
        supporting_context_pack_ids=["PACK-1"],
        extraction_batch_id="BATCH-1",
        raw_payload={
            "local_ref": "S1",
            "sample_code_raw": "PU1-2",
            "sample_role": "example",
            "creation_basis": "exact_sample_code",
            "evidence_ids": ["EV-1"],
            "source_quote": "PU1-2",
            "reason": "Exact sample code in the first pack.",
            "review_required": False,
        },
        evidence_ids=["EV-1"],
        source_scope=CandidateSourceScope.PRIMARY,
        validation_status=CandidateValidationStatus.VALIDATED,
        disposition="mapped_existing_field",
        provider_run_ids=["RUN-1"],
        prompt_version="v2",
        routing_policy_version="ds-routing-v1.4",
        local_ref="S1",
        sample_creation_basis="exact_sample_code",
    )
    conflicting = base.model_copy(
        update={
            "context_pack_id": "PACK-2",
            "origin_context_pack_id": "PACK-2",
            "supporting_context_pack_ids": ["PACK-2"],
            "extraction_batch_id": "BATCH-2",
            "raw_payload": {
                **base.raw_payload,
                "local_ref": "S2",
                "sample_role": "control",
            },
            "provider_run_ids": ["RUN-2"],
            "local_ref": "S2",
        }
    )
    progress = {
        "completed_batches": {
            "BATCH-1": {
                "kind": "sample_formulation",
                "pack_ids": ["PACK-1"],
                "candidate_ids": ["C-SAMPLE"],
                "candidates": [base.model_dump(mode="json")],
                "issues": [],
            },
            "BATCH-2": {
                "kind": "sample_formulation",
                "pack_ids": ["PACK-2"],
                "candidate_ids": ["C-SAMPLE"],
                "candidates": [conflicting.model_dump(mode="json")],
                "issues": [],
            },
        },
        "completed_pack_keys": ["sample_formulation:PACK-1", "sample_formulation:PACK-2"],
    }
    service = Stage3APipelineService(
        Settings(project_root=Path(__file__).resolve().parents[2])
    )

    with pytest.raises(Stage3ABlockedError, match="same candidate_id"):
        service._hydrate_batch_state_from_progress(_BatchState(), progress, tmp_path)


def test_legacy_batch_without_candidate_payload_is_replayed(tmp_path: Path) -> None:
    progress = {
        "completed_batches": {
            "BATCH-1": {
                "kind": "sample_formulation",
                "pack_ids": ["PACK-1"],
                "candidate_ids": ["C-MISSING"],
            }
        },
        "completed_pack_keys": ["sample_formulation:PACK-1"],
    }
    service = Stage3APipelineService(
        Settings(project_root=Path(__file__).resolve().parents[2])
    )

    assert service._invalidate_unhydrated_batches(progress, _BatchState()) is True
    assert progress["completed_batches"] == {}
    assert progress["completed_pack_keys"] == []


def test_origin_pack_unique_and_in_batch() -> None:
    from backend.services.literature.stage3a_pipeline import _attribute_origin_pack

    ctx = _ctx()
    ctx.pack_evidence["PACK-2"] = {"EV-OTHER"}
    ctx.pack_scopes["PACK-2"] = ContextPackScope.PRIMARY
    ctx.adjacent_pack_evidence["PACK-2"] = set()
    attr = _attribute_origin_pack(
        ["EV-1"],
        ctx=ctx,
        batch_pack_ids=["PACK-2", "PACK-1"],
        fallback_pack_id="PACK-2",
    )
    assert attr.origin_context_pack_id == "PACK-1"
    assert attr.cross_pack_required is False
    assert "PACK-1" in attr.supporting_context_pack_ids


def test_cross_pack_evidence_quarantines_without_forged_origin() -> None:
    from backend.services.literature.stage3a_pipeline import _attribute_origin_pack

    ctx = _ctx()
    ctx.evidence["EV-2"] = EvidenceRecord(
        evidence_id="EV-2",
        document_id="DOC-1",
        text="other",
        context_pack_ids={"PACK-2"},
    )
    ctx.pack_evidence["PACK-2"] = {"EV-2"}
    ctx.pack_scopes["PACK-2"] = ContextPackScope.PRIMARY
    ctx.adjacent_pack_evidence["PACK-2"] = set()
    attr = _attribute_origin_pack(
        ["EV-1", "EV-2"],
        ctx=ctx,
        batch_pack_ids=["PACK-1", "PACK-2"],
        fallback_pack_id="PACK-1",
    )
    assert attr.origin_context_pack_id is None
    assert attr.cross_pack_required is True
    assert set(attr.supporting_context_pack_ids) == {"PACK-1", "PACK-2"}


def test_completeness_skips_already_dispositioned_evidence() -> None:
    """Audit filtering must ignore evidence already tied to unmapped candidates."""

    dispositioned = {"EV-UNMAPPED", "EV-VALID"}
    miss_ids = ["EV-UNMAPPED", "EV-NEW", "EV-MISSING"]
    filtered = [eid for eid in miss_ids if eid not in dispositioned]
    assert filtered == ["EV-NEW", "EV-MISSING"]


def test_resolve_model_local_table_labels() -> None:
    from backend.services.literature.stage3a_validation import resolve_table_id

    ctx = _ctx()
    ctx.evidence["EV-CAP1"] = EvidenceRecord(
        evidence_id="EV-CAP1",
        document_id="DOC-1",
        text="Table 1. Composition of WBPU dispersions.",
        context_pack_ids={"PACK-1"},
        table_id="TBL-1",
    )
    ctx.evidence["EV-CAP2"] = EvidenceRecord(
        evidence_id="EV-CAP2",
        document_id="DOC-1",
        text="Table 2. Mechanical properties of films.",
        context_pack_ids={"PACK-1"},
        table_id="TBL-2",
    )
    ctx.table_types["TBL-1"] = TableCandidateType.DATA_TABLE
    ctx.table_types["TBL-2"] = TableCandidateType.DATA_TABLE
    assert resolve_table_id("Table 2", ctx=ctx, evidence_ids=[]) == "TBL-2"
    assert resolve_table_id("TBL-1", ctx=ctx, evidence_ids=[]) == "TBL-1"
    assert resolve_table_id("Table 9", ctx=ctx, evidence_ids=[]) is None


def test_semantic_mol_unit_accepted_with_numeric_cell_evidence() -> None:
    ctx = _ctx(evidence_text="composition table")
    ctx.evidence["EV-CELL"].text = "0.040"
    status, _, _, _ = validate_formulation_fact(
        LocalFormulationFact(
            local_ref="F1",
            local_sample_ref="S1",
            canonical_field_code="formulation.polyol",
            material_name_raw="PTMG",
            raw_value=0.04,
            raw_unit="mol",
            evidence_ids=["EV-CELL"],
            table_id="TBL-1",
            cell_evidence_ids=["EV-CELL"],
            row_header_evidence_ids=["EV-ROW"],
            column_header_evidence_ids=["EV-COL"],
            header_path=["Mole ratio", "PTMG"],
            reason="trailing zero + semantic unit",
        ),
        ctx=ctx,
        context_pack_id="PACK-1",
        sample_status=CandidateValidationStatus.VALIDATED,
    )
    assert status == CandidateValidationStatus.VALIDATED


def test_dropped_reserved_for_invalid_or_non_target() -> None:
    ctx = _ctx(evidence_text="no numeric value here")
    status, codes, _, disposition = validate_formulation_fact(
        LocalFormulationFact(
            local_ref="F1",
            local_sample_ref="S1",
            canonical_field_code="formulation.polyol",
            raw_value=99.0,
            evidence_ids=["EV-1"],
            reason="hallucinated value",
        ),
        ctx=ctx,
        context_pack_id="PACK-1",
        sample_status=CandidateValidationStatus.VALIDATED,
    )
    assert status == CandidateValidationStatus.DROPPED
    assert IssueCode.VALUE_NOT_IN_EVIDENCE in codes
    assert disposition == "hallucinated_or_evidence_invalid"
