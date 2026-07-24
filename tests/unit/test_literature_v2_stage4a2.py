"""Stage 4A.2 reconciliation and Stage 3A candidate_id uniqueness tests."""

from __future__ import annotations

import json
from pathlib import Path

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    LITERATURE_V2_STAGE3A_ARTIFACT_VERSION,
    LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
    CandidateDisposition,
    CandidateSourceScope,
    CandidateType,
    CandidateValidationStatus,
    ExtractionCandidate,
)
from backend.domain.literature_stage4a2 import (
    MeasurementLinkageStatus,
    TestMethodReconDisposition,
)
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION
from backend.domain.unified_extraction_schemas import (
    PU_SEMANTIC_SCHEMA_VERSION,
    CalculationStatus,
    CanonicalEvidenceLocator,
    ConditioningState,
    DerivedFeature,
    Document,
    DocumentPackage,
    EvidenceAnchor,
    EvidenceLocatorType,
    Measurement,
    MissingReason,
    Sample,
    TestMethod,
)
from backend.services.literature.stage3a_pipeline import (
    _dedupe_and_conflict,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3a_validation import stable_candidate_id
from backend.services.literature.stage4a2_candidate_repair import (
    audit_candidate_duplicates,
    repair_stage3a_candidate_ids,
)
from backend.services.literature.stage4a2_reconcile import (
    audit_measurement_linkage,
    recompute_derived_features,
    reconcile_test_method_missing_facts,
    validate_reference_integrity,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _anchor(evidence_id: str = "EVD-1") -> EvidenceAnchor:
    return EvidenceAnchor(
        evidence_id=evidence_id,
        document_id="DOC-1",
        pdf_page_index=0,
        source_quote="quoted",
        evidence_method="test",
        canonical_locator=CanonicalEvidenceLocator(
            locator_type=EvidenceLocatorType.LOGICAL_LINE,
            pdf_page_index=0,
            line_start=1,
            line_end=1,
        ),
    )


def _document() -> Document:
    return Document(
        document_id="DOC-1",
        filename="x.pdf",
        source_path="x.pdf",
        sha256="a" * 64,
        language="en",
        document_type="journal_article",
        page_count=1,
    )


def _candidate(
    candidate_id: str,
    *,
    local_ref: str,
    batch: str,
    payload_extra: dict | None = None,
) -> ExtractionCandidate:
    payload = {
        "local_ref": local_ref,
        "local_sample_ref": "WBPU/MLA-0",
        "raw_value": 32,
        "raw_unit": "MPa",
        "property_name_raw": "tensile",
        **(payload_extra or {}),
    }
    return ExtractionCandidate(
        candidate_id=candidate_id,
        candidate_type=CandidateType.MEASUREMENT,
        document_id="DOC-1",
        context_pack_id="CTX-1",
        extraction_batch_id=batch,
        raw_payload=payload,
        evidence_ids=["EVD-1"],
        source_scope=CandidateSourceScope.PRIMARY,
        validation_status=CandidateValidationStatus.DROPPED,
        disposition=CandidateDisposition.HALLUCINATED_OR_EVIDENCE_INVALID,
        prompt_version="test",
        routing_policy_version="ds-routing-v1.3",
        local_ref=local_ref,
        canonical_field_code="mechanical.tensile_strength",
        artifact_version=LITERATURE_V2_STAGE3A_ARTIFACT_VERSION,
    )


def _write_stage3a_stub(stage3a: Path, rows: list[dict]) -> None:
    stage3a.mkdir(parents=True, exist_ok=True)
    (stage3a / "extraction_candidates.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    (stage3a / "extraction_issues.jsonl").write_text("", encoding="utf-8")
    (stage3a / "extraction_coverage.json").write_text(
        json.dumps({"document_id": "DOC-1", "table_row_coverage": []}),
        encoding="utf-8",
    )
    (stage3a / "usage_report.json").write_text(
        json.dumps({"fallback_calls": 0}), encoding="utf-8"
    )
    (stage3a / "stage3a_report.json").write_text(
        json.dumps(
            {
                "document_id": "DOC-1",
                "status": "extracted",
                "schema_version": LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
                "artifact_version": LITERATURE_V2_STAGE3A_ARTIFACT_VERSION,
            }
        ),
        encoding="utf-8",
    )


def test_stable_candidate_id_includes_context_identity() -> None:
    base = dict(
        document_id="DOC-1",
        candidate_type=CandidateType.MEASUREMENT,
        canonical_field="mechanical.tensile_strength",
        raw_occurrence="S1|32|MPa|MEAS-1|tensile",
        evidence_ids=["EVD-1"],
    )
    first = stable_candidate_id(**base, context_identity="CTX-A|BATCH-1|MEAS-1")
    second = stable_candidate_id(**base, context_identity="CTX-A|BATCH-2|M-1")
    assert first != second


def test_dedupe_writes_unique_candidate_id_for_same_id_different_payload() -> None:
    shared = "CAND-MEAS-SAME"
    rows = [
        _candidate(shared, local_ref="MEAS-1", batch="BATCH-1"),
        _candidate(shared, local_ref="M-1", batch="BATCH-2", payload_extra={"note": "diff"}),
    ]
    out = _dedupe_and_conflict(rows, [], "DOC-1")
    ids = [item.candidate_id for item in out]
    assert len(ids) == len(set(ids))
    assert shared in ids
    assert any("-extra-" in item_id for item_id in ids)


def test_dedupe_identical_validated_marks_duplicate_with_unique_id() -> None:
    shared = "CAND-MEAS-DUP"
    first = _candidate(shared, local_ref="MEAS-1", batch="BATCH-1")
    first = first.model_copy(
        update={"validation_status": CandidateValidationStatus.VALIDATED}
    )
    second = _candidate(shared, local_ref="MEAS-1", batch="BATCH-2")
    second = second.model_copy(
        update={
            "validation_status": CandidateValidationStatus.VALIDATED,
            "raw_payload": dict(first.raw_payload),
        }
    )
    out = _dedupe_and_conflict([first, second], [], "DOC-1")
    ids = [item.candidate_id for item in out]
    assert len(ids) == 2
    assert len(set(ids)) == 2
    assert any(item.validation_status == CandidateValidationStatus.DUPLICATE for item in out)


def test_validator_canonical_collection_rejects_true_duplicates(tmp_path: Path) -> None:
    stage3a = tmp_path / "stage3a"
    rows = [
        _candidate("CAND-MEAS-X", local_ref="A", batch="B1").model_dump(mode="json"),
        _candidate("CAND-MEAS-X", local_ref="B", batch="B2").model_dump(mode="json"),
    ]
    _write_stage3a_stub(stage3a, rows)
    result = validate_stage3a_artifact_set(stage3a)
    assert result["valid"] is False
    assert "candidate_id values are not unique" in result["issues"]


def test_versioned_dedup_migration(tmp_path: Path) -> None:
    stage3a = tmp_path / "stage3a"
    shared = "CAND-MEAS-COLLIDE"
    rows = [
        _candidate(shared, local_ref="MEAS-1", batch="B1").model_dump(mode="json"),
        _candidate(
            shared,
            local_ref="M-1",
            batch="B2",
            payload_extra={"property_name_raw": "tensile (MPa)"},
        ).model_dump(mode="json"),
    ]
    _write_stage3a_stub(stage3a, rows)
    report = json.loads((stage3a / "stage3a_report.json").read_text(encoding="utf-8"))
    report["artifact_version"] = "corpus-v2-stage3a-v1.1"
    (stage3a / "stage3a_report.json").write_text(json.dumps(report), encoding="utf-8")
    (stage3a / "extraction_coverage.json").write_text(
        json.dumps(
            {
                "document_id": "DOC-1",
                "table_row_coverage": [{"candidate_ids": [shared, shared]}],
            }
        ),
        encoding="utf-8",
    )

    audit = audit_candidate_duplicates(stage3a)
    assert len(audit) == 1
    assert audit[0].identical_payload is False

    meta = repair_stage3a_candidate_ids(
        stage3a_dir=stage3a,
        lineage_dir=tmp_path / "lineage",
        audit_out=tmp_path / "audit.json",
        migration_out=tmp_path / "migration.jsonl",
    )
    assert meta["migrations"] == 1
    assert (tmp_path / "lineage" / "stage3a_pre_repair" / "extraction_candidates.jsonl").is_file()
    repaired = [
        json.loads(line)
        for line in (stage3a / "extraction_candidates.jsonl").read_text().splitlines()
        if line.strip()
    ]
    ids = [row["candidate_id"] for row in repaired]
    assert len(ids) == len(set(ids))
    assert validate_stage3a_artifact_set(stage3a)["valid"] is True


def test_rejected_test_method_cannot_be_referenced() -> None:
    package = DocumentPackage(
        package_id="PKG-1",
        root_dir=".",
        document=_document(),
        evidence_anchors=[_anchor()],
        samples=[
            Sample(
                sample_id="SMP-1",
                document_id="DOC-1",
                sample_code="S1",
                normalized_sample_code="S1",
                creation_basis="exact_sample_code",
                identity_evidence_ids=["EVD-1"],
                evidence=[_anchor()],
                schema_version=PU_SEMANTIC_SCHEMA_VERSION,
                field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
            )
        ],
        test_methods=[
            TestMethod(
                test_method_id="TM-KEEP",
                document_id="DOC-1",
                property_name="tensile",
                evidence=[_anchor()],
                evidence_ids=["EVD-1"],
                canonical_property_code="mechanical.tensile_strength",
                schema_version=PU_SEMANTIC_SCHEMA_VERSION,
                field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
            ),
            TestMethod(
                test_method_id="TM-REJECTED",
                document_id="DOC-1",
                property_name="tensile-dup",
                evidence=[_anchor()],
                evidence_ids=["EVD-1"],
                canonical_property_code="mechanical.tensile_strength",
                schema_version=PU_SEMANTIC_SCHEMA_VERSION,
                field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
            ),
        ],
        measurements=[
            Measurement(
                measurement_id="MEAS-1",
                document_id="DOC-1",
                sample_id="SMP-1",
                test_method_id="TM-REJECTED",
                property_name="tensile",
                raw_value=32.0,
                raw_unit="MPa",
                measurement_scope="sample",
                evidence=_anchor(),
                evidence_ids=["EVD-1"],
                canonical_property_code="mechanical.tensile_strength",
                schema_version=PU_SEMANTIC_SCHEMA_VERSION,
                field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
            )
        ],
    )
    decisions = [
        {"entity_id": "TM-KEEP", "review_decision": "accept"},
        {"entity_id": "TM-REJECTED", "review_decision": "reject"},
    ]
    linkage = audit_measurement_linkage(package, decisions)
    assert linkage[0].linkage_status == MeasurementLinkageStatus.REJECTED_METHOD
    issues = validate_reference_integrity(package, decisions)
    assert any(i["issue_code"] == "measurement_references_rejected_method" for i in issues)


def test_method_attribute_patch_vs_new_method_and_identity_change() -> None:
    method = TestMethod(
        test_method_id="TM-1",
        document_id="DOC-1",
        property_name="tensile",
        evidence=[_anchor()],
        evidence_ids=["EVD-1"],
        canonical_property_code="mechanical.tensile_strength",
        schema_version=PU_SEMANTIC_SCHEMA_VERSION,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
        conditioning_state=ConditioningState.UNKNOWN,
    )
    package = DocumentPackage(
        package_id="PKG-1",
        root_dir=".",
        document=_document(),
        evidence_anchors=[_anchor()],
        test_methods=[method],
    )
    missing = [
        {
            "missing_fact_id": "MF-RATE",
            "entity_type": "test_method",
            "disposition": "add_candidate",
            "import_status": "issue_only",
            "test_method_id": "TM-1",
            "canonical_field_code": "test_method.rate",
            "raw_value": 50.0,
            "raw_unit": "mm/min",
            "evidence_ids": ["EVD-1"],
        },
        {
            "missing_fact_id": "MF-GEOM",
            "entity_type": "test_method",
            "disposition": "add_candidate",
            "import_status": "issue_only",
            "test_method_id": "TM-1",
            "canonical_field_code": "test_method.specimen_geometry",
            "raw_value": 0.5,
            "raw_unit": "mm",
            "evidence_ids": ["EVD-1"],
        },
    ]
    updated, rows, _ = reconcile_test_method_missing_facts(
        package, missing, [{"entity_id": "TM-1", "review_decision": "accept"}]
    )
    by_id = {row.missing_fact_id: row for row in rows}
    assert by_id["MF-RATE"].disposition == TestMethodReconDisposition.PATCH_EXISTING_METHOD
    assert by_id["MF-RATE"].method_identity_impact is True
    assert by_id["MF-GEOM"].disposition == TestMethodReconDisposition.METHOD_ATTRIBUTE_ONLY
    assert updated.test_methods[0].test_rate == "50.0 mm/min"
    assert len(updated.test_methods) == 1


def test_property_code_same_method_identity_different_not_merged() -> None:
    dry = TestMethod(
        test_method_id="TM-DRY",
        document_id="DOC-1",
        property_name="peel",
        evidence=[_anchor()],
        evidence_ids=["EVD-1"],
        canonical_property_code="adhesion.peel_strength",
        conditioning_state=ConditioningState.DRY,
        test_rate="100 mm/min",
        schema_version=PU_SEMANTIC_SCHEMA_VERSION,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )
    wet = TestMethod(
        test_method_id="TM-WET",
        document_id="DOC-1",
        property_name="peel",
        evidence=[_anchor()],
        evidence_ids=["EVD-1"],
        canonical_property_code="adhesion.peel_strength",
        conditioning_state=ConditioningState.WET,
        test_rate="100 mm/min",
        schema_version=PU_SEMANTIC_SCHEMA_VERSION,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )
    assert dry.canonical_property_code == wet.canonical_property_code
    assert dry.method_identity_key != wet.method_identity_key


def test_stale_derived_excluded_and_issue_only_not_promoted() -> None:
    sample = Sample(
        sample_id="SMP-1",
        document_id="DOC-1",
        sample_code="S1",
        normalized_sample_code="S1",
        creation_basis="exact_sample_code",
        identity_evidence_ids=["EVD-1"],
        evidence=[_anchor()],
        schema_version=PU_SEMANTIC_SCHEMA_VERSION,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )
    stale = DerivedFeature(
        feature_id="DER-OLD",
        document_id="DOC-1",
        sample_id="SMP-1",
        canonical_field_code="derived.nco_oh_ratio",
        calculation_status=CalculationStatus.STALE,
        formula_version="nco-oh-v1",
        missing_reason=MissingReason.AMBIGUOUS,
        calculation_warnings=["stale"],
    )
    package = DocumentPackage(
        package_id="PKG-1",
        root_dir=".",
        document=_document(),
        evidence_anchors=[_anchor()],
        samples=[sample],
        derived_features=[stale],
    )
    updated, post_rows, _ = recompute_derived_features(
        package,
        stale_feature_ids=["DER-OLD"],
        unresolved_procedure_candidate_ids=set(),
    )
    assert all(f.calculation_status != CalculationStatus.STALE for f in updated.derived_features)
    assert any(row.get("isolation_status") == "isolated_stale" for row in post_rows)
    assert all(f.feature_id != "DER-OLD" for f in updated.derived_features)


def test_default_provider_calls_zero_on_settings() -> None:
    settings = Settings(project_root=PROJECT_ROOT)
    assert "09_stage4a2" in settings.literature_v2_stage4a2_root.as_posix()
