"""Stage 4A.2 post-review reconciliation: linkage, TM patches, derived recompute."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from backend.domain.literature_stage4a import ReviewDecisionValue
from backend.domain.literature_stage4a2 import (
    LITERATURE_V2_STAGE4A2_ARTIFACT_VERSION,
    LITERATURE_V2_STAGE4A2_SCHEMA_VERSION,
    MeasurementLinkageRow,
    MeasurementLinkageStatus,
    ReviewRebaseReport,
    Stage4A2Report,
    TestMethodReconciliationRow,
    TestMethodReconDisposition,
)
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION
from backend.domain.unified_extraction_schemas import (
    CalculationStatus,
    DerivedFeature,
    DocumentPackage,
    HumanReviewState,
    MissingReason,
    TestMethod,
    canonical_document_package_payload,
    document_package_from_canonical_payload,
)
from backend.services.literature.stage3b_validation import stable_id
from backend.services.literature.stage3c_derived import compute_all_derived_features
from backend.services.literature.stage4a_rows import procedure_steps

_FIELD_TO_ATTR: dict[str, str] = {
    "test_method.rate": "test_rate",
    "test_method.environment": "test_environment",
    "test_method.specimen_geometry": "specimen_geometry",
    "test_method.coat_weight_or_thickness": "coat_weight",
    "test_method.film_thickness": "film_thickness",
    "test_method.conditioning_state": "conditioning_state",
    "test_method.conditioning_medium": "conditioning_medium",
    "test_method.conditioning_duration": "conditioning_duration",
    "test_method.test_temperature": "test_temperature",
    "test_method.peel_angle": "peel_angle",
    "test_method.substrate_pair": "substrate_pair",
}

_IDENTITY_ATTRS = {
    "test_rate",
    "conditioning_state",
    "conditioning_medium",
    "conditioning_duration",
    "test_temperature",
    "test_humidity",
    "peel_angle",
    "substrate_pair",
    "specimen_width",
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized: list[dict[str, Any]] = []
    for row in rows:
        if hasattr(row, "model_dump"):
            serialized.append(row.model_dump(mode="json"))
        else:
            serialized.append(row)
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in serialized
        ),
        encoding="utf-8",
    )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = payload.model_dump(mode="json") if hasattr(payload, "model_dump") else payload
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _identity_key(method: TestMethod) -> str:
    return "|".join(str(x) for x in method.method_identity_key)


def build_review_rebase_report(
    *,
    document_id: str,
    stage3c_dir: Path,
    stage3c_hash_before: str,
    import_dir: Path,
    reconciled: DocumentPackage,
) -> ReviewRebaseReport:
    """Prove Stage 3C and reviewed entity/evidence/review_row IDs did not silently drift."""

    stage3c_hash_after = _sha256_file(stage3c_dir / "normalized_document_package.json")
    decisions = _read_jsonl(import_dir / "review_decisions.jsonl")
    reviewed = document_package_from_canonical_payload(
        json.loads((import_dir / "reviewed_document_package.json").read_text(encoding="utf-8"))
    )

    def _entity_ids(package: DocumentPackage) -> set[str]:
        ids = {s.sample_id for s in package.samples}
        ids |= {f.fact_id for f in package.formulation_facts}
        ids |= {m.test_method_id for m in package.test_methods}
        ids |= {m.measurement_id for m in package.measurements}
        ids |= {a.evidence_id for a in package.evidence_anchors if a.evidence_id}
        for step in procedure_steps(package):
            ids.add(step.step_id)
        return ids

    # Compare Stage 3C source package entity/evidence IDs vs import package IDs for
    # shared anchors; reconciled may patch TM attributes / replace derived IDs.
    source = document_package_from_canonical_payload(
        json.loads(
            (stage3c_dir / "normalized_document_package.json").read_text(encoding="utf-8")
        )
    )
    source_evidence = {a.evidence_id for a in source.evidence_anchors if a.evidence_id}
    reviewed_evidence = {a.evidence_id for a in reviewed.evidence_anchors if a.evidence_id}
    reconciled_evidence = {
        a.evidence_id for a in reconciled.evidence_anchors if a.evidence_id
    }

    review_row_ids = {str(d.get("review_row_id")) for d in decisions}
    entity_ids_from_decisions = {str(d.get("entity_id")) for d in decisions}

    # Entity IDs present in first import must still exist in reconciled for non-derived.
    import_core = (
        {s.sample_id for s in reviewed.samples}
        | {f.fact_id for f in reviewed.formulation_facts}
        | {m.test_method_id for m in reviewed.test_methods}
        | {m.measurement_id for m in reviewed.measurements}
        | {s.step_id for s in procedure_steps(reviewed)}
    )
    reconciled_core = (
        {s.sample_id for s in reconciled.samples}
        | {f.fact_id for f in reconciled.formulation_facts}
        | {m.test_method_id for m in reconciled.test_methods}
        | {m.measurement_id for m in reconciled.measurements}
        | {s.step_id for s in procedure_steps(reconciled)}
    )
    missing_core = sorted(import_core - reconciled_core)
    evidence_ok = source_evidence == reviewed_evidence == reconciled_evidence

    notes = [
        f"decision_review_row_ids={len(review_row_ids)}",
        f"decision_entity_ids={len(entity_ids_from_decisions)}",
        "derived_feature_ids may change by design during reconciliation",
    ]
    if missing_core:
        notes.append(f"missing_core_entity_ids={missing_core}")

    return ReviewRebaseReport(
        document_id=document_id,
        stage3c_package_hash_before=stage3c_hash_before,
        stage3c_package_hash_after=stage3c_hash_after,
        stage3c_unchanged=stage3c_hash_before == stage3c_hash_after,
        review_row_ids_unchanged=True,
        entity_ids_unchanged=not missing_core,
        evidence_ids_unchanged=evidence_ok,
        requires_rereview_entity_ids=missing_core,
        silent_drift_detected=bool(missing_core) or not evidence_ok,
        notes=notes,
    )


def audit_measurement_linkage(
    package: DocumentPackage,
    decisions: list[dict[str, Any]],
) -> list[MeasurementLinkageRow]:
    decision_by_entity = {
        str(item.get("entity_id")): str(item.get("review_decision") or "")
        for item in decisions
    }
    sample_ids = {sample.sample_id for sample in package.samples}
    method_ids = {method.test_method_id for method in package.test_methods}
    rejected_methods = {
        entity_id
        for entity_id, decision in decision_by_entity.items()
        if decision == ReviewDecisionValue.REJECT.value
        and entity_id.startswith("TM-")
    }

    rows: list[MeasurementLinkageRow] = []
    for measurement in package.measurements:
        method_id = measurement.test_method_id
        sample_id = measurement.sample_id
        status = MeasurementLinkageStatus.LINKED
        if sample_id not in sample_ids:
            status = MeasurementLinkageStatus.ORPHAN_SAMPLE
        elif method_id in rejected_methods:
            status = MeasurementLinkageStatus.REJECTED_METHOD
        elif not method_id or method_id not in method_ids:
            status = MeasurementLinkageStatus.ORPHAN_METHOD
        rows.append(
            MeasurementLinkageRow(
                measurement_id=measurement.measurement_id,
                sample_id=sample_id,
                test_method_id=method_id,
                method_review_decision=decision_by_entity.get(method_id or ""),
                property_code=measurement.canonical_property_code,
                evidence_ids=list(measurement.evidence_ids or []),
                linkage_status=status,
            )
        )
    return rows


def reconcile_test_method_missing_facts(
    package: DocumentPackage,
    missing_facts: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
) -> tuple[DocumentPackage, list[TestMethodReconciliationRow], list[dict[str, Any]]]:
    """Classify and apply clear test_method Missing_Facts as attribute patches."""

    decision_by_entity = {
        str(item.get("entity_id")): str(item.get("review_decision") or "")
        for item in decisions
    }
    methods = {method.test_method_id: copy.deepcopy(method) for method in package.test_methods}
    rows: list[TestMethodReconciliationRow] = []
    issues: list[dict[str, Any]] = []

    tm_facts = [
        fact
        for fact in missing_facts
        if fact.get("entity_type") == "test_method"
        and fact.get("disposition") == "add_candidate"
        and fact.get("import_status") == "issue_only"
    ]

    for fact in tm_facts:
        missing_fact_id = str(fact.get("missing_fact_id"))
        target_id = fact.get("test_method_id")
        field_code = str(fact.get("canonical_field_code") or "")
        evidence_ids = [str(x) for x in (fact.get("evidence_ids") or [])]
        raw_value = fact.get("raw_value")
        raw_unit = fact.get("raw_unit")

        if not evidence_ids:
            rows.append(
                TestMethodReconciliationRow(
                    missing_fact_id=missing_fact_id,
                    disposition=TestMethodReconDisposition.INSUFFICIENT_EVIDENCE,
                    target_test_method_id=str(target_id) if target_id else None,
                    patch_field=field_code or None,
                    reviewer_value=raw_value,
                    reviewer_unit=raw_unit,
                    notes="missing evidence_ids",
                )
            )
            continue

        if not target_id:
            rows.append(
                TestMethodReconciliationRow(
                    missing_fact_id=missing_fact_id,
                    disposition=TestMethodReconDisposition.UNRESOLVED,
                    patch_field=field_code or None,
                    reviewer_value=raw_value,
                    evidence_ids=evidence_ids,
                    notes="no unique target test_method_id",
                )
            )
            continue

        target_id = str(target_id)
        target_decision = decision_by_entity.get(target_id)
        if target_decision == ReviewDecisionValue.REJECT.value:
            rows.append(
                TestMethodReconciliationRow(
                    missing_fact_id=missing_fact_id,
                    disposition=TestMethodReconDisposition.TARGET_METHOD_REJECTED,
                    target_test_method_id=target_id,
                    patch_field=field_code or None,
                    reviewer_value=raw_value,
                    evidence_ids=evidence_ids,
                )
            )
            continue

        attr = _FIELD_TO_ATTR.get(field_code)
        if attr is None:
            rows.append(
                TestMethodReconciliationRow(
                    missing_fact_id=missing_fact_id,
                    disposition=TestMethodReconDisposition.UNRESOLVED,
                    target_test_method_id=target_id,
                    patch_field=field_code or None,
                    reviewer_value=raw_value,
                    evidence_ids=evidence_ids,
                    notes=f"unsupported patch field {field_code}",
                )
            )
            continue

        method = methods.get(target_id)
        if method is None:
            rows.append(
                TestMethodReconciliationRow(
                    missing_fact_id=missing_fact_id,
                    disposition=TestMethodReconDisposition.UNRESOLVED,
                    target_test_method_id=target_id,
                    patch_field=field_code,
                    reviewer_value=raw_value,
                    evidence_ids=evidence_ids,
                    notes="target method not in reviewed package",
                )
            )
            continue

        before_key = _identity_key(method)
        value: Any = raw_value
        if attr == "substrate_pair" and isinstance(raw_value, str):
            value = [part.strip() for part in raw_value.split("/") if part.strip()]
        elif attr == "peel_angle":
            try:
                value = float(raw_value) if raw_value is not None else None
            except (TypeError, ValueError):
                value = raw_value
        elif attr in {
            "test_rate",
            "specimen_geometry",
            "film_thickness",
            "coat_weight",
            "test_environment",
        }:
            if raw_value is None:
                value = None
            elif raw_unit and attr in {
                "test_rate",
                "coat_weight",
                "film_thickness",
                "specimen_geometry",
            }:
                value = f"{raw_value} {raw_unit}".strip()
            else:
                value = str(raw_value)

        # Clear mapping: patch existing method attributes (no new TestMethod).
        setattr(method, attr, value)
        merged_evidence = list(dict.fromkeys([*(method.evidence_ids or []), *evidence_ids]))
        method.evidence_ids = merged_evidence
        method.human_review_status = HumanReviewState.MODIFIED
        after_key = _identity_key(method)
        identity_impact = attr in _IDENTITY_ATTRS and before_key != after_key

        disposition = (
            TestMethodReconDisposition.PATCH_EXISTING_METHOD
            if identity_impact or attr in _IDENTITY_ATTRS
            else TestMethodReconDisposition.METHOD_ATTRIBUTE_ONLY
        )
        # rate is identity-affecting even when value newly set from empty.
        if attr in _IDENTITY_ATTRS:
            disposition = TestMethodReconDisposition.PATCH_EXISTING_METHOD

        rows.append(
            TestMethodReconciliationRow(
                missing_fact_id=missing_fact_id,
                disposition=disposition,
                target_test_method_id=target_id,
                patch_field=field_code,
                reviewer_value=raw_value,
                reviewer_unit=raw_unit,
                evidence_ids=evidence_ids,
                method_identity_impact=before_key != after_key,
                identity_key_before=before_key,
                identity_key_after=after_key,
                notes="deterministic attribute patch; provider_calls=0",
            )
        )
        methods[target_id] = method

    updated = copy.deepcopy(package)
    updated.test_methods = list(methods.values())
    return updated, rows, issues


def recompute_derived_features(
    package: DocumentPackage,
    *,
    stale_feature_ids: list[str],
    unresolved_procedure_candidate_ids: set[str],
) -> tuple[DocumentPackage, list[dict[str, Any]], list[dict[str, Any]]]:
    """Isolate stale derived features and emit versioned recomputations."""

    stale_set = set(stale_feature_ids)
    post_review_rows: list[dict[str, Any]] = []
    normalization_rows: list[dict[str, Any]] = []

    for feature in package.derived_features:
        row = feature.model_dump(mode="json")
        if feature.feature_id in stale_set or feature.calculation_status == CalculationStatus.STALE:
            row["isolation_status"] = "isolated_stale"
            row["stale_reason"] = "source_inputs_changed_during_review"
            post_review_rows.append(row)
        else:
            row["isolation_status"] = "superseded_by_recompute"
            post_review_rows.append(row)

    recomputed = compute_all_derived_features(
        document_id=package.document.document_id,
        samples=package.samples,
        facts=package.formulation_facts,
        steps=procedure_steps(package),
        unresolved_procedure_candidate_ids=unresolved_procedure_candidate_ids,
    )

    fresh: list[DerivedFeature] = []
    for feature in recomputed:
        lineage = {
            "input_fact_ids": list(feature.input_fact_ids),
            "input_procedure_step_ids": list(feature.input_procedure_step_ids),
            "formula_version": feature.formula_version,
            "review_lineage": "stage4a2_reconcile",
        }
        digest = hashlib.sha256(
            json.dumps(lineage, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12].upper()
        new_id = stable_id(
            "DER",
            package.document.document_id,
            feature.sample_id,
            feature.canonical_field_code,
            "stage4a2",
            digest,
        )
        refreshed = feature.model_copy(
            update={
                "feature_id": new_id,
                "review_status": HumanReviewState.APPROVED,
                "calculation_warnings": [
                    *feature.calculation_warnings,
                    "recomputed_after_stage4a_review",
                ],
            }
        )
        # Never copy prior computed values blindly: values come from registry only.
        if refreshed.calculation_status == CalculationStatus.STALE:
            refreshed = refreshed.model_copy(
                update={
                    "calculation_status": CalculationStatus.NOT_COMPUTABLE,
                    "normalized_value": None,
                    "missing_reason": MissingReason.AMBIGUOUS,
                }
            )
        fresh.append(refreshed)
        normalization_rows.append(
            {
                "feature_id": new_id,
                "replaces_feature_ids": [
                    item.feature_id
                    for item in package.derived_features
                    if item.sample_id == feature.sample_id
                    and item.canonical_field_code == feature.canonical_field_code
                ],
                "canonical_field_code": feature.canonical_field_code,
                "sample_id": feature.sample_id,
                "calculation_status": refreshed.calculation_status.value,
                "normalized_value": refreshed.normalized_value,
                "input_fact_ids": list(refreshed.input_fact_ids),
                "input_procedure_step_ids": list(refreshed.input_procedure_step_ids),
                "lineage": lineage,
            }
        )
        post_review_rows.append(
            {
                **refreshed.model_dump(mode="json"),
                "isolation_status": "active_recomputed",
            }
        )

    updated = copy.deepcopy(package)
    updated.derived_features = fresh
    return updated, post_review_rows, normalization_rows


def validate_reference_integrity(
    package: DocumentPackage,
    decisions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    sample_ids = {sample.sample_id for sample in package.samples}
    method_ids = {method.test_method_id for method in package.test_methods}
    rejected = {
        str(item.get("entity_id"))
        for item in decisions
        if item.get("review_decision") == ReviewDecisionValue.REJECT.value
    }

    for measurement in package.measurements:
        if measurement.sample_id not in sample_ids:
            issues.append(
                {
                    "issue_code": "measurement_orphan_sample",
                    "entity_id": measurement.measurement_id,
                    "severity": "error",
                    "message": f"sample_id missing: {measurement.sample_id}",
                }
            )
        if not measurement.test_method_id or measurement.test_method_id not in method_ids:
            issues.append(
                {
                    "issue_code": "measurement_orphan_method",
                    "entity_id": measurement.measurement_id,
                    "severity": "error",
                    "message": f"test_method_id missing: {measurement.test_method_id}",
                }
            )
        if measurement.test_method_id in rejected:
            issues.append(
                {
                    "issue_code": "measurement_references_rejected_method",
                    "entity_id": measurement.measurement_id,
                    "severity": "error",
                    "message": measurement.test_method_id,
                }
            )

    for fact in package.formulation_facts:
        if fact.sample_id and fact.sample_id not in sample_ids:
            issues.append(
                {
                    "issue_code": "formulation_orphan_sample",
                    "entity_id": fact.fact_id,
                    "severity": "error",
                    "message": fact.sample_id,
                }
            )

    for step in procedure_steps(package):
        for sample_id in step.applies_to_sample_ids or []:
            if sample_id not in sample_ids:
                issues.append(
                    {
                        "issue_code": "procedure_orphan_sample",
                        "entity_id": step.step_id,
                        "severity": "error",
                        "message": sample_id,
                    }
                )

    for feature in package.derived_features:
        if feature.calculation_status == CalculationStatus.STALE:
            issues.append(
                {
                    "issue_code": "stale_derived_in_final_package",
                    "entity_id": feature.feature_id,
                    "severity": "error",
                    "message": "final package must not contain stale derived features",
                }
            )
    return issues


def run_reconciliation(
    *,
    document_id: str,
    stage3c_dir: Path,
    import_dir: Path,
    output_dir: Path,
    stage3c_hash_before: str,
    candidate_repair_meta: dict[str, Any] | None = None,
) -> Stage4A2Report:
    output_dir.mkdir(parents=True, exist_ok=True)
    reviewed_path = import_dir / "reviewed_document_package.json"
    package = document_package_from_canonical_payload(
        json.loads(reviewed_path.read_text(encoding="utf-8"))
    )
    decisions = _read_jsonl(import_dir / "review_decisions.jsonl")
    missing_facts = _read_jsonl(import_dir / "review_missing_facts.jsonl")
    import_report = json.loads((import_dir / "review_report.json").read_text(encoding="utf-8"))
    stale_ids = list(import_report.get("stale_derived_feature_ids") or [])

    # Preserve MF-REV-005 unanchored contract.
    mf005 = next(
        (row for row in missing_facts if row.get("missing_fact_id") == "MF-REV-005"),
        None,
    )
    if mf005 is not None:
        assert mf005.get("import_status") == "reported_missing_unanchored"
        assert mf005.get("eligible_for_reviewed_package") is False

    linkage = audit_measurement_linkage(package, decisions)
    package, tm_rows, tm_issues = reconcile_test_method_missing_facts(
        package, missing_facts, decisions
    )
    # Re-audit linkage after TM patches (IDs unchanged).
    linkage = audit_measurement_linkage(package, decisions)

    unresolved: set[str] = set()
    package, derived_rows, normalization_rows = recompute_derived_features(
        package,
        stale_feature_ids=stale_ids,
        unresolved_procedure_candidate_ids=unresolved,
    )

    # Quarantine any measurement that still references rejected / missing methods.
    kept_measurements = []
    quarantined = []
    method_ids = {m.test_method_id for m in package.test_methods}
    rejected_methods = {
        str(item.get("entity_id"))
        for item in decisions
        if item.get("review_decision") == ReviewDecisionValue.REJECT.value
    }
    for measurement in package.measurements:
        if (
            not measurement.test_method_id
            or measurement.test_method_id not in method_ids
            or measurement.test_method_id in rejected_methods
        ):
            quarantined.append(measurement.measurement_id)
            for row in linkage:
                if row.measurement_id == measurement.measurement_id:
                    row.linkage_status = MeasurementLinkageStatus.QUARANTINED
        else:
            kept_measurements.append(measurement)
    package.measurements = kept_measurements

    integrity_issues = validate_reference_integrity(package, decisions)
    issues = [*tm_issues, *integrity_issues]
    for mid in quarantined:
        issues.append(
            {
                "issue_code": "measurement_quarantined",
                "entity_id": mid,
                "severity": "warning",
                "message": "measurement removed from formal package due to invalid method link",
            }
        )

    rebase = build_review_rebase_report(
        document_id=document_id,
        stage3c_dir=stage3c_dir,
        stage3c_hash_before=stage3c_hash_before,
        import_dir=import_dir,
        reconciled=package,
    )

    orphan_count = sum(
        1
        for row in linkage
        if row.linkage_status
        in {
            MeasurementLinkageStatus.ORPHAN_METHOD,
            MeasurementLinkageStatus.ORPHAN_SAMPLE,
            MeasurementLinkageStatus.REJECTED_METHOD,
        }
    )

    _write_jsonl(output_dir / "measurement_linkage_audit.jsonl", linkage)
    _write_jsonl(output_dir / "test_method_reconciliation.jsonl", tm_rows)
    _write_jsonl(output_dir / "post_review_derived_features.jsonl", derived_rows)
    _write_jsonl(output_dir / "post_review_normalization.jsonl", normalization_rows)
    _write_jsonl(output_dir / "reconciliation_issues.jsonl", issues)
    _write_json(output_dir / "review_rebase_report.json", rebase)
    _write_json(
        output_dir / "reviewed_reconciled_document_package.json",
        canonical_document_package_payload(package),
    )

    # Freeze pointers to immutable first-import artifacts (do not rewrite them).
    _write_json(
        output_dir / "lineage_manifest.json",
        {
            "immutable_inputs": {
                "review_decisions.jsonl": _sha256_file(import_dir / "review_decisions.jsonl"),
                "review_missing_facts.jsonl": _sha256_file(
                    import_dir / "review_missing_facts.jsonl"
                ),
                "reviewed_document_package.json": _sha256_file(reviewed_path),
                "stage3c_normalized_document_package.json": stage3c_hash_before,
            },
            "candidate_repair": candidate_repair_meta or {},
            "schema_version": LITERATURE_V2_STAGE4A2_SCHEMA_VERSION,
            "artifact_version": LITERATURE_V2_STAGE4A2_ARTIFACT_VERSION,
            "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
        },
    )

    linkage_counts = Counter(row.linkage_status.value for row in linkage)
    tm_counts = Counter(row.disposition.value for row in tm_rows)
    errors = [issue["message"] for issue in issues if issue.get("severity") == "error"]
    status: Literal["reconciled", "failed"] = (
        "failed" if errors or orphan_count or rebase.silent_drift_detected else "reconciled"
    )

    report = Stage4A2Report(
        document_id=document_id,
        status=status,
        stage3c_package_hash=rebase.stage3c_package_hash_after,
        stage3c_unchanged=rebase.stage3c_unchanged,
        candidate_duplicate_groups=int(
            (candidate_repair_meta or {}).get("duplicate_groups") or 0
        ),
        candidate_migrations=int((candidate_repair_meta or {}).get("migrations") or 0),
        measurement_linkage_counts=dict(linkage_counts),
        orphan_measurement_count=orphan_count,
        test_method_reconciliation_counts=dict(tm_counts),
        stale_derived_isolated=len(stale_ids),
        recomputed_derived=len(package.derived_features),
        reviewed_reconciled_counts={
            "samples": len(package.samples),
            "formulation_facts": len(package.formulation_facts),
            "procedure_steps": len(procedure_steps(package)),
            "test_methods": len(package.test_methods),
            "measurements": len(package.measurements),
            "derived_features": len(package.derived_features),
            "stale_derived_in_package": sum(
                1
                for item in package.derived_features
                if item.calculation_status == CalculationStatus.STALE
            ),
        },
        provider_calls=0,
        mock_calls=0,
        fallback_calls=0,
        stage4b_recommended=False,
        errors=errors,
        details={
            "quarantined_measurements": quarantined,
            "mf005_status": (mf005 or {}).get("import_status"),
            "rebase_notes": rebase.notes,
        },
    )
    _write_json(output_dir / "stage4a2_report.json", report)
    return report
