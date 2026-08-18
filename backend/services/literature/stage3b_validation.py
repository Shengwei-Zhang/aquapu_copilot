"""Stage 3B relation-graph and package validators."""

from __future__ import annotations

from collections import defaultdict

from backend.domain.literature_stage3b import (
    ResolutionIssue,
    SampleRegistryEntry,
    SampleRelationEdge,
    Stage3BIssueCode,
)
from backend.domain.unified_extraction_schemas import (
    DocumentPackage,
    SampleRelationType,
)


def stable_id(prefix: str, *parts: str) -> str:
    import hashlib

    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16].upper()
    return f"{prefix}-{digest}"


def normalize_sample_code(code: str) -> str:
    return " ".join(code.strip().casefold().replace("−", "-").split())


def codes_similar_but_distinct(left: str, right: str) -> bool:
    """Reject automatic merge for near-miss codes such as WPU-1 vs WPU-10."""

    a = normalize_sample_code(left).replace(" ", "")
    b = normalize_sample_code(right).replace(" ", "")
    if a == b:
        return False
    # Numeric suffix near-miss: wpu-1 vs wpu-10 / pu-a vs wpu-a
    return a in b or b in a


def validate_relation_graph(
    *,
    document_id: str,
    samples: list[SampleRegistryEntry],
    relations: list[SampleRelationEdge],
) -> list[ResolutionIssue]:
    issues: list[ResolutionIssue] = []
    sample_ids = {sample.sample_id for sample in samples}
    alias_owners: dict[str, str] = {}
    for sample in samples:
        for alias in [sample.sample_code, *sample.aliases]:
            key = normalize_sample_code(alias)
            owner = alias_owners.get(key)
            if owner and owner != sample.sample_id:
                issues.append(
                    ResolutionIssue(
                        issue_id=stable_id("ISSUE", document_id, "alias", key),
                        document_id=document_id,
                        issue_code=Stage3BIssueCode.ALIAS_COLLISION,
                        message=f"Alias {alias!r} collides across samples.",
                        sample_id=sample.sample_id,
                    )
                )
            alias_owners[key] = sample.sample_id

    adjacency: dict[str, set[str]] = defaultdict(set)
    same_as: dict[str, set[str]] = defaultdict(set)
    for edge in relations:
        if edge.source_sample_id not in sample_ids:
            issues.append(
                ResolutionIssue(
                    issue_id=stable_id("ISSUE", edge.relation_id, "src"),
                    document_id=document_id,
                    issue_code=Stage3BIssueCode.DANGLING_SAMPLE_ID,
                    message="Relation source sample is missing.",
                    sample_id=edge.source_sample_id,
                )
            )
        if edge.target_sample_id not in sample_ids:
            issues.append(
                ResolutionIssue(
                    issue_id=stable_id("ISSUE", edge.relation_id, "tgt"),
                    document_id=document_id,
                    issue_code=Stage3BIssueCode.DANGLING_SAMPLE_ID,
                    message="Relation target sample is missing.",
                    sample_id=edge.target_sample_id,
                )
            )
        if edge.source_sample_id == edge.target_sample_id:
            issues.append(
                ResolutionIssue(
                    issue_id=stable_id("ISSUE", edge.relation_id, "self"),
                    document_id=document_id,
                    issue_code=Stage3BIssueCode.SELF_RELATION,
                    message="Self relation is forbidden.",
                    sample_id=edge.source_sample_id,
                )
            )
        if not edge.evidence_ids:
            issues.append(
                ResolutionIssue(
                    issue_id=stable_id("ISSUE", edge.relation_id, "evid"),
                    document_id=document_id,
                    issue_code=Stage3BIssueCode.RELATION_EVIDENCE_MISSING,
                    message="Relation lacks evidence_ids.",
                    sample_id=edge.source_sample_id,
                )
            )
        if edge.relation_type in {
            SampleRelationType.MODIFIED_FROM,
            SampleRelationType.PREPARED_SIMILARLY_TO,
            SampleRelationType.INTERMEDIATE_FOR,
        }:
            adjacency[edge.source_sample_id].add(edge.target_sample_id)
        if edge.relation_type == SampleRelationType.SAME_AS:
            same_as[edge.source_sample_id].add(edge.target_sample_id)
            same_as[edge.target_sample_id].add(edge.source_sample_id)

    # Inheritance cycle detection (directed).
    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str) -> bool:
        if node in visiting:
            return True
        if node in visited:
            return False
        visiting.add(node)
        for nxt in adjacency.get(node, set()):
            if _dfs(nxt):
                return True
        visiting.remove(node)
        visited.add(node)
        return False

    for node in list(adjacency):
        if _dfs(node):
            issues.append(
                ResolutionIssue(
                    issue_id=stable_id("ISSUE", document_id, "cycle", node),
                    document_id=document_id,
                    issue_code=Stage3BIssueCode.INHERITANCE_CYCLE,
                    message="Inheritance cycle detected.",
                    sample_id=node,
                )
            )
            break

    # Contradictory same-as vs distinct codes that are similar-but-distinct.
    code_by_id = {sample.sample_id: sample.sample_code for sample in samples}
    for source, targets in same_as.items():
        for target in targets:
            left = code_by_id.get(source, "")
            right = code_by_id.get(target, "")
            if left and right and codes_similar_but_distinct(left, right):
                issues.append(
                    ResolutionIssue(
                        issue_id=stable_id("ISSUE", source, target, "sameas"),
                        document_id=document_id,
                        issue_code=Stage3BIssueCode.CONTRADICTORY_SAME_AS,
                        message=(
                            f"Refusing same-as between similar-but-distinct codes "
                            f"{left!r} and {right!r}."
                        ),
                        sample_id=source,
                    )
                )
    return issues


def local_explicit_blocks_inherited(
    *,
    local_field_codes_by_sample: dict[str, set[str]],
    sample_id: str,
    inherited_field_code: str,
) -> bool:
    """Return True when a local explicit source fact must win over inheritance."""

    return inherited_field_code in local_field_codes_by_sample.get(sample_id, set())


def validate_resolved_package(package: DocumentPackage) -> list[str]:
    issues: list[str] = []
    sample_ids = {sample.sample_id for sample in package.samples}
    method_ids = {method.test_method_id for method in package.test_methods}
    for measurement in package.measurements:
        if not measurement.sample_id or measurement.sample_id not in sample_ids:
            issues.append(f"orphan/dangling measurement sample: {measurement.measurement_id}")
        if not measurement.test_method_id or measurement.test_method_id not in method_ids:
            issues.append(f"orphan/dangling measurement method: {measurement.measurement_id}")
    for fact in package.formulation_facts:
        if fact.sample_id not in sample_ids:
            issues.append(f"dangling formulation sample: {fact.fact_id}")
    try:
        from backend.domain.unified_extraction_schemas import (
            canonical_document_package_payload,
            document_package_from_canonical_payload,
        )

        first = canonical_document_package_payload(package)
        restored = document_package_from_canonical_payload(first)
        second = canonical_document_package_payload(restored)
        if first != second:
            issues.append("canonical DocumentPackage round-trip mismatch")
    except Exception as exc:  # noqa: BLE001
        issues.append(f"canonical package validation failed: {exc}")
    return issues
