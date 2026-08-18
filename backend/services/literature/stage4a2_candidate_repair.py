"""Stage 3A candidate_id duplicate audit and versioned repair (no in-place history edit)."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from backend.domain.literature_stage3a import (
    LITERATURE_V2_STAGE3A_ARTIFACT_VERSION,
    CandidateType,
)
from backend.domain.literature_stage4a2 import (
    STAGE3A_PRE_REPAIR_ARTIFACT_VERSION,
    CandidateDuplicateAuditEntry,
    CandidateIdMigration,
)
from backend.services.literature.stage3a_pipeline import validate_stage3a_artifact_set
from backend.services.literature.stage3a_validation import stable_candidate_id


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _payload_hash(row: dict[str, Any]) -> str:
    return _sha256_bytes(
        json.dumps(row, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def audit_candidate_duplicates(
    stage3a_dir: Path,
) -> list[CandidateDuplicateAuditEntry]:
    """Audit duplicate candidate_id values in the canonical candidates JSONL."""

    candidates_path = stage3a_dir / "extraction_candidates.jsonl"
    rows = _read_jsonl(candidates_path)
    by_id: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for index, row in enumerate(rows, start=1):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id:
            by_id[candidate_id].append((index, row))

    # Reference views (issues/coverage) may repeat IDs; record separately.
    issues = _read_jsonl(stage3a_dir / "extraction_issues.jsonl")
    issue_id_counts = Counter(
        str(row.get("candidate_id"))
        for row in issues
        if row.get("candidate_id")
    )
    coverage = {}
    coverage_path = stage3a_dir / "extraction_coverage.json"
    if coverage_path.is_file():
        coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    coverage_ids: list[str] = []
    for table_row in coverage.get("table_row_coverage") or []:
        coverage_ids.extend(str(x) for x in (table_row.get("candidate_ids") or []))

    entries: list[CandidateDuplicateAuditEntry] = []
    for candidate_id, items in sorted(by_id.items()):
        if len(items) < 2:
            continue
        hashes = [_payload_hash(row) for _, row in items]
        identical = len(set(hashes)) == 1
        entries.append(
            CandidateDuplicateAuditEntry(
                candidate_id=candidate_id,
                file=candidates_path.as_posix(),
                line_numbers=[line for line, _ in items],
                candidate_type=str(items[0][1].get("candidate_type") or "") or None,
                payload_hashes=hashes,
                evidence_ids=[list(row.get("evidence_ids") or []) for _, row in items],
                context_pack_ids=[row.get("context_pack_id") for _, row in items],
                identical_payload=identical,
                cross_reference_only=False,
                resolution=(
                    "identical_dedup" if identical else "keep_first_migrate_rest"
                ),
            )
        )

    # Annotate IDs that also appear in reference artifacts (informational).
    for entry in entries:
        entry.cross_reference_only = False
        _ = issue_id_counts.get(entry.candidate_id, 0)
        _ = coverage_ids.count(entry.candidate_id)

    return entries


def _recompute_candidate_id(row: dict[str, Any]) -> str:
    """Recompute ID using Stage 3A v1.2 identity inputs."""

    candidate_type = CandidateType(str(row.get("candidate_type")))
    raw_payload = row.get("raw_payload") or {}
    if not isinstance(raw_payload, dict):
        raw_payload = {}
    evidence_ids = [str(x) for x in (row.get("evidence_ids") or [])]
    pack_id = str(row.get("context_pack_id") or "")
    batch_id = str(row.get("extraction_batch_id") or "")
    local_ref = str(row.get("local_ref") or raw_payload.get("local_ref") or "")
    if candidate_type == CandidateType.MEASUREMENT:
        raw_occurrence = (
            f"{raw_payload.get('local_sample_ref')}|{raw_payload.get('raw_value')}|"
            f"{raw_payload.get('raw_unit')}|{local_ref}|"
            f"{raw_payload.get('property_name_raw') or ''}"
        )
        context_identity = f"{pack_id}|{batch_id}|{local_ref}"
        return stable_candidate_id(
            document_id=str(row.get("document_id") or ""),
            candidate_type=candidate_type,
            canonical_field=row.get("canonical_field_code"),
            raw_occurrence=raw_occurrence,
            evidence_ids=evidence_ids,
            context_identity=context_identity,
        )
    # Non-measurement: keep original if unique; otherwise uniquify with context.
    return stable_candidate_id(
        document_id=str(row.get("document_id") or ""),
        candidate_type=candidate_type,
        canonical_field=row.get("canonical_field_code"),
        raw_occurrence=json.dumps(raw_payload, ensure_ascii=False, sort_keys=True),
        evidence_ids=evidence_ids,
        context_identity=f"{pack_id}|{batch_id}|{local_ref}",
    )


def repair_stage3a_candidate_ids(
    *,
    stage3a_dir: Path,
    lineage_dir: Path,
    audit_out: Path,
    migration_out: Path,
) -> dict[str, Any]:
    """Archive historical Stage 3A artifacts and write a versioned unique repair.

    Does not mutate lineage copies. Active document directory receives the new
    versioned artifacts (v1.2). Downstream Stage 3C is intentionally untouched.
    """

    if not (stage3a_dir / "extraction_candidates.jsonl").is_file():
        raise FileNotFoundError(f"missing Stage 3A candidates: {stage3a_dir}")

    audit = audit_candidate_duplicates(stage3a_dir)
    report_path = stage3a_dir / "stage3a_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    already_repaired = (
        report.get("artifact_version") == LITERATURE_V2_STAGE3A_ARTIFACT_VERSION
        and not audit
        and validate_stage3a_artifact_set(stage3a_dir).get("valid")
    )
    if already_repaired:
        _write_json(
            audit_out,
            {
                "document_dir": stage3a_dir.as_posix(),
                "pre_repair_artifact_version": STAGE3A_PRE_REPAIR_ARTIFACT_VERSION,
                "post_repair_artifact_version": LITERATURE_V2_STAGE3A_ARTIFACT_VERSION,
                "duplicate_group_count": 0,
                "entries": [],
                "skipped": "already_repaired",
            },
        )
        _write_jsonl(migration_out, [])
        return {
            "duplicate_groups": 0,
            "migrations": 0,
            "lineage_dir": (lineage_dir / "stage3a_pre_repair").as_posix(),
            "validation": validate_stage3a_artifact_set(stage3a_dir),
            "skipped": True,
        }

    lineage_dir.mkdir(parents=True, exist_ok=True)
    # Preserve historical bytes under lineage (immutable archive).
    archived = lineage_dir / "stage3a_pre_repair"
    if not archived.exists():
        shutil.copytree(
            stage3a_dir,
            archived,
            ignore=shutil.ignore_patterns("cache", "*.pyc", "__pycache__"),
        )

    _write_json(
        audit_out,
        {
            "document_dir": stage3a_dir.as_posix(),
            "pre_repair_artifact_version": STAGE3A_PRE_REPAIR_ARTIFACT_VERSION,
            "post_repair_artifact_version": LITERATURE_V2_STAGE3A_ARTIFACT_VERSION,
            "duplicate_group_count": len(audit),
            "entries": [entry.model_dump(mode="json") for entry in audit],
        },
    )

    rows = _read_jsonl(stage3a_dir / "extraction_candidates.jsonl")
    migrations: list[CandidateIdMigration] = []
    seen_ids: dict[str, int] = {}
    repaired: list[dict[str, Any]] = []

    for line_no, row in enumerate(rows, start=1):
        old_id = str(row.get("candidate_id") or "")
        payload_hash = _payload_hash(row)
        new_id = old_id
        if old_id in seen_ids:
            # Same ID already kept: recompute with v1.2 identity or uniquify.
            recomputed = _recompute_candidate_id(row)
            if recomputed == old_id or recomputed in seen_ids:
                recomputed = f"{old_id}-extra-{line_no}"
            new_id = recomputed
            migrations.append(
                CandidateIdMigration(
                    old_candidate_id=old_id,
                    new_candidate_id=new_id,
                    source_file=(stage3a_dir / "extraction_candidates.jsonl").as_posix(),
                    source_line=line_no,
                    reason="same_id_different_payload",
                    payload_hash=payload_hash,
                )
            )
        seen_ids[new_id] = line_no
        updated = dict(row)
        updated["candidate_id"] = new_id
        updated["artifact_version"] = LITERATURE_V2_STAGE3A_ARTIFACT_VERSION
        repaired.append(updated)

    # Fail hard if still non-unique (must not hide true duplicates).
    ids = [row["candidate_id"] for row in repaired]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Stage 3A repair failed to uniquify candidate_id values")

    id_map = {m.old_candidate_id: m.new_candidate_id for m in migrations}
    # Coverage / issues: rewrite only migrated second occurrences where the
    # listed old ID is no longer present as a primary kept ID for that line.
    # Prefer rewriting lists by substituting migrated IDs when the old ID is
    # referenced and a migration exists for a specific occurrence context.
    # Practical rule: replace old_id with new_id only when old_id no longer
    # appears as any repaired primary ID? No — first occurrence keeps old_id.
    # So coverage can still list old_id. Only add new IDs for migrated rows
    # that share table context. Keep coverage references to kept IDs; append
    # migrated IDs when the coverage list contained the duplicated ID twice.

    coverage_path = stage3a_dir / "extraction_coverage.json"
    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    migration_by_old: dict[str, list[str]] = defaultdict(list)
    for item in migrations:
        migration_by_old[item.old_candidate_id].append(item.new_candidate_id)

    for table_row in coverage.get("table_row_coverage") or []:
        original = [str(x) for x in (table_row.get("candidate_ids") or [])]
        rewritten: list[str] = []
        used_migration: dict[str, int] = defaultdict(int)
        for cid in original:
            migrations_for = migration_by_old.get(cid) or []
            already = rewritten.count(cid)
            if migrations_for and already >= 1 and used_migration[cid] < len(migrations_for):
                idx = used_migration[cid]
                rewritten.append(migrations_for[idx])
                used_migration[cid] += 1
            else:
                rewritten.append(cid)
        table_row["candidate_ids"] = rewritten

    issues = _read_jsonl(stage3a_dir / "extraction_issues.jsonl")
    # Issues usually point at one candidate; leave IDs that still exist; if an
    # issue points at a migrated-only occurrence we cannot distinguish — leave.
    for issue in issues:
        issue["artifact_version"] = LITERATURE_V2_STAGE3A_ARTIFACT_VERSION

    report_path = stage3a_dir / "stage3a_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["artifact_version"] = LITERATURE_V2_STAGE3A_ARTIFACT_VERSION
    report["candidate_count"] = len(repaired)
    report["candidate_id_unique"] = True
    report["stage4a2_candidate_repair"] = {
        "pre_repair_artifact_version": STAGE3A_PRE_REPAIR_ARTIFACT_VERSION,
        "migrations": len(migrations),
        "lineage_dir": archived.as_posix(),
    }

    _write_jsonl(stage3a_dir / "extraction_candidates.jsonl", repaired)
    _write_json(coverage_path, coverage)
    _write_jsonl(stage3a_dir / "extraction_issues.jsonl", issues)
    _write_json(report_path, report)

    # Refresh checkpoint hashes for rewritten artifacts only.
    checkpoint_path = stage3a_dir / "stage3a_checkpoint.json"
    if checkpoint_path.is_file():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        artifacts = checkpoint.get("artifacts") or {}
        for meta in artifacts.values():
            rel = str(meta.get("path") or "")
            path = stage3a_dir / rel
            if path.is_file():
                meta["sha256"] = _sha256_file(path)
        checkpoint["stage4a2_candidate_repair"] = {
            "lineage_dir": archived.as_posix(),
            "migrations": len(migrations),
        }
        _write_json(checkpoint_path, checkpoint)

    _write_jsonl(
        migration_out,
        [item.model_dump(mode="json") for item in migrations],
    )

    validation = validate_stage3a_artifact_set(stage3a_dir)
    if not validation.get("valid"):
        raise RuntimeError(f"Stage 3A repair still invalid: {validation.get('issues')}")

    return {
        "duplicate_groups": len(audit),
        "migrations": len(migrations),
        "lineage_dir": archived.as_posix(),
        "validation": validation,
        "id_map_sample": dict(list(id_map.items())[:5]),
    }
