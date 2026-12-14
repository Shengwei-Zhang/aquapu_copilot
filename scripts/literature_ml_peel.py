"""Bind literature peel labels to reviewed source cells, recipes and test conditions.

The sidecar is a transcription of the cited primary PDFs. Matching uses the
source hash, sample, phase and substrate. Locator and value alone cannot identify
a sample. No PDF parser, external service or model is needed at build time.
"""

from __future__ import annotations

import hashlib
import json
from math import isclose
from pathlib import Path

# Denominator width, in mm, for loads expressed in N on the given width.
_WIDTH_MM = {"N/mm": 1, "N/m": 1000, "kN/m": 1, "N/15mm": 15, "N/cm": 10, "N/(2.5cm)": 25}
_KEYS = ("sample", "substrate", "test_stage", "water_condition")
_SIDECAR = Path(__file__).with_suffix(".json")


def _fingerprint(*values: object) -> str:
    payload = json.dumps(values, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def _matches(criteria: dict, source: dict) -> bool:
    return all(source.get(key) in allowed for key, allowed in criteria.items())


def _verified_cells(series: list[dict]) -> dict:
    cells = {}
    for table in series:
        for sample, values in table["samples"].items():
            for column, value in zip(table["columns"], values, strict=True):
                dims = {"sample": sample, **column}
                key = tuple(dims.get(k) for k in _KEYS)
                marker = ">" if str(value).startswith(">") else "="
                cell = {
                    "source_value": float(str(value).removeprefix(">")),
                    "source_unit": table["source_unit"],
                    "relation": marker,
                    "pdf_page": table["pdf_page"],
                    "locator": table["locator"],
                    "table_dimensions": dims,
                }
                if key in cells:
                    raise ValueError(f"Ambiguous reviewed cell: {key!r}")
                cells[key] = cell
    return cells


def _review(source: dict, study: dict, cell: dict | None) -> dict:
    source_hash = source["source_sha256"]
    sample = source["sample"]
    feature_values = {}
    feature_evidence = {}
    formulation_features = []
    warnings = []
    exclusions = []
    recipe_group = sample
    possible_shared_control = None
    repeated_locations = []
    released_cells = []
    for rule in study.get("rules", []):
        if not _matches(rule["match"], source):
            continue
        ref = {k: rule[k] for k in ("pdf_page", "locator", "basis")}
        for name, value in rule.get("features", {}).items():
            if name in feature_values and feature_values[name] != value:
                raise ValueError(f"Conflicting evidence for {sample}: {name}")
            feature_values[name] = value
            feature_evidence.setdefault(name, []).append(ref)
            if rule.get("role") == "formulation" and name not in formulation_features:
                formulation_features.append(name)
        if "warning" in rule:
            warnings.append({**ref, "reason": rule["warning"]})
        if "exclude" in rule:
            exclusions.append(rule["exclude"])
        if "recipe_group" in rule:
            recipe_group = rule["recipe_group"]
        if "possible_shared_control" in rule:
            possible_shared_control = rule["possible_shared_control"]
        if rule.get("repeat"):
            repeated_locations.append(ref)
        if "released_measurement_id" in rule:
            released_cells.append(
                {
                    "measurement_id": rule["released_measurement_id"],
                    "source_cell_id": rule["released_source_cell_id"],
                    **ref,
                }
            )

    relation = source["relation"]
    unit = source["source_unit"]
    raw_value = source["source_value"]
    agreement = bool(
        cell
        and cell["relation"] == relation
        and cell["source_unit"] == unit
        and isclose(cell["source_value"], raw_value, abs_tol=1e-10, rel_tol=0)
    )
    if not agreement:
        exclusions.insert(0, "source_cell_mismatch" if cell else "no_reviewed_source_cell")
    if relation != "=":
        exclusions.append("censored_lower_bound" if relation == ">" else "non_exact_relation")
    if not formulation_features:
        exclusions.append("no_resolved_formulation_or_preparation_input")
    if unit not in _WIDTH_MM:
        exclusions.append("unknown_denominator")
    eligible = not exclusions
    dims = dict(zip(_KEYS, (source.get(k) for k in _KEYS), strict=True))
    key = _fingerprint(source_hash, dims)
    row = {
        "observation_id": source["observation_id"],
        "source_sha256": source_hash,
        "source_pdf": source["source_pdf"],
        "sample": sample,
        "source_value": raw_value,
        "source_unit": unit,
        "relation": relation,
        "target_n_per_mm": raw_value / _WIDTH_MM[unit] if unit in _WIDTH_MM else None,
        "pdf_page": cell["pdf_page"] if cell else source["pdf_page"],
        "locator": cell["locator"] if cell else source["locator"],
        "candidate_pdf_page": source["pdf_page"],
        "candidate_locator": source["locator"],
        "candidate_evidence": {
            field: source[field]
            for field in (
                "pdf_page",
                "evidence_bbox_fraction",
                "source_passage_whitespace_normalized",
            )
            if field in source
        },
        "target_evidence": cell,
        "feature_values": feature_values,
        "feature_evidence": feature_evidence,
        "formulation_features": sorted(formulation_features),
        "review_status": "source_checked" if agreement else "unresolved_source_cell",
        "eligible_exact": eligible,
        "eligibility_reason": ";".join(exclusions) if exclusions else "verified_exact_with_input",
        "issues": warnings,
        "possible_shared_control_sample": possible_shared_control,
        "repeat_evidence": repeated_locations,
        "released_cell_links": released_cells,
        "observation_key": key,
        "formulation_group_id": _fingerprint(source_hash, recipe_group),
        "preparation_group_id": _fingerprint(source_hash, sample),
        "source_group_id": source_hash,
    }
    if "reported_plus_minus" in source:
        row["reported_plus_minus"] = source["reported_plus_minus"]
    return row


def build_peel(source_dir: Path) -> tuple[list[dict], list[dict]]:
    """Return all observations and one disposition per input observation ID.

    eligible_exact means the reported value can enter an exact-response dataset
    with at least one resolved formulation/process feature. It does not imply a
    common test protocol or fully identified chemistry. All features listed in
    formulation_features are included in feature_values. Group IDs and sample
    identifiers are metadata for split assignment and must stay out of predictors.
    """
    studies = json.loads(_SIDECAR.read_text(encoding="utf-8"))["studies"]
    cells = {source_hash: _verified_cells(s["measurements"]) for source_hash, s in studies.items()}
    by_key = {}
    ids = set()
    rows, audit = [], []
    with (Path(source_dir) / "peel" / "sample_measurements.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            source = json.loads(line)
            observation_id = source["observation_id"]
            if observation_id in ids:
                raise ValueError(f"Repeated input observation_id: {observation_id}")
            ids.add(observation_id)
            source_hash = source["source_sha256"]
            dims = tuple(source.get(key) for key in _KEYS)
            cell = cells.get(source_hash, {}).get(dims)
            row = _review(source, studies.get(source_hash, {}), cell)
            key = row["observation_key"]
            if row["review_status"] == "source_checked" and key in by_key:
                row.update(
                    eligible_exact=False,
                    eligibility_reason="same_source_cell",
                    duplicate_of=by_key[key],
                )
            elif row["review_status"] == "source_checked":
                by_key[key] = observation_id
            rows.append(row)

    source_sample_ids = {(r["source_sha256"], r["sample"]): r["observation_id"] for r in rows}
    for row in rows:
        peer = row["possible_shared_control_sample"]
        if peer:
            row["possible_shared_control_id"] = source_sample_ids.get((row["source_sha256"], peer))
        audit.append(
            {
                "observation_id": row["observation_id"],
                "source_sha256": row["source_sha256"],
                "review_status": row["review_status"],
                "eligible_exact": row["eligible_exact"],
                "disposition": "include_exact" if row["eligible_exact"] else "retain_outside_exact",
                "reason": row["eligibility_reason"],
                "issues": row["issues"],
                "duplicate_of": row.get("duplicate_of"),
                "released_cell_links": row["released_cell_links"],
                "possible_shared_control_id": row.get("possible_shared_control_id"),
                "pdf_page": row["pdf_page"],
                "locator": row["locator"],
            }
        )
    return rows, audit
