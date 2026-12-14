"""Apply audited per-sample additions to the two peel tasks and their evidence records."""

import json
import math
import re
from collections import defaultdict
from pathlib import Path

PATCHES = {
    geometry: Path(__file__).with_name("peel_gap_" + geometry.lower() + ".json")
    for geometry in ("T", "180")
}
# target_solids_wt_pct is a specified process setpoint. Endpoint readings and
# post-test observations, including failure modes, are forbidden as predictors.
FORBIDDEN = re.compile(
    r"(?:^|_)(?:y|label|target|prediction|predicted|strength|failure|"
    r"outcome|adhesion_value|raw_value|source_value|spread|replicate_sd|"
    r"peel_(?:t_|180_)?n_(?:per_)?mm|replicate_force|result|"
    r"row_id|document_id|sample_id|study_group|formulation_group|protocol_group)(?:$|_)"
)
SCHEMA = {
    "geometry",
    "document_id",
    "samples",
    "row_ids",
    "features",
    "source",
    "locator",
    "evidence",
}


def equivalent(left, right):
    if str(left).strip() == str(right).strip():
        return True
    try:
        return math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-12)
    except (ValueError, TypeError):
        return False


def selected_rows(rows, patch):
    """Check every requested sample or ID against the source's specific geometry."""
    for selector, column in (("samples", "sample"), ("row_ids", "row_id")):
        if selector not in patch:
            continue
        values = patch[selector]
        if not isinstance(values, list) or not values or len(values) != len(set(values)):
            raise ValueError(f"Invalid {selector} in {patch['document_id']}")
        matched = [r for r in rows if r[column] in values]
        if {r[column] for r in matched} != set(values):
            raise ValueError(f"Unknown {selector} in {patch['document_id']}: {values}")
        rows = matched
    if not rows:
        raise ValueError(f"No matching rows for {patch['document_id']}")
    return rows


def apply_patches(matrices, trace_by_id):
    """Validate the full batch, fill empty x__ cells and return one audit entry per addition.

    Each returned 'field' is the CSV column (including x__). Trace feature dictionaries use
    the original unprefixed name, consistent with the published source adapters.
    """
    rows_by_id = {}
    by_document = defaultdict(list)
    for geometry, matrix in matrices.items():
        for row in matrix:
            rid = row["row_id"]
            if rid in rows_by_id or rid not in trace_by_id:
                raise ValueError(f"Nonunique row or missing trace: {rid}")
            trace = trace_by_id[rid]
            if trace["row_id"] != rid:
                raise ValueError(f"Misindexed trace: {rid}")
            source_doc = trace.get("document_id") or trace.get("study")
            if (source_doc and source_doc != row["document_id"]) or (
                trace.get("sample") and trace["sample"] != row["sample"]
            ):
                raise ValueError(f"Conflicting trace document or sample for {rid}")
            if not isinstance(trace.get("feature_values"), dict) or not isinstance(
                trace.get("gap_fill_evidence", {}), dict
            ):
                raise ValueError(f"Malformed feature trace for {rid}")
            rows_by_id[rid] = row
            by_document[geometry, row["document_id"]].append(row)

    additions = {}
    for geometry, path in PATCHES.items():
        for patch in json.loads(path.read_bytes()):
            if set(patch) - SCHEMA or patch.get("geometry") != geometry:
                raise ValueError(f"Invalid selector or geometry in {path}")
            citation = {k: patch.get(k) for k in ("source", "locator", "evidence")}
            if not all(isinstance(v, str) and v.strip() for v in citation.values()):
                raise ValueError(f"Incomplete evidence in {path}")
            doc = patch["document_id"]
            rows = selected_rows(by_document[geometry, doc], patch)
            features = patch["features"]
            if not isinstance(features, dict) or not features:
                raise ValueError(f"Empty or invalid feature list in {doc}")
            for name, value in features.items():
                if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or (
                    name != "target_solids_wt_pct" and FORBIDDEN.search(name)
                ):
                    raise ValueError(f"Ineligible predictor name {name}")
                if type(value) not in (int, float, str) or not str(value).strip():
                    raise ValueError(f"Invalid feature {name} in {doc}")
                if isinstance(value, (float, int)) and not math.isfinite(value):
                    raise ValueError(f"Non-finite value for {name}")
                column = "x__" + name
                for row in rows:
                    rid = row["row_id"]
                    trace_values = trace_by_id[rid]["feature_values"]
                    old = row.get(column)
                    pending = additions.get((rid, column), {}).get("value")
                    for other in (old, pending, trace_values.get(name)):
                        if other not in (None, "") and not equivalent(other, value):
                            raise ValueError(f"Conflicting {rid} {column}: {other!r} vs {value!r}")
                    if old not in (None, "") or pending is not None:
                        continue
                    additions[rid, column] = {
                        "row_id": rid,
                        "geometry": geometry,
                        "document_id": doc,
                        "sample": row["sample"],
                        "field": column,
                        "value": value,
                        **citation,
                    }

    for (rid, column), addition in additions.items():
        name = column.removeprefix("x__")
        rows_by_id[rid][column] = addition["value"]
        trace = trace_by_id[rid]
        trace["feature_values"][name] = addition["value"]
        trace.setdefault("gap_fill_evidence", {})[name] = {
            k: addition[k] for k in ("value", "locator", "source", "evidence")
        }
    return list(additions.values())
