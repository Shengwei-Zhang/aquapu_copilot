"""Sample-linked quantities from the reviewed PDF sample grids, in their printed units."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from scripts.literature_ml_released import build_released

# Column order was read on the rendered PDF, including spanning headers and footnotes.
MLA_FORM = "TBL-64CDCB7FAABFB5CB21EA"
MLA_FILM = "TBL-8D232439C2BC385B1D31"
HSI_FORM = "TBL-69FB888F6E314A06957A"
CWPU_FORM = "TBL-7E5EF6B1638DE5430045"
CWPU_FILM = "TBL-62209D38A17C7937F42A"
AS_FORM = "TBL-5D83CE44AA2D9C8BDE24"
AS_TGA = "TBL-3E26025CCA4DB92781B2"
PSA_FORM = "TBL-65620ECC743E776920EC"
PSA_SOL = "TBL-8768D4EC6B59A785ED29"
PSA_ADH = "TBL-20C1C4C0C74ADC1FAA2F"
PAWPU = "TBL-2809F51410E6E3853F5D"
DDI_FORM = "TBL-BAE347459D994D87AC65"
DDI_EMUL = "TBL-75D86B333723454EEA32"

# Printed material quantities. Separate named components of a single source cell
# retain the same evidence, component position, and written order.
INPUTS = {
    MLA_FORM: [("PTMG", "mole ratio"), ("H12MDI", "mole ratio"), ("DMPA", "mole ratio"),
               ("TEA", "mole ratio"), ("EDA/MLA", "mole ratio"), ("MLA", "mol %")],
    HSI_FORM: [(n, "g") for n in ("IPDI", "PBA2000", "DMPA", "DBTDL", "TEA", "HPSi-NH2", "water")],
    CWPU_FORM: [("IPDI:PTMG:BDO:DMAD:DBA", "mol")],
    AS_FORM: [(n, "mmol") for n in ("PTMEG", "IPDI", "HDI", "BDO")] + [("hard_segment", "wt %")],
    PSA_FORM: [(n, "mol") for n in ("PPG", "HHTPB", "HDI", "DMPA", "BDO", "EDA", "AEEA", "ODA")],
    DDI_FORM: [("DDI:IPDI", "mass ratio")] + [(n, "g") for n in ("IPDI", "DDI", "PTMEG", "DMPA", "BDO", "EDA")] + [("TEA", "mL")],
}
# Physical endpoints with target units. N/25 mm is converted once, when building
# the outcome. Uncertainty stays in its own field and never becomes an input.
OUTPUTS = {
    MLA_FILM: [("tensile_strength_mpa", "MPa"), ("young_modulus_mpa", "MPa"), ("elongation_pct", "%")],
    CWPU_FORM: [None, ("solid_content_pct", "%")],
    CWPU_FILM: [("water_contact_angle_deg", "deg"), ("glass_transition_c", "°C"), ("tga_50pct_loss_c", "°C"),
                ("char_residue_pct", "%")],
    AS_TGA: [("tga_onset_c", "°C"), ("tga_50pct_loss_c", "°C"), ("dtg_peak1_c", "°C"), ("dtg_peak2_c", "°C"), ("dtg_peak3_c", "°C")],
    PSA_SOL: [("gel_content_pct", "%"), ("gel_swelling_pct", "%"), ("sol_mn_g_mol", "g/mol"),
              ("sol_mw_g_mol", "g/mol"), ("sol_dispersity", "1"), ("sol_slice_log_mw_sd", "1")],
    PSA_ADH: [("loop_tack_n_mm", "N/25 mm")] * 2 + [("holding_time_h", "h")] * 2 + [("peel_180_n_mm", "N/25 mm")] * 2,
    PAWPU: [("water_contact_angle_deg", "deg"), ("ethylene_glycol_contact_angle_deg", "deg"),
            ("surface_energy_dispersive_mj_m2", "mJ/m²"), ("surface_energy_polar_mj_m2", "mJ/m²"), ("surface_free_energy_mj_m2", "mJ/m²")],
    DDI_EMUL: [("solid_content_pct", "%"), ("emulsion_appearance", None), ("particle_size_nm", "nm"), ("viscosity_mpas", "mPa·s")],
}
SUFFIX = {"g": "g", "mL": "ml", "mmol": "mmol", "mol": "mol", "mole ratio": "mole_ratio",
          "mol %": "mol_pct", "wt %": "wt_pct", "mass ratio": "mass_ratio"}


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def number(text):
    normalized = unicodedata.normalize("NFKC", str(text)).replace("−", "-")
    normalized = re.sub(r"\.\s+(?=\d)", ".", normalized).strip()
    pattern = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    if not re.fullmatch(pattern, normalized):
        raise ValueError(f"Unrecognized printed number: {text}")
    return float(normalized.replace(",", ""))


def evidence(row):
    return {k: row[k] for k in ("value_evidence_id", "sample_evidence_id", "header_evidence_ids", "table_id",
                               "row_index", "column_index", "bbox")} | {"pdf_page": row["page"]}


def amounts(row, material):
    raw = row["raw_value"]
    if material == "DDI:IPDI":
        lhs, rhs = raw.split("∶")
        return [(material, number(lhs) / number(rhs))]
    if material == "EDA/MLA":
        names, parts = material.split("/"), raw.split("/")
    elif material == "IPDI:PTMG:BDO:DMAD:DBA":
        names, parts = material.split(":"), raw.split(":")
    else:
        return [(material, number(raw))]
    return [(name, number(value)) for name, value in zip(names, parts, strict=True)]


def feature_key(name, unit):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") + "_" + SUFFIX[unit]


def build_tables(source_dir: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Return sample ingredients, all outcome dispositions and one audit per source cell."""
    source = Path(source_dir)
    rows = lines(source / "native_sample_observations.jsonl")
    native = {sha: json.loads((source / "native" / f"{sha}.json").read_bytes())
              for sha in {x["sha256"] for x in rows}}
    recipes = defaultdict(dict)
    refs = defaultdict(dict)
    ingredient_rows, outcomes, audit = [], [], []
    released_facts, released_outcomes = build_released(source)
    duplicates = {x.get("value_evidence_id"): x["entity_id"] for x in released_outcomes if x.get("value_evidence_id")}
    for x in released_outcomes:
        if x["source_sha256"].startswith("be96ea1b"):
            key = x["source_sha256"], x["sample"]
            for name in x["formulation_features"]:
                recipes[key][name] = x["feature_values"][name]
                refs[key][name] = x["feature_evidence"][name]

    for row in rows:
        table, col = row["table_id"], row["column_index"]
        base = {"source_sha256": row["sha256"], "document_id": row["document_id"], "sample": row["sample_raw"],
                "source_value": row["raw_value"], "source_header": row["header_path_raw"], **evidence(row)}
        source_id = row["value_evidence_id"]
        if col <= len(INPUTS.get(table, [])):
            material, unit = INPUTS[table][col-1]
            parts = amounts(row, material)
            for idx, (name, qty) in enumerate(parts):
                feature = feature_key(name, unit)
                key = row["sha256"], row["sample_raw"]
                recipes[key][feature] = qty
                refs[key][feature] = [evidence(row)]
                item = {**base, "ingredient_id": f"grid-{source_id}-{idx}", "material_name_raw": name,
                        "source_unit": unit, "amount": qty, "unit": unit, "feature_name": feature,
                        "usable_as_formulation_input": True, "quantity_evidence": [evidence(row)],
                        "record_kind": "formulation_parameter" if name in {"hard_segment", "DDI:IPDI"} else "ingredient"}
                ingredient_rows.append(item)
            audit.append({**base, "disposition": "formulation_input", "reason": "原文表头、配方行和单位经核对。",
                          "components": [n for n, _ in parts]})
        else:
            target = OUTPUTS.get(table, [])
            if not 0 < col <= len(target) or target[col-1] is None:
                raise ValueError(f"Unreviewed PDF table column {table} / {col}")

    for row in rows:
        table, col = row["table_id"], row["column_index"]
        if col <= len(INPUTS.get(table, [])):
            continue
        key = row["sha256"], row["sample_raw"]
        raw, (code, unit) = row["raw_value"], OUTPUTS[table][col-1]
        pieces = raw.split("±")
        val = number(pieces[0]) if unit and raw != "/" else None
        spread = number(pieces[1]) if len(pieces) == 2 else None
        feature_values = dict(recipes[key])
        feature_evidence = dict(refs[key])
        relation, reason = "=", "原表数值和同篇、同样品的配方均已核对。"
        if not unit or raw == "/":
            relation, reason = "unreported" if raw == "/" else "qualitative", "原刊未报告对应峰值。" if raw == "/" else "原刊为乳液外观描述。"
        if table == PSA_ADH:
            feature_values["test_temperature_c"] = 25 if col % 2 else 60
            feature_evidence["test_temperature_c"] = [evidence(row)]
            if code == "holding_time_h" and val == 100:
                relation, reason = ">=", "持粘试验在 100 h 截止，两个温度的 PSA2 均为右删失。"
        if table == PSA_SOL and code == "gel_swelling_pct" and val == 0:
            relation, reason = "not_applicable", "该配方完全溶解，原刊 0 表示无凝胶可进行溶胀试验。"
        if not recipes[key] and relation == "=":
            reason = "缺少同篇、同样品可核查的配方输入。"
        eligible = bool(recipes[key]) and val is not None and relation == "="
        rec = {"source_sha256": key[0], "document_id": row["document_id"], "sample": key[1],
               "observation_id": "grid-" + row["value_evidence_id"], "target_code": code,
               "target_value": val / 25 if unit == "N/25 mm" else val,
               "target_unit": "N/mm" if unit == "N/25 mm" else unit,
               "relation": relation, "eligible_exact": eligible, "eligibility_reason": reason,
               "target_spread": spread, "source_value": raw, "source_unit": unit,
               "locator": f'{row["caption"].splitlines()[0]} · {key[1]} · 第{col+1}列',
               "feature_values": feature_values, "feature_evidence": feature_evidence,
               "formulation_features": sorted(recipes[key]), **evidence(row)}
        if row["value_evidence_id"] in duplicates:
            rec["same_source_release_entity_id"] = duplicates[row["value_evidence_id"]]
        outcomes.append(rec)
        audit.append({**evidence(row), "source_sha256": key[0], "document_id": row["document_id"],
                      "sample": key[1], "source_value": raw, "source_header": row["header_path_raw"],
                      "disposition": "outcome_exact" if eligible else relation, "reason": reason,
                      "observation_id": rec["observation_id"]})
    return ingredient_rows, outcomes, audit
