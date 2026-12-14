"""Sample-level ML view of current literature releases. All page numbers are one-based.

Source_dir contains the native/, released/ and peel/ exports. The adjacent evidence
file holds document-local material definitions and transcriptions of sample recipes.
Reviewed paragraph IDs, pages and text digests are checked on every run. Native
table values are re-read and compared to the released record before use.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

EVIDENCE_FILE = Path(__file__).with_suffix(".evidence.json")
TARGETS = {
    "mechanical.tensile_strength": ("tensile_strength_mpa", "MPa"),
    "mechanical.elongation_at_break": ("elongation_pct", "%"),
    "mechanical.modulus": ("young_modulus_mpa", "MPa"),
    "dispersion.viscosity": ("viscosity_mpas", "mPa·s"),
    "dispersion.particle_size": ("particle_size_nm", "nm"),
    "dispersion.solids_content": ("solid_content_pct", "%"),
    "water.contact_angle": ("water_contact_angle_deg", "deg"),
    "water.absorption": ("water_absorption_pct", "%"),
    "adhesion.peel_180_degree": ("peel_strength_n_per_mm", "N/mm"),
}
# Source-specific table layouts verified against printed headers. Row lookup always
# uses the original sample label and never relies on an index from the legacy parser.
MEASUREMENT_TABLES = {
    "LIT-1424950D5CED": {
        "TBL-8D232439C2BC385B1D31": (
            0,
            {"tensile_strength_mpa": 1, "young_modulus_mpa": 2, "elongation_pct": 3},
        )
    },
    "LIT-BE96EA1BB581": {"TBL-2809F51410E6E3853F5D": (0, {"water_contact_angle_deg": 1})},
    "LIT-75B95F7E59B0": {
        "TBL-C777EE8F46ACD5D3B547": (
            0,
            {"storage_duration_month": 1, "particle_size_nm": 3, "viscosity_mpas": 4},
        ),
        "TBL-E01A5B2C13E15FF0BF44": (0, {"tensile_strength_mpa": 2}),
    },
    "LIT-E41A64C91F28": {
        "TBL-7066A65834549612894F": (0, {"water_absorption_pct": 1, "water_contact_angle_deg": 2}),
        "TBL-72CC6CD2189B36F42204": (0, {"storage_stability_category": 3}),
    },
    "LIT-839AB8306AF0": {
        "TBL-3A6D5DDF4E2602CAE53F": (
            1,
            {"centrifugal_stability_category": 3, "storage_duration_month": 4},
        )
    },
    "PAT-7A94C83A6C17": {
        "TBL-9B7A46182ED9FD031DC2": (
            0,
            {
                "solid_content_pct": 2,
                "viscosity_mpas": 3,
                "tensile_strength_mpa": 4,
                "elongation_pct": 5,
            },
        )
    },
}
# Printed material, unit and value column, including the two components in one
# cell in the MLA paper. An index after the column selects the numerator/second
# entry as printed under EDA/MLA; these are paired reagent amounts, not division.
INGREDIENT_TABLES = {
    "LIT-1424950D5CED": [
        (
            "TBL-64CDCB7FAABFB5CB21EA",
            {
                ("PTMG", "mole ratio"): (1, None),
                ("H12MDI", "mole ratio"): (2, None),
                ("DMPA", "mole ratio"): (3, None),
                ("TEA", "mole ratio"): (4, None),
                ("EDA", "mole ratio"): (5, 0),
                ("MLA", "mole ratio"): (5, 1),
                ("MLA", "mol %"): (6, None),
            },
        ),
    ],
    "LIT-AAEEF490E221": [
        ("TBL-38959416DDACE3B5E315", {("MK", "g"): (1, None), ("WPU", "g"): (2, None)})
    ],
    "THS-EF260825E03E": [
        (
            "TBL-9897CA3B6DC6F0DDD6B4",
            {
                **{
                    (n, "%"): (i, None)
                    for i, n in enumerate(("IPDI", "PPG", "DMPA", "BDO", "TEA", "EDA"), 1)
                },
                ("E-51", "g"): (7, None),
                ("E-51", "wt%"): (8, None),
            },
        ),
        ("TBL-B735E61FE1CE5DD35858", {("PPG", "g"): (2, None), ("CO", "g"): (3, None)}),
    ],
}

NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
READING = re.compile(
    rf"(?P<relation>>=|<=|[=<>~≈≤≥])?\s*(?P<value>{NUMBER})(?:\s*±\s*(?P<spread>{NUMBER}))?\s*(?:个月)?$"
)


def _json_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _fold(text):
    return " ".join(unicodedata.normalize("NFKC", str(text)).split()).strip()


def _parse(value):
    match = READING.fullmatch(_fold(value))
    if not match:
        return None, None, None
    relation = match["relation"] or "="
    return float(match["value"]), relation, float(match["spread"]) if match["spread"] else None


def _evidence_key(row):
    return row["release_id"], row["entity_id"]


def _display_sample(sample, doc_id):
    if doc_id == "PAT-7A94C83A6C17":
        for pattern, label in [
            (r"sample_(\d+)", "实施例"),
            (r"COMPARATIVE_EXAMPLE_(\d+)", "对比例"),
        ]:
            if match := re.fullmatch(pattern, sample or ""):
                return label + match[1]
    if doc_id == "PAT-666252D84970" and (
        match := re.fullmatch(r"(EX|COMP)(\d+)-ADHESIVE", sample or "")
    ):
        return {"EX": "实施例", "COMP": "对比例"}[match[1]] + match[2]
    return sample


class ReviewSource:
    def __init__(self, native, annotation):
        self.doc_id = native["summary"]["document_id"]
        self.annotation = annotation
        self.tables = {t["table_id"]: t for t in native["tables"]}
        self.blocks = {b["block_id"]: b for b in native["source_blocks"]}
        for block_id, expected in annotation.get("reviewed_blocks", {}).items():
            block = self.blocks.get(block_id)
            if (
                not block
                or block["page"] != expected["page"]
                or hashlib.sha256(block["text"].encode()).hexdigest() != expected["text_sha256"]
            ):
                raise ValueError(f"Reviewed source block changed: {self.doc_id} / {block_id}")

    def references(self, ids):
        return [
            {
                "block_id": b,
                "evidence_id": self.blocks[b]["evidence_id"],
                "pdf_page": self.blocks[b]["page"],
            }
            for b in ids
        ]

    def supplemental(self, name):
        return self.references(self.annotation.get("additional_evidence", {}).get(name, []))

    def sample_features(self, sample):
        values, references = {}, {}
        for part in self.annotation.get("sample_features", {}).get(sample, []):
            evidence = self.references(part["blocks"])
            if "visual_locator" in part:
                evidence.append(part["visual_locator"])
            for name, value in part["values"].items():
                values[name] = value
                references[name] = evidence
        return values, references

    def cell(self, table_id, sample, sample_col, value_col):
        table = self.tables.get(table_id)
        if not table:
            return None
        cells = table["physical_cells"]
        labels = [
            c for c in cells if c["column_index"] == sample_col and _fold(c["raw_text"]) == sample
        ]
        if len(labels) != 1:
            return None
        label = labels[0]
        values = [
            c
            for c in cells
            if c["row_index"] == label["row_index"] and c["column_index"] == value_col
        ]
        if len(values) != 1:
            return None
        cell = values[0]
        headers = [
            c
            for c in cells
            if c["row_index"] < label["row_index"]
            and c["row_index"] < table["header_row_count"]
            and c["column_index"] <= value_col < c["column_index"] + c["column_span"]
        ]
        return {
            "source_value": cell["raw_text"],
            "pdf_page": table["page"],
            "table_id": table_id,
            "row_index": cell["row_index"],
            "column_index": value_col,
            "cell_id": cell["cell_id"],
            "value_evidence_id": cell["evidence_id"],
            "sample_evidence_id": label["evidence_id"],
            "header_evidence_ids": [h["evidence_id"] for h in headers],
            "locator": (table.get("caption") or f"PDF p{table['page']}, {table_id}").splitlines()[
                0
            ],
        }


def _ingredient_table(source, sample, material, unit, amount):
    for table_id, columns in INGREDIENT_TABLES.get(source.doc_id, []):
        if (material, unit) not in columns:
            continue
        col, split = columns[material, unit]
        evidence = source.cell(table_id, sample, 0, col)
        if not evidence:
            continue
        raw = evidence["source_value"]
        if split is not None:
            parts = raw.split("/")
            if len(parts) != 2:
                continue
            raw = parts[split]
        value, relation, _ = _parse(raw)
        if relation == "=" and amount is not None and value == amount:
            return evidence
    return None


def _ingredient(row, previous, sample, source, material_registry):
    payload = row["payload"]
    raw, unit, amount = payload["material_name_raw"], payload["raw_unit"], payload["raw_value"]
    scalar, _, _ = _parse(amount)
    doc = source.doc_id
    name = raw
    # Two old records omit MLA in the raw name. Recover only with matching
    # original sample + mol % column + value in table 1.
    if (
        raw is None
        and doc == "LIT-1424950D5CED"
        and unit == "mol %"
        and _ingredient_table(source, sample, "MLA", unit, scalar)
    ):
        name = "MLA"
    evidence = _ingredient_table(source, sample, name, unit, scalar)
    definition = source.annotation.get("materials", {}).get(name, {})
    code = definition.get("material")
    identity = material_registry.get(code, {})
    issues = [definition["quality_issue"]] if "quality_issue" in definition else []
    identity_refs = source.references(definition.get("blocks", []))
    grade = definition.get("grade")
    quantity_evidence = [evidence] if evidence else []
    scope = "sample_recipe"
    basis = payload.get("value_basis")
    feature = None
    if evidence:
        suffix = {
            "g": "g",
            "%": "prepolymer_pct",
            "wt%": "prepolymer_pct",
            "mole ratio": "mole_ratio",
            "mol %": "mol_pct",
        }[unit]
        feature = f"{code.lower()}_{suffix}"
        if doc == "THS-EF260825E03E" and name == "PPG":
            grade = "N210" if sample.startswith("CWPU-") else "PPG1000"
        if suffix == "prepolymer_pct":
            basis = "wt % relative to total prepolymer as reported by Table 2-3"
        if raw is None:
            issues.append("原发布名称缺失，按同一样品和用量对回 MLA (mol %) 表头。")
    elif row["canonical_field_code"] == "formulation.nco_oh_ratio.reported":
        scope = "series_recipe_parameter"
        identity = {
            "identity_kind": "formulation_parameter",
            "canonical_name": "NCO/OH stoichiometric ratio",
        }
        quantity_evidence = source.supplemental("nco_oh_ratio") or source.supplemental(
            "optimum_not_series_sample"
        )
        issues.append(
            "NCO/OH 是计量关系，文中给出系列固定条件或优选条件，需落实到具体配方才可作样品输入。"
        )
    elif doc == "LIT-BE96EA1BB581" and code in {"PMDA", "APTES"}:
        values, refs = source.sample_features(sample)
        key = {"PMDA": "PMDA_added_to_AWPU_wt_pct", "APTES": "APTES_in_AWPU_base_wt_pct"}[code]
        if key in values and values[key] == scalar and unit == "wt %":
            feature, quantity_evidence = key, refs[key]
            basis = "AWPU base formulation for APTES; PMDA addition to the base as reported"
    elif doc == "PAT-666252D84970":
        key = {
            "EtOH": "GO_S1_ethanol_mL",
            "GO": "GO_S1_graphene_oxide_g",
            "KH550": "GO_S1_KH550_g",
            "water": "GO_S1_water_mL",
        }.get(code)
        values, refs = source.sample_features(sample)
        if key in values and scalar == values[key] and key.endswith("_" + str(unit)):
            feature, quantity_evidence = key, refs[key]
            scope, basis = "intermediate_charge", "step S1 amino-GO dispersion charge"
    elif (
        doc == "PAT-E09C7B2A7867"
        and sample == "对比例"
        and scalar is not None
        and unit == "g"
        and scalar
        == {
            "water": 400,
            "HDIgrade": 25,
            "DMPA": 12,
            "PBA/PTMG": 200,
            "DBTDL": 0.03,
            "BDO": 5,
        }.get(code)
    ):
        feature = f"{code.lower().replace('/', '_')}_g"
        quantity_evidence = identity_refs
        scope = "comparative_example_charge"
    elif doc == "LIT-7D3FC1E75EF3" and scalar is not None:
        scope = "reported_optimum"
        quantity_evidence = source.supplemental("optimum_not_series_sample")
        issues.append("EWPU 是系列通称。百分比对应文中优选条件，重复报道保留关联，未绑定独立实验。")
    if doc == "PAT-E09C7B2A7867" and code == "HDIgrade":
        issues.append("游离单体为 0.5%。该投料保留商品材料身份及牌号。")
    if scalar is None:
        issues.append("原记录无精确的数值用量。")
    if feature is None and scalar is not None and not issues:
        issues.append("缺少同时指向该样品、该材料和该读数的复核证据。")
    return {
        "source_sha256": row["source_sha256"],
        "document_id": doc,
        "release_id": row["release_id"],
        "entity_id": row["entity_id"],
        "sample_id": row["sample_id"],
        "sample": sample,
        "material_name_raw": raw,
        "canonical_material_name": identity.get("canonical_name"),
        "identity_kind": identity.get("identity_kind", "unresolved"),
        "grade": grade,
        "smiles": identity.get("smiles"),
        "repeat_unit_smiles": identity.get("repeat_unit_smiles"),
        "pubchem_cid": identity.get("pubchem_cid"),
        "inchikey": identity.get("inchikey"),
        "verification_source": identity.get("verification_source"),
        "identity_evidence": identity_refs,
        "previous_identity_status": previous.get("status"),
        "canonical_field_code_as_released": row["canonical_field_code"],
        "source_value": amount,
        "source_unit": unit,
        "source_value_basis": payload.get("value_basis"),
        "value_basis": basis,
        "quantity_scope": scope,
        "feature_name": feature,
        "feature_value": scalar if feature else None,
        "usable_as_formulation_input": feature is not None,
        "quality_issues": issues,
        "quantity_evidence": quantity_evidence,
        "release_evidence_ids": row["evidence_ids"],
        "evidence_ids": row["evidence_ids"],
        "pdf_page": (quantity_evidence or identity_refs or [{}])[0].get("pdf_page"),
        "table_id": (evidence or {}).get("table_id"),
        "cell_id": (evidence or {}).get("cell_id"),
        "raw_cell_text": (evidence or {}).get("source_value"),
        "basis": basis,
        "usable": feature is not None,
        "origin": "released",
    }


def _target(payload):
    original_code = payload["canonical_property_code"]
    raw_unit = payload.get("raw_unit")
    raw_value = payload.get("raw_value")
    value, relation, spread = _parse(raw_value)
    if original_code in TARGETS:
        code, unit = TARGETS[original_code]
        accepted = {unit}
        if unit == "deg":
            accepted.update({"degree", "°"})
        if raw_unit not in accepted:
            if raw_unit == "kPa" and original_code == "mechanical.tensile_strength":
                return "tensile_strength_kpa", "kPa", value, relation, spread
            return original_code, raw_unit, None, None, None
    elif (
        original_code == "dispersion.storage_stability"
        and value is not None
        and (raw_unit == "month" or "个月" in str(raw_value))
    ):
        code, unit = "storage_duration_month", "month"
    elif (
        original_code == "dispersion.storage_stability"
        and payload.get("property_name") == "centrifugal stability"
    ):
        code, unit = "centrifugal_stability_category", None
    else:
        code = (
            "storage_stability_category"
            if original_code == "dispersion.storage_stability"
            else original_code
        )
        unit = raw_unit
    return code, unit, value, relation, spread


def _outcome(row, sample, method, source, ingredients, peel):
    payload = row["payload"]
    code, unit, value, relation, spread = _target(payload)
    values, refs = source.sample_features(sample)
    for fact in ingredients:
        key = fact["feature_name"]
        if key:
            if key in values and values[key] != fact["feature_value"]:
                raise ValueError(f"Conflicting recipe feature {key} for {source.doc_id} / {sample}")
            values[key] = fact["feature_value"]
            refs[key] = fact["quantity_evidence"]
    observation = {
        "source_sha256": row["source_sha256"],
        "document_id": source.doc_id,
        "release_id": row["release_id"],
        "observation_id": row["entity_id"],
        "entity_id": row["entity_id"],
        "sample_id": row["sample_id"],
        "sample": sample,
        "measurement_name": payload["property_name"],
        "target_code": code,
        "target_value": value,
        "target_unit": unit,
        "relation": relation or "categorical",
        "reported_plus_minus": spread if spread is not None else payload.get("uncertainty"),
        "source_value": payload.get("raw_value"),
        "source_unit": payload.get("raw_unit"),
        "feature_values": values,
        "formulation_features": list(values),
        "feature_evidence": refs,
        "release_evidence_ids": row["evidence_ids"],
        "origin": "released",
        "eligible_exact": False,
        "test_method_id": row["test_method_id"],
        "method_conditions_as_released": method.get("conditions"),
        "substrate_pair_as_released": method.get("substrate_pair"),
        "pdf_page": None,
        "duplicate_of": None,
        "value_evidence_id": None,
        "table_id": None,
    }
    confirmed = False
    for table_id, (sample_col, columns) in MEASUREMENT_TABLES.get(source.doc_id, {}).items():
        if code not in columns:
            continue
        cell = source.cell(table_id, sample, sample_col, columns[code])
        if not cell:
            continue
        reported = cell["source_value"]
        print_value, print_op, print_spread = _parse(reported)
        if value is not None:
            confirmed = (value, relation, spread) == (print_value, print_op, print_spread)
        else:
            confirmed = _fold(reported) == _fold(payload["raw_value"])
        observation.update({k: v for k, v in cell.items() if k != "source_value"})
        observation["source_table_value"] = reported
        if source.doc_id == "LIT-839AB8306AF0":
            dose = source.cell(table_id, sample, sample_col, 0)
            val, sign, _ = _parse(dose["source_value"])
            if sign == "=":
                key = "hpsi_nh2_wt_pct"
                values[key], refs[key] = val, [dose]
                observation["formulation_features"].append(key)
        break

    if source.doc_id == "PAT-7A94C83A6C17" and code == "viscosity_mpas" and confirmed:
        # Native printed header includes the measurement temperature.
        values["test_temperature_c"] = 25
        refs["test_temperature_c"] = [
            {
                "table_id": observation["table_id"],
                "pdf_page": observation["pdf_page"],
                "evidence_ids": observation["header_evidence_ids"],
            }
        ]

    if source.doc_id == "PAT-666252D84970":
        pair = tuple(method.get("substrate_pair") or [])
        substrate = {
            ("PVC", "wood"): "PVC板/木板",
            ("wood", "steel"): "木板/钢板",
            ("steel", "PVC"): "钢板/PVC板",
        }.get(pair)
        matches = [
            x
            for x in peel
            if x["sample"] == sample
            and x["substrate"] == substrate
            and x["source_value"] == value
            and x["source_unit"] == unit
            and x["relation"] == relation
            and x["test_stage"] == "卸压24h"
            and x["water_condition"] == "浸水前"
            and x["pdf_page"] == 10
        ]
        if len(matches) == 1:
            partner = matches[0]
            confirmed = True
            observation.update(
                pdf_page=10,
                locator=partner["locator"],
                duplicate_of=partner["observation_id"],
                evidence_bbox_fraction=partner.get("evidence_bbox_fraction"),
            )
            values.update(
                substrate=substrate,
                peel_geometry=partner["peel_geometry"],
                test_stage=partner["test_stage"],
                water_condition=partner["water_condition"],
            )
            refs["peel_method"] = source.supplemental("peel_table")
    if source.doc_id == "THS-EF260825E03E":
        # The prose gives both values exactly. Fig 2-11 labels the leftmost and
        # rightmost bars with explicit N210:CO ratios that Table 2-4 binds to IDs.
        ratio = source.cell("TBL-B735E61FE1CE5DD35858", sample, 0, 1)
        endpoints = {"1:0": 7.24, "0:1": 1.44}
        confirmed = bool(
            ratio
            and endpoints.get(ratio["source_value"]) == value
            and code == "water_absorption_pct"
            and unit == "%"
        )
        observation.update(
            pdf_page=42,
            locator="PDF p32 表2-4 样品行，p41 图2-11 的 N210:CO 端点，p42 正文给出吸水率数值",
            source_evidence=[
                *source.supplemental("absorption_endpoints"),
                ratio,
                {"pdf_page": 41, "figure": "2-11", "bbox_fraction": [0.22, 0.51, 0.78, 0.89]},
            ],
        )
    if source.doc_id == "LIT-C4E98A769737":
        observation.update(
            relation="≈",
            pdf_page=1,
            locator="摘要 about 30 kPa",
            source_evidence=source.supplemental("approximate_abstract"),
        )
        relation = "≈"
    if value is None:
        reason = "原文为定性类别或无可验证数值，保留原报告值。"
        status = "qualitative"
    elif relation != "=":
        reason = "原文给出界限或近似值，保留关系符。"
        status = "bound_or_approximate"
    elif payload.get("estimated") or payload.get("fact_origin") != "source":
        reason = "发布记录标记为估计或衍生数值。"
        status = "requires_review"
    elif not confirmed:
        reason = "数值与具体样品仍缺逐行定位，需复核原文。"
        status = "requires_review"
    elif not observation["formulation_features"]:
        reason = "测量已核对，该样品尚缺可验证的投料或工艺输入。"
        status = "needs_recipe"
    else:
        reason = "原报告值、样品、材料或工艺特征均有可回查的同篇证据。"
        status = "sample_matched_exact"
        observation["eligible_exact"] = True
    observation.update(eligibility_status=status, eligibility_reason=reason)
    return observation


def build_released(source_dir: Path) -> tuple[list[dict], list[dict]]:
    """Return all current released formulation and measurement rows, including exclusions."""
    source_dir = Path(source_dir)
    mappings = json.loads(EVIDENCE_FILE.read_text(encoding="utf-8"))
    released = source_dir / "released"
    entities = _json_lines(released / "entities.jsonl")
    versions = {
        (r["release_id"], r["source_sha256"]) for r in _json_lines(released / "releases.jsonl")
    }
    if any((row["release_id"], row["source_sha256"]) not in versions for row in entities):
        raise ValueError("Entity does not belong to an active source release")
    form = [row for row in entities if row["entity_type"] == "formulation_fact"]
    measurements = [row for row in entities if row["entity_type"] == "measurement"]
    sources = {}
    for sha in sorted({row["source_sha256"] for row in form + measurements}):
        native = json.loads((source_dir / "native" / (sha + ".json")).read_text(encoding="utf-8"))
        if native["summary"]["sha256"] != sha:
            raise ValueError(f"Native PDF SHA mismatch: {sha}")
        sources[sha] = ReviewSource(native, mappings["documents"].get(sha, {}))
    previous = {_evidence_key(r): r for r in _json_lines(released / "material_identities.jsonl")}
    if set(previous) != {_evidence_key(r) for r in form}:
        raise ValueError("Material identity overlay does not match the current releases")
    by_id = {_evidence_key(row): row["payload"] for row in entities}
    if len(by_id) != len(entities):
        raise ValueError("Duplicate released entity ID")
    peel = defaultdict(list)
    for item in _json_lines(source_dir / "peel" / "sample_measurements.jsonl"):
        peel[item["source_sha256"]].append(item)

    def source_and_sample(row):
        source = sources[row["source_sha256"]]
        if source.doc_id != row["document_id"]:
            raise ValueError(
                f"Released document ID differs from native export: {row['document_id']}"
            )
        sample = by_id.get((row["release_id"], row["sample_id"]), {}).get("sample_code")
        return source, _display_sample(sample, source.doc_id)

    ingredients, outcomes = [], []
    recipes = defaultdict(list)
    for row in form:
        source, sample = source_and_sample(row)
        item = _ingredient(
            row, previous[_evidence_key(row)], sample, source, mappings["material_reference"]
        )
        ingredients.append(item)
        if row["sample_id"] and item["usable_as_formulation_input"]:
            recipes[row["release_id"], row["sample_id"]].append(item)
    for row in measurements:
        source, sample = source_and_sample(row)
        method = by_id.get((row["release_id"], row["test_method_id"]), {})
        item = _outcome(
            row,
            sample,
            method,
            source,
            recipes[row["release_id"], row["sample_id"]],
            peel[row["source_sha256"]],
        )
        outcomes.append(item)
    return ingredients, outcomes
