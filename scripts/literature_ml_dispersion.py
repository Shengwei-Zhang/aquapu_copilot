"""Read two additional, source-checked dispersion datasets from the archived physical grids."""

import json
import re
from collections import defaultdict
from pathlib import Path

from backend.services.material_normalization import resolve_material_identity


def _grid(source: dict, page: int, caption: str) -> tuple[dict, dict]:
    tables = [t for t in source["tables"] if t["page"] == page and caption in (t["caption"] or "")]
    if len(tables) != 1:
        raise ValueError(f"Cannot uniquely locate {caption} on page {page}")
    table = tables[0]
    rows = defaultdict(dict)
    for cell in table["physical_cells"]:
        rows[cell["row_index"]][cell["column_index"]] = cell
    return table, rows


def _reading(cell: dict) -> tuple[float, float | None]:
    raw = cell["raw_text"].strip().replace("−", "-").replace(". ", ".")
    parts = raw.split("±")
    return float(parts[0]), float(parts[1]) if len(parts) == 2 else None


def _ingredient(
    source: dict,
    sample: str,
    material: str,
    unit: str,
    value: float,
    cell: dict,
    header: dict,
    table: dict,
) -> dict:
    # These exact definitions are given on p35 of the thesis and p2 of the silver study.
    definitions = {
        "IPDI": "isophorone diisocyanate",
        "PPG2000": "polypropylene glycol",
        "PTMEG2000": "poly(tetramethylene ether) glycol",
        "Et3N": "triethylamine",
        "DMBA": "2,2-bis(hydroxymethyl)butanoic acid",
        "DMPA": "dimethylolpropionic acid",
        "PTMG": "poly(tetramethylene ether) glycol",
        "BDO": "butane-1,4-diol",
    }
    identity = resolve_material_identity(definitions.get(material, material)).model_dump()
    return {
        **{
            k: identity[k]
            for k in (
                "identity_kind",
                "smiles",
                "pubchem_cid",
                "inchikey",
                "repeat_unit_smiles",
                "verification_source",
            )
        },
        "canonical_material_name": identity["canonical_name"],
        "identity_definition_page": 35 if source["summary"]["sha256"].startswith("c895") else 2,
        "source_sha256": source["summary"]["sha256"],
        "sample": sample,
        "material_name_raw": material,
        "source_value": value,
        "source_unit": unit,
        "raw_cell_text": cell["raw_text"],
        "pdf_page": table["page"],
        "table_id": table["table_id"],
        "cell_id": cell["cell_id"],
        "evidence_ids": [header["evidence_id"], cell["evidence_id"]],
        "basis": unit,
        "usable": True,
    }


def _outcome(
    source: dict,
    table: dict,
    sample: str,
    cell: dict,
    target: str,
    unit: str,
    recipe: dict,
    protocol: dict,
    protocol_page: int,
) -> dict:
    value, spread = _reading(cell)
    features, ingredient_evidence = recipe
    return {
        "observation_id": cell["evidence_id"],
        "source_sha256": source["summary"]["sha256"],
        "sample": sample,
        "target_code": target,
        "target_value": value,
        "target_unit": unit,
        "source_value": cell["raw_text"],
        "source_unit": unit,
        "relation": "=",
        "reported_plus_minus": spread,
        "feature_values": {**features, **protocol},
        "formulation_features": list(features),
        "feature_evidence": {
            "formulation": ingredient_evidence,
            "method_pdf_page": protocol_page,
        },
        "pdf_page": table["page"],
        "locator": (table["caption"] or "").splitlines()[0],
        "table_id": table["table_id"],
        "value_evidence_id": cell["evidence_id"],
        "row_index": cell["row_index"],
        "column_index": cell["column_index"],
        "eligible_exact": True,
        "eligibility_reason": "配方表与实测表按原文样品逐行关联",
    }


def _thesis(source: dict) -> tuple[list, list]:
    ingredients, outcomes = [], []
    properties = {
        "particle_size_nm": ("nm", {"dispersion_dilution_wt_pct": 0.1}, 39),
        "particle_size_pdi": ("1", {"dispersion_dilution_wt_pct": 0.1}, 39),
        "viscosity_mpas": ("mPa·s", {"viscometer_rotor": "NDJ-5S no.1", "rotor_speed_rpm": 60}, 39),
        "zeta_potential_mv": ("mV", {"dispersion_dilution_wt_pct": 0.1}, 39),
        "elongation_pct": ("%", {"test_rate_mm_min": 50}, 40),
        "tensile_strength_mpa": ("MPa", {"test_rate_mm_min": 50}, 40),
        "water_contact_angle_deg": ("deg", {"probe_liquid": "water"}, 40),
        "water_absorption_pct": ("%", {"immersion_time_h": 24, "immersion_temperature_c": 25}, 40),
    }
    for additive, recipe_page, pages in (
        ("PHED", 38, (47, 60, 62)),
        ("MADP", 68, (72, 85, 86)),
    ):
        chapter = 2 if additive == "PHED" else 3
        table, rows = _grid(source, recipe_page, f"表{chapter}-1 ")
        recipes = {}
        for index, row in rows.items():
            if index == 0:
                continue
            sample = row[0]["raw_text"]
            inputs = {}
            cites = []
            for column in range(1, 7):
                header = rows[0][column]
                match = re.fullmatch(r"(.+) \(g\)", header["raw_text"])
                if not match:
                    raise ValueError(f"Unexpected formulation header {header}")
                material = match[1]
                value = float(row[column]["raw_text"])
                ingredient = _ingredient(
                    source, sample, material, "g", value, row[column], header, table
                )
                ingredient["series"] = additive
                ingredients.append(ingredient)
                inputs[f"{material.lower()}_mass_g"] = value
                cites.extend(ingredient["evidence_ids"])
            # The two chapters use different addition stages.
            inputs["modifier_addition_stage"] = (
                "prepolymerization" if additive == "PHED" else "after emulsification"
            )
            recipes[sample] = (
                inputs,
                {
                    "pdf_pages": [recipe_page, recipe_page - (2 if chapter == 2 else 1)],
                    "ingredient_evidence_ids": cites,
                },
            )
        targets = ["particle_size_nm", "particle_size_pdi", "viscosity_mpas", "zeta_potential_mv"]
        if chapter == 3:
            targets[2], targets[3] = targets[3], targets[2]
        for page, number, columns in zip(
            pages,
            [2, 6, 7],
            [
                targets,
                ["elongation_pct", "tensile_strength_mpa"],
                ["water_contact_angle_deg", "water_absorption_pct"],
            ],
            strict=True,
        ):
            table, rows = _grid(source, page, f"表{chapter}-{number} ")
            for sample_cells in rows.values():
                sample = sample_cells.get(0, {}).get("raw_text")
                if sample not in recipes:
                    continue
                for column, target in enumerate(columns, 1):
                    unit, method, method_page = properties[target]
                    result = _outcome(
                        source,
                        table,
                        sample,
                        sample_cells[column],
                        target,
                        unit,
                        recipes[sample],
                        method,
                        method_page,
                    )
                    result["series"] = additive
                    if chapter == 3:
                        result["feature_evidence"]["method_cross_reference_pdf_page"] = 68
                    if sample == "WPU":
                        # Identical listed main feeds, different readings, unknown batch identity.
                        result["eligible_exact"] = False
                        result["eligibility_reason"] = (
                            "两章 WPU 对照列出相同主料，读数不同，批次及差异来源待核对"
                        )
                    if page == 60:
                        result["source_note"] = (
                            "中文表题误写 MADP。按表内 PHED 行名、图 2-18 和第 61 页正文定位。"
                        )
                    outcomes.append(result)
    return ingredients, outcomes


def _silver(source: dict) -> tuple[list, list]:
    ingredients, outcomes, recipes = [], [], {}
    table, rows = _grid(source, 3, "Table 1")
    names = ["PTMG", "IPDI", "DMPA", "BDO", "SBL", "Ag+"]
    if rows[0][2]["raw_text"].replace(" ", "") != "Molarratio(PTMG:IPDI:DMPA:BDO:SBL:Ag+)":
        raise ValueError("Silver series molar ratio header has changed")
    for index, row in rows.items():
        if index == 0:
            continue
        sample = row[0]["raw_text"]
        values = [float(v) for v in row[2]["raw_text"].split(":")]
        features = {}
        for material, value in zip(names, values, strict=True):
            ingredients.append(
                _ingredient(
                    source, sample, material, "mole ratio", value, row[2], rows[0][2], table
                )
            )
            features[f"{material.lower().replace('+', '_ion')}_mole_ratio"] = value
        recipes[sample] = (
            features,
            {
                "pdf_page": 3,
                "evidence_ids": [
                    row[0]["evidence_id"],
                    row[2]["evidence_id"],
                    rows[0][2]["evidence_id"],
                ],
            },
        )
    table, rows = _grid(source, 5, "Table 2")
    for row in rows.values():
        sample = row.get(0, {}).get("raw_text")
        if sample not in recipes or row[1]["raw_text"] == "Coagulated":
            continue
        for column, target, unit, protocol in [
            (1, "ph", "1", {}),
            (
                3,
                "particle_size_nm",
                "nm",
                {"test_temperature_c": 25, "particle_size_method": "DLS"},
            ),
        ]:
            outcomes.append(
                _outcome(
                    source,
                    table,
                    sample,
                    row[column],
                    target,
                    unit,
                    recipes[sample],
                    protocol,
                    4 if protocol else 5,
                )
            )
    return ingredients, outcomes


def reviewed_pua_recipe(source_dir: Path) -> list[dict]:
    """Transcribe the charge masses, preserving separate additions of the same material."""
    path = source_dir / "native/page_review.jsonl"
    with path.open(encoding="utf-8") as stream:
        tables = [
            page
            for line in stream
            if (page := json.loads(line)).get("category") == "formulation_table"
            and (page.get("visual_transcription") or {}).get("sample") == "PUA-4"
        ]
    if len(tables) != 1:
        raise ValueError("Expected one reviewed PUA-4 formulation table")
    page = tables[0]
    table = page["visual_transcription"]
    rows = []
    for pos, (stage, name, concentration, mass, solids) in enumerate(table["rows"], 1):
        if name is None:
            continue
        conflict = solids is not None and float(solids) > float(mass)
        rows.append(
            {
                "source_sha256": page["sha256"],
                "sample": table["sample"],
                "pdf_page": page["page"],
                "stage": stage,
                "ingredient_id": f"visual-pua4-p38-{pos}",
                "material_name_raw": name,
                "source_value": float(mass),
                "source_unit": "g",
                "basis": "投料质量",
                "raw_cell_text": mass,
                "usable": not conflict,
                "locator": f"{table['table']} 数据行 {pos}，质量/g",
                "source_concentration_pct": concentration,
                "source_solids_g": solids,
                "quality_issues": [table["review_note"]] if conflict else [],
            }
        )
    return rows


def build_additional(source_dir: Path) -> tuple[list, list]:
    ingredients, outcomes = [], []
    for digest, read_study in [
        ("c895bf8b78b109a996f7be49a59e0ffda2088e9d146b3d247b1ac6cc06807855", _thesis),
        ("78561cba149550ad549eb38f91def12b4f6578ff755b5a2e614a8fd0a2953606", _silver),
    ]:
        # Each table mapping is specific to one reviewed edition.
        path = source_dir / "native" / (digest + ".json")
        if not path.is_file():
            continue
        batch_ingredients, batch_outcomes = read_study(json.loads(path.read_text()))
        ingredients.extend(batch_ingredients)
        outcomes.extend(batch_outcomes)
    return ingredients, outcomes
