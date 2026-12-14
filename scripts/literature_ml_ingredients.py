"""Build the filterable ingredient ledger from the curated source adapters."""

import csv
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path


def _norm(value):
    if value is None:
        return ""
    return " ".join(unicodedata.normalize("NFKC", str(value)).split())


def _number(value):
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def _join(values):
    return " | ".join(dict.fromkeys(str(v) for v in values if v is not None and v != ""))


def _evidence_ids(value):
    if isinstance(value, str):
        if value.startswith("EVD-"):
            yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _evidence_ids(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _evidence_ids(v)


def _basis(row):
    value = _norm(row.get("value_basis") or row.get("basis"))
    unit = _norm(row.get("source_unit"))
    # Only interchange unit/basis words for absolute mass, volume, or molar ratios.
    groups = {
        "g": {"g", "mass"},
        "mL": {"mL", "volume"},
        "mole ratio": {"mole ratio", "molar", "molar ratio"},
        "mol %": {"mol %", "molar", "mol%"},
    }
    return unit if value in groups.get(unit, ()) else value


def align_published_ingredients(grid, published):
    """Reuse an identity or basis only for the same measured constituent of the same cell."""

    def key(row, evidence_id):
        return (
            row["source_sha256"],
            row["sample"],
            evidence_id,
            row.get("feature_name"),
            row.get("source_unit"),
            _number(row.get("amount", row.get("source_value"))),
        )

    index = defaultdict(list)
    for item in published:
        for evidence in item.get("quantity_evidence", []):
            if evidence.get("value_evidence_id"):
                index[key(item, evidence["value_evidence_id"])].append(item)
    for row in grid:
        if row.get("amount") is not None:
            row.setdefault("raw_cell_text", row.get("source_value"))
            row["source_value"] = row["amount"]
        if row.get("record_kind") == "formulation_parameter":
            row["identity_kind"] = "formulation_parameter"
        row.setdefault("basis", row.get("source_unit"))
        peers = index.get(key(row, row.get("value_evidence_id")), [])
        if len(peers) != 1:
            continue
        peer = peers[0]
        for field in (
            "cell_id",
            "canonical_material_name",
            "identity_kind",
            "smiles",
            "repeat_unit_smiles",
            "inchikey",
            "pubchem_cid",
            "verification_source",
            "grade",
            "identity_evidence",
            "value_basis",
        ):
            if peer.get(field) and not row.get(field):
                row[field] = peer[field]


def _compatible(a, b):
    # A CELL can contain six molar ratios or both a resin charge and its share.
    # Match each component and quantity independently. A shared paragraph is too broad.
    if a["layer"] == b["layer"]:
        return False
    raw_a, raw_b = (_norm(r.get("material_name_raw")) for r in (a, b))
    names_match = bool(raw_a) and raw_a == raw_b
    for field in ("inchikey", "canonical_material_name"):
        x, y = (_norm(r.get(field)) for r in (a, b))
        if x and y:
            if x != y:
                return False
            names_match = True
    if not names_match:
        return False
    for field in ("grade", "series", "stage", "step", "quantity_scope"):
        x, y = (_norm(r.get(field)) for r in (a, b))
        if x and y and x != y:
            return False
    return bool(_basis(a)) and _basis(a) == _basis(b)


def _groups(ingredients):
    result = []
    indexed = defaultdict(list)
    for row in ingredients:
        amount = _number(row.get("source_value"))
        cell = row.get("cell_id")
        key = (
            row["source_sha256"],
            _norm(row.get("sample")),
            cell,
            _norm(row.get("source_unit")),
            amount,
        )
        usable = row.get("usable_as_formulation_input", row.get("usable"))
        if all(key[:-1]) and amount is not None and usable is True:
            indexed[key].append(row)
        else:
            result.append([row])

    for bucket in indexed.values():
        neighbors = {
            i: {j for j, b in enumerate(bucket) if _compatible(a, b)} for i, a in enumerate(bucket)
        }
        consumed = set()
        for i, row in enumerate(bucket):
            if i in consumed:
                continue
            group = neighbors[i] | {i}
            # A shared constituent must have one unambiguous matching copy per layer.
            # If subrecords have competing matches, keep every observation separate.
            if all(neighbors[j] | {j} == group for j in group):
                result.append([bucket[j] for j in sorted(group)])
                consumed.update(group)
            else:
                result.append([row])
    return result


_THESIS_STAGES = {
    "PHED": {
        "预聚反应": (
            "PPG2000 PTMEG2000 IPDI PHED",
            36,
            ["EVD-9BAAECBE080EFEA3E419", "EVD-A2CBE8161CD6503687BC"],
        ),
        "扩链反应": ("DMBA", 36, ["EVD-F817D43726D087B1B41E"]),
        "中和反应": ("Et3N", 36, ["EVD-4B989587163B6FA85E00"]),
    },
    "MADP": {
        "预聚反应": (
            "PPG2000 PTMEG2000 IPDI",
            67,
            ["EVD-5A5448FF4AB6D01823D3", "EVD-B158357D2903387F9220"],
        ),
        "扩链反应": ("DMBA", 67, ["EVD-2AF12961B6A4242C5707"]),
        "中和反应": ("Et3N", 67, ["EVD-996EE7779E30AA0C2216"]),
        "乳化后加入": ("MADP", 68, ["EVD-47460A6FFA8240E926F9", "EVD-092C767219AE9A1B484C"]),
    },
}


def _stage(row):
    explicit = row.get("stage") or row.get("step")
    if explicit:
        return explicit, row.get("pdf_page"), []
    if row.get("quantity_scope") == "intermediate_charge":
        return row.get("value_basis"), row.get("pdf_page"), []
    if row.get("source_sha256", "").startswith("c895bf8b"):
        for name, (materials, page, evidence) in _THESIS_STAGES.get(row.get("series"), {}).items():
            if row.get("material_name_raw") in materials.split():
                return name, page, evidence
    return "", None, []


def _ledger_row(group, doc):
    records = sorted(group, key=lambda r: (r["layer"] != "released", r["layer"]))

    def values(field):
        return _join(r.get(field) for r in records)

    def flat(field):
        return _join(v for r in records for v in (r.get(field) or []))

    first = records[0]
    raw_value = first.get("source_value")
    has_value = _number(raw_value) is not None
    unit = values("source_unit")
    usable = any(r.get("usable_as_formulation_input", r.get("usable")) is True for r in records)
    if not has_value:
        status = "用量缺失或非精确数值"
    elif not unit:
        status = "用量单位待核实"
    elif not usable:
        status = "样品用量待核实"
    elif _number(raw_value) == 0:
        status = "原文零用量"
    else:
        status = "样品用量已核实"

    # Expose structure strings only with the registry verification attached.
    verified = [r for r in records if r.get("verification_source")]
    quantity_evidence = [ev for r in records for ev in r.get("quantity_evidence", [])]
    source_ids = [r.get("entity_id") or r.get("ingredient_id") or r.get("cell_id") for r in records]
    stages = [_stage(r) for r in records]
    evidence = sorted(set(_evidence_ids(records)))
    trace_keys = [
        {
            k: r[k]
            for k in (
                "layer",
                "entity_id",
                "ingredient_id",
                "cell_id",
                "sample",
                "material_name_raw",
                "source_unit",
                "source_value",
            )
            if k in r
        }
        for r in records
    ]
    encoded = json.dumps(trace_keys, ensure_ascii=False, sort_keys=True)
    row = {
        "清单ID": "ING-"
        + hashlib.sha256((first["source_sha256"] + encoded).encode()).hexdigest()[:18],
        "文献ID": doc["document_id"],
        "文献标题": doc["title"],
        "样品": values("sample"),
        "样品ID": values("sample_id"),
        "系列": values("series"),
        "阶段或工序": _join(name for name, _, _ in stages),
        "工序依据页": _join(page for _, page, _ in stages),
        "工序原文证据ID": _join(ev for _, _, refs in stages for ev in refs),
        "原料原文": values("material_name_raw"),
        "规范材料名": values("canonical_material_name"),
        "牌号或规格": values("grade"),
        "身份类型": values("identity_kind"),
        "原始用量": raw_value,
        "单位": unit,
        "用量基准": _join(r.get("value_basis") or r.get("basis") for r in records),
        "原发布用量基准": values("source_value_basis"),
        "用量范围": values("quantity_scope"),
        "对应模型特征": values("feature_name"),
        "用量状态": status,
        "可作配方输入": "是" if usable and has_value and unit else "否",
        "原表格文字": values("raw_cell_text"),
        "SMILES": _join(
            r.get("smiles") for r in verified if r.get("identity_kind") == "small_molecule"
        ),
        "重复单元SMILES": _join(r.get("repeat_unit_smiles") for r in verified),
        "PubChem CID": values("pubchem_cid"),
        "InChIKey": values("inchikey"),
        "结构核验来源": values("verification_source"),
        "身份定义页": _join(
            [
                *(r.get("identity_definition_page") for r in records),
                *(ev.get("pdf_page") for r in records for ev in r.get("identity_evidence", [])),
            ]
        ),
        "PDF页": _join(
            [*(r.get("pdf_page") for r in records), *(e.get("pdf_page") for e in quantity_evidence)]
        ),
        "表格或原文位置": _join(
            [*(r.get("locator") for r in records), *(e.get("locator") for e in quantity_evidence)]
        ),
        "表格ID": values("table_id"),
        "单元格ID": values("cell_id"),
        "证据ID": _join(evidence),
        "质量说明": flat("quality_issues"),
        "提取来源": values("layer"),
        "合并前记录数": len(records),
        "原记录ID": _join(source_ids),
        "SHA256": first["source_sha256"],
    }
    return row


def write_ingredients(out: Path, ingredients: list[dict], docs: dict) -> dict:
    """Write one auditable row per distinct source-supported ingredient quantity or mention."""
    materials = [r for r in ingredients if r.get("identity_kind") != "formulation_parameter"]
    groups = _groups(materials)
    rows = [_ledger_row(group, docs[group[0]["source_sha256"]]) for group in groups]
    if not rows:
        raise ValueError("No source ingredient records are available")
    if len({r["清单ID"] for r in rows}) != len(rows):
        raise ValueError("Ingredient source IDs are ambiguous")
    rows.sort(key=lambda r: (r["文献ID"], r["系列"], r["样品"], r["原料原文"], r["清单ID"]))
    with (out / "配方原料.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {
        "source_records": len(ingredients),
        "non_material_parameters_excluded": len(ingredients) - len(materials),
        "rows": len(rows),
        "source_copies_merged": len(materials) - len(rows),
        "by_quantity_status": dict(Counter(r["用量状态"] for r in rows)),
        "usable_rows": sum(r["可作配方输入"] == "是" for r in rows),
        "supplemental_evidence_ids": sorted({ev for r in materials for ev in _stage(r)[2]}),
    }
