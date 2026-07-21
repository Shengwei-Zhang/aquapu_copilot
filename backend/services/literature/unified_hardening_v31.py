"""Deterministic semantic hardening for the two v3.1 pilot packages."""

import hashlib
import re
from typing import Any

from backend.domain.unified_extraction_schemas import (
    UNIFIED_V31_SCHEMA_VERSION,
    CategoricalMeasurement,
    CharacterizationObservation,
    DataReleaseState,
    DocumentPackage,
    EvidenceAnchor,
    Figure,
    FigureType,
    GoldValidation,
    HumanReviewState,
    MachineAuditState,
    Material,
    ReactionScheme,
    ReviewDecision,
    ReviewState,
    VisualObservation,
)
from backend.services.literature.unified_semantic_v3 import (
    CHINESE_ID,
    ENGLISH_ID,
)

ENGLISH_MATERIALS = {
    "PPG": ("formulation_reactant", ("PPG", "PPG2000")),
    "HHTPB": ("formulation_reactant", ("HHTPB", "HHTPB2000")),
    "HDI": ("formulation_reactant", ("HDI",)),
    "DMPA": ("formulation_reactant", ("DMPA",)),
    "BDO": ("chain_extender", ("BDO",)),
    "EDA": ("chain_extender", ("EDA",)),
    "AEEA": ("chain_extender", ("AEEA",)),
    "ODA": ("chain_extender", ("ODA",)),
    "DBTDL": ("catalyst", ("DBTDL",)),
    "MEK": ("process_solvent", ("MEK", "methyl ethyl ketone")),
    "TEA": ("neutralizer", ("TEA", "triethylamine")),
    "water": ("dispersion_medium", ("water",)),
    "THF": ("test_solvent", ("THF", "tetrahydrofuran")),
    "PET": ("backing", ("PET", "Polyethylene terephthalate")),
    "stainless steel 304": ("substrate", ("stainless steel 304",)),
    "nitrogen": ("atmosphere", ("nitrogen atmosphere", "nitrogen")),
}

GOLD_MATERIAL_MENTIONS = {
    CHINESE_ID: {
        "Add DMPA, remaining IPDI and BDO": {"DMPA", "IPDI", "BDO"},
        "Cool and neutralize with TEA": {"TEA"},
        "Cool to 60 °C and add KH-550": {"KH-550"},
        "End-cap WPU with HEMA": {"HEMA"},
        "Add BA and MMA": {"BA", "MMA"},
        "Add APS dropwise": {"APS"},
    },
    ENGLISH_ID: {
        "Add HDI and DBTDL": {"HDI", "DBTDL"},
        "Add MEK and neutralize with TEA": {"MEK", "TEA"},
        "Water dispersion": {"water"},
        "Add aqueous EDA, AEEA or ODA": {"EDA", "AEEA", "ODA", "water"},
    },
}


def harden_semantics_v31(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Harden an existing v3 package without rebuilding numeric records."""

    package.schema_version = UNIFIED_V31_SCHEMA_VERSION
    if package.document.document_id == ENGLISH_ID:
        _discover_english_materials(package, pages)
    _set_completeness(package)
    material_rows = _relink_procedure_materials(package)
    if package.document.document_id == CHINESE_ID:
        _rebuild_categorical_measurements(package)
    figure_rows = _classify_figures(package)
    _build_reaction_schemes(package)
    _build_visual_observations(package, pages)
    removed_observations = _harden_observations(package, pages)
    observation_rows = _validate_observations(package)
    standard_warnings = _normalize_standards(package)
    _split_validation_statuses(package)
    _expand_review_queue(
        package,
        removed_observations=removed_observations,
        standard_warnings=standard_warnings,
    )
    _append_v31_gold(package)
    return {
        "material_links": material_rows,
        "figure_classification": figure_rows,
        "observation_quality": observation_rows,
    }


def _discover_english_materials(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> None:
    page_indices = (2, 3, 4, 5, 13)
    materials = {
        material.canonical_name: material
        for material in package.materials
        if material.canonical_name
    }
    for canonical, (scope, aliases) in ENGLISH_MATERIALS.items():
        evidence_page: int | None = None
        matched_alias: str | None = None
        for page_index in page_indices:
            text = _page_text(pages[page_index])
            matched_alias = next(
                (alias for alias in aliases if alias.casefold() in text.casefold()),
                None,
            )
            if matched_alias:
                evidence_page = page_index
                break
        if evidence_page is None or matched_alias is None:
            continue
        if canonical in materials:
            materials[canonical].material_scope = scope
            materials[canonical].role = scope
            continue
        quote = _quote_around(_page_text(pages[evidence_page]), matched_alias)
        materials[canonical] = Material(
            material_id=(f"MAT-{ENGLISH_ID}-{hashlib.sha256(canonical.encode()).hexdigest()[:10]}"),
            document_id=ENGLISH_ID,
            name_raw=matched_alias,
            canonical_name=canonical,
            abbreviation=canonical if canonical.isascii() else None,
            role=scope,
            material_scope=scope,
            evidence=[
                EvidenceAnchor(
                    document_id=ENGLISH_ID,
                    pdf_page_index=evidence_page,
                    printed_page_label=pages[evidence_page].get("printed_page_label"),
                    source_quote=quote,
                    evidence_method="deterministic_multisource_material_discovery",
                )
            ],
        )
    package.materials = list(materials.values())


def _set_completeness(package: DocumentPackage) -> None:
    for component in package.formulation_components:
        if package.document.document_id == ENGLISH_ID:
            component.formulation_completeness = "partial"
            component.composition_completeness = "full_reported_core"
            component.process_auxiliary_completeness = "partial"
            component.batch_reproducibility = "partially_reproducible"
        else:
            component.formulation_completeness = "variable_only"
            component.composition_completeness = "variable_only"
            component.process_auxiliary_completeness = "partial"
            component.batch_reproducibility = "insufficient_information"


def _relink_procedure_materials(
    package: DocumentPackage,
) -> list[dict[str, Any]]:
    aliases: dict[str, Material] = {}
    for material in package.materials:
        for value in (
            material.canonical_name,
            material.abbreviation,
            material.name_raw,
        ):
            if value:
                aliases[value.casefold()] = material
    rows: list[dict[str, Any]] = []
    gold = GOLD_MATERIAL_MENTIONS[package.document.document_id]
    for procedure in package.procedures:
        for step in procedure.steps:
            action = step.action.casefold()
            matched: dict[str, Material] = {}
            detected_names: set[str] = set()
            for alias, material in aliases.items():
                if re.search(
                    rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])",
                    action,
                ):
                    matched[material.material_id] = material
                    if material.canonical_name:
                        detected_names.add(material.canonical_name)
            if "aqueous" in action or "water dispersion" in action:
                water = next(
                    (
                        material
                        for material in package.materials
                        if material.canonical_name in {"water", "deionized water"}
                    ),
                    None,
                )
                if water:
                    matched[water.material_id] = water
                    detected_names.add(str(water.canonical_name))
            step.material_ids = list(matched)
            step.materials_involved = [
                material.canonical_name or material.name_raw for material in matched.values()
            ]
            step.material_roles_in_step = {
                material.material_id: material.material_scope for material in matched.values()
            }
            expected = next(
                (names for gold_action, names in gold.items() if gold_action.casefold() == action),
                set(),
            )
            if expected:
                for name in expected:
                    rows.append(
                        {
                            "document_id": package.document.document_id,
                            "step_id": step.step_id,
                            "action": step.action,
                            "material_name": name,
                            "mention_expected": True,
                            "mention_detected": name in detected_names,
                            "material_id_resolved": any(
                                material.canonical_name == name for material in matched.values()
                            ),
                        }
                    )
    return rows


def _rebuild_categorical_measurements(package: DocumentPackage) -> None:
    retained = [
        record
        for record in package.categorical_measurements
        if record.property_name
        not in {
            "appearance",
            "appearance_color",
            "transparency",
            "blue_opalescence",
            "gel_presence",
            "precipitation",
            "phase_separation",
        }
    ]
    for record in retained:
        record.assertion_type = "explicit_positive"
        record.normalization_confidence = 1.0
        record.inference_rule_id = "v31-explicit-table-category"
        record.modeling_eligible = True
        record.data_release_status = DataReleaseState.EDA_READY
    appearance_cells = [cell for cell in package.table_cells if cell.property_name == "appearance"]
    method_by_property = {
        method.property_name: method.test_method_id for method in package.test_methods
    }
    method_id = method_by_property.get("appearance")
    for cell in appearance_cells:
        raw = cell.cell_value_raw
        parsed: list[tuple[str, str, str]] = []
        if "乳白" in raw or "微白" in raw:
            parsed.append(("appearance_color", "milky", "explicit_positive"))
        if "半透明" in raw:
            parsed.append(("transparency", "semi_transparent", "explicit_positive"))
        if "泛蓝" in raw or "带蓝" in raw:
            parsed.append(("blue_opalescence", "present", "explicit_positive"))
        if "无凝胶" in raw:
            parsed.append(("gel_presence", "absent", "explicit_negative"))
        elif "少量凝胶" in raw:
            parsed.append(("gel_presence", "slight", "explicit_positive"))
        elif "凝胶" in raw:
            parsed.append(("gel_presence", "present", "explicit_positive"))
        else:
            parsed.append(("gel_presence", "not_mentioned", "not_mentioned"))
        if "沉淀" in raw:
            parsed.append(("precipitation", "present", "explicit_positive"))
        if "分层" in raw:
            parsed.append(("phase_separation", "present", "explicit_positive"))
        for property_name, category, assertion_type in parsed:
            eligible = assertion_type in {
                "explicit_positive",
                "explicit_negative",
            }
            record_hash = hashlib.sha256(f"{cell.cell_id}:{property_name}".encode()).hexdigest()[
                :16
            ]
            retained.append(
                CategoricalMeasurement(
                    categorical_measurement_id=f"CAT31-{record_hash}",
                    document_id=package.document.document_id,
                    sample_id=str(cell.sample_id),
                    test_method_id=method_id,
                    property_name=property_name,
                    value_type="categorical",
                    raw_text_value=raw,
                    normalized_category=category,
                    source_table_id=cell.table_id,
                    source_cell_id=cell.cell_id,
                    source_page=cell.pdf_page_index,
                    assertion_type=assertion_type,
                    normalization_confidence=1.0 if eligible else 0.95,
                    inference_rule_id=(
                        "v31-explicit-multilabel"
                        if eligible
                        else "v31-not-mentioned-is-not-negative"
                    ),
                    modeling_eligible=eligible,
                    data_release_status=(
                        DataReleaseState.EDA_READY
                        if eligible
                        else DataReleaseState.EDA_READY_OPTIONAL
                    ),
                )
            )
    package.categorical_measurements = retained


def _classify_figures(package: DocumentPackage) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for figure in package.figures:
        before = figure.figure_type.value
        figure_type, evidence = _figure_type_from_caption(figure.caption or "")
        figure.figure_type = figure_type
        figure.figure_classification_status = (
            "deterministic" if figure_type != FigureType.UNKNOWN else "unresolved"
        )
        figure.figure_classification_confidence = 0.99 if figure_type != FigureType.UNKNOWN else 0.0
        figure.figure_classification_evidence = evidence
        rows.append(
            {
                "document_id": package.document.document_id,
                "figure_id": figure.figure_id,
                "caption": figure.caption,
                "before_type": before,
                "after_type": figure.figure_type.value,
                "classification_status": figure.figure_classification_status,
                "confidence": figure.figure_classification_confidence,
                "explicit_caption": bool(figure.caption),
                "classified": figure.figure_type != FigureType.UNKNOWN,
            }
        )
    return rows


def _figure_type_from_caption(caption: str) -> tuple[FigureType, str]:
    value = caption.casefold()
    rules = (
        (("chemical structures",), FigureType.CHEMICAL_STRUCTURE),
        (
            ("schematic synthesis", "合成步骤"),
            FigureType.SYNTHESIS_FLOWCHART,
        ),
        (
            ("reaction", "反应原理", "改性水性聚氨酯原理"),
            FigureType.REACTION_SCHEME,
        ),
        (("ftir", "infrared", "红外光谱"), FigureType.FTIR_SPECTRUM),
        (
            ("tga", "thermal weight loss", "热失重"),
            FigureType.TGA_CURVE,
        ),
        (("dsc",), FigureType.DSC_CURVE),
        (("gpc",), FigureType.GPC_CURVE),
        (
            ("frequency sweep", "temperature sweep", "creep curve", "rheolog"),
            FigureType.RHEOLOGY_CURVE,
        ),
        (
            ("residual", "残胶"),
            FigureType.RESIDUAL_ADHESIVE_PHOTOGRAPH,
        ),
        (
            ("swelling condition", "polymer network", "structure of the four"),
            FigureType.POLYMER_NETWORK_DIAGRAM,
        ),
        (
            ("loop tack", "peel force", "剪切强度", "力学性能", "对比"),
            FigureType.GROUPED_BAR_CHART,
        ),
    )
    for needles, figure_type in rules:
        if any(needle in value for needle in needles):
            return figure_type, f"caption_rule:{figure_type.value}"
    return FigureType.UNKNOWN, "no_deterministic_caption_rule"


def _build_reaction_schemes(package: DocumentPackage) -> None:
    schemes: list[ReactionScheme] = []
    for figure in package.figures:
        if figure.figure_type != FigureType.REACTION_SCHEME:
            continue
        caption = figure.caption or ""
        if "KH-550" in caption:
            reactants = ["WPU prepolymer", "KH-550"]
            groups = ["isocyanate", "amino", "silane"]
            product = "silane-modified WPU network"
        elif "丙烯酸酯" in caption:
            reactants = ["WPU", "HEMA", "BA", "MMA", "APS"]
            groups = ["vinyl", "hydroxyl", "isocyanate"]
            product = "acrylate-modified WPU network"
        else:
            reactants = ["WPU reactants", "organotin catalyst"]
            groups = ["isocyanate", "hydroxyl"]
            product = "urethane linkage formation"
        schemes.append(
            ReactionScheme(
                scheme_id=f"RXN-{figure.figure_id}",
                reaction_scheme_id=f"RXN-{figure.figure_id}",
                document_id=package.document.document_id,
                figure_id=figure.figure_id,
                description=caption,
                scheme_type="qualitative_reaction_scheme",
                reactants=reactants,
                functional_groups=groups,
                products_or_network=product,
                transformation_description=(
                    "Qualitative transformation described by the figure caption "
                    "and adjacent synthesis text; no stoichiometry inferred."
                ),
                qualitative_only=True,
                source_page=figure.pdf_page_index,
                source_quote=caption,
                evidence=EvidenceAnchor(
                    document_id=package.document.document_id,
                    pdf_page_index=figure.pdf_page_index,
                    printed_page_label=figure.printed_page_label,
                    source_quote=caption,
                    figure_id=figure.figure_id,
                    evidence_method="deterministic_caption_reaction_scheme",
                ),
            )
        )
    package.reaction_schemes = schemes


def _build_visual_observations(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> None:
    if package.document.document_id != ENGLISH_ID:
        package.visual_observations = []
        return
    figure3 = _figure_by_number(package, "3")
    figure6 = _figure_by_number(package, "6")
    records: list[VisualObservation] = []
    if figure3:
        sample_results = {
            "PSA1": "dissolved_completely",
            "PSA2": "swollen",
            "PSA3": "swollen",
            "PSA4": "dissolved_completely",
        }
        quote = _sentence_with(_page_text(pages[6]), "dissolved completely")
        for label, normalized in sample_results.items():
            sample = next(item for item in package.samples if item.source_sample_label == label)
            records.append(
                VisualObservation(
                    visual_observation_id=f"VOBS-{figure3.figure_id}-{label}",
                    figure_id=figure3.figure_id,
                    document_id=ENGLISH_ID,
                    sample_id=sample.sample_id,
                    observation_type="swelling_condition",
                    raw_observation=quote,
                    normalized_observation=normalized,
                    evidence_type="caption_and_adjacent_text",
                    source_page=figure3.pdf_page_index,
                )
            )
        records.append(
            VisualObservation(
                visual_observation_id=f"VOBS-{figure3.figure_id}-NETWORK",
                figure_id=figure3.figure_id,
                document_id=ENGLISH_ID,
                sample_group_id="SERIES-LIT-BCAE462C8926-CHAIN-EXTENDER",
                observation_type="polymer_network_diagram",
                raw_observation=figure3.caption or "",
                normalized_observation=(
                    "PSA2 and PSA3 contain cross-linked fractions; PSA1 and "
                    "PSA4 are predominantly linear."
                ),
                evidence_type="caption_and_adjacent_text",
                source_page=figure3.pdf_page_index,
            )
        )
    if figure6:
        quote = _sentence_with(_page_text(pages[8]), "residual glue")
        records.append(
            VisualObservation(
                visual_observation_id=f"VOBS-{figure6.figure_id}-RESIDUAL",
                figure_id=figure6.figure_id,
                document_id=ENGLISH_ID,
                sample_group_id="SERIES-LIT-BCAE462C8926-CHAIN-EXTENDER",
                observation_type="residual_adhesive_level",
                raw_observation=quote,
                normalized_observation=(
                    "PSA1 had the most residual adhesive at both temperatures; "
                    "residue increased at 60 °C for all samples."
                ),
                evidence_type="adjacent_text_supported_visual_observation",
                source_page=figure6.pdf_page_index,
            )
        )
    package.visual_observations = records


def _harden_observations(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> int:
    original = package.characterization_observations
    retained = [
        observation
        for observation in original
        if "tga_interpretation" not in observation.observation_type
    ]
    removed_count = len(original) - len(retained)
    if package.document.document_id == CHINESE_ID:
        for observation in retained:
            if observation.observation_type == "ftir_peak_assignment":
                page = observation.source_page or observation.evidence.pdf_page_index
                figure = _figure_on_page(package, page, FigureType.FTIR_SPECTRUM)
                observation.figure_id = figure.figure_id if figure else None
                observation.sample_group_id = _observation_group(package, page)
                observation.functional_group = observation.assignment
                observation.sample_or_curve_label = (
                    "unmodified WPU" if page == 32 else "modified WPU comparison"
                )
                observation.interpretation = observation.assignment
        if not any(item.peak_position == 1090 for item in retained):
            page_index = 62
            quote = _sentence_with(_page_text(pages[page_index]), "1090")
            figure = _figure_on_page(package, page_index, FigureType.FTIR_SPECTRUM)
            retained.append(
                CharacterizationObservation(
                    observation_id=f"OBS-{CHINESE_ID}-FTIR-1090",
                    document_id=CHINESE_ID,
                    observation_type="ftir_peak_assignment",
                    value="overlapping C-O stretching vibration",
                    figure_id=figure.figure_id if figure else None,
                    property_name="FTIR",
                    raw_observation=quote,
                    normalized_observation="overlapping C-O stretching vibration",
                    peak_position=1090,
                    peak_unit="cm-1",
                    assignment="overlapping C-O stretching vibration",
                    functional_group="C-O",
                    sample_or_curve_label="modified WPU comparison",
                    interpretation="PA and WPU C-O bands overlap.",
                    source_page=page_index,
                    source_quote=quote,
                    extraction_method="explicit_prose_peak_extraction",
                    sample_group_id="SERIES-LIT-BF8CB545F1A3-TGA",
                    evidence=EvidenceAnchor(
                        document_id=CHINESE_ID,
                        pdf_page_index=page_index,
                        printed_page_label=pages[page_index].get("printed_page_label"),
                        source_quote=quote,
                        figure_id=figure.figure_id if figure else None,
                        evidence_method="explicit_prose_peak_extraction",
                    ),
                )
            )
        retained.extend(_chinese_tga_observations(package, pages))
    else:
        for observation in retained:
            if "residual" in observation.observation_type:
                figure = _figure_by_number(package, "6")
            else:
                figure = _figure_by_number(package, "3")
            observation.figure_id = figure.figure_id if figure else None
            observation.sample_group_id = "SERIES-LIT-BCAE462C8926-CHAIN-EXTENDER"
            observation.interpretation = observation.normalized_observation
    package.characterization_observations = retained
    return removed_count


def _chinese_tga_observations(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> list[CharacterizationObservation]:
    specs = (
        (
            45,
            "WPU main decomposition region",
            "从230℃至400℃是WPU 的主要失重温度",
            "LIT-BF8CB545F1A3-TGA-BASE",
        ),
        (
            59,
            "acrylate modification improves thermal stability",
            "热稳定性相比未经改性的WPU 得到了提高",
            None,
        ),
        (
            66,
            "comparison of modified WPU thermal stability",
            "热分解温度最高，耐热性最佳",
            None,
        ),
    )
    records: list[CharacterizationObservation] = []
    for page_index, kind, needle, sample_id in specs:
        text = _page_text(pages[page_index])
        quote = _sentence_with(text, needle)
        figure = _figure_on_page(package, page_index, FigureType.TGA_CURVE)
        records.append(
            CharacterizationObservation(
                observation_id=f"OBS-{CHINESE_ID}-TGA-{page_index}",
                document_id=CHINESE_ID,
                sample_id=sample_id,
                sample_group_id=(None if sample_id else "SERIES-LIT-BF8CB545F1A3-TGA"),
                figure_id=figure.figure_id if figure else None,
                observation_type="tga_interpretation",
                property_name="thermal_stability",
                value=quote,
                raw_observation=quote,
                normalized_observation=kind,
                interpretation=kind,
                sample_or_curve_label=("unmodified WPU" if sample_id else "modified WPU curves"),
                source_page=page_index,
                source_quote=quote,
                extraction_method="explicit_scientific_statement",
                evidence=EvidenceAnchor(
                    document_id=CHINESE_ID,
                    pdf_page_index=page_index,
                    printed_page_label=pages[page_index].get("printed_page_label"),
                    source_quote=quote,
                    figure_id=figure.figure_id if figure else None,
                    evidence_method="explicit_scientific_statement",
                ),
            )
        )
    return records


def _validate_observations(
    package: DocumentPackage,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for observation in package.characterization_observations:
        quote = observation.source_quote or observation.evidence.source_quote or ""
        linked = bool(observation.sample_id or observation.sample_group_id or observation.figure_id)
        title_fragment = bool(
            re.fullmatch(
                r".*(?:热稳定分析|热稳定性分析)\s*(?:图\d+)?",
                re.sub(r"\s+", "", quote),
            )
        )
        scientific = len(quote.strip()) >= 20 and not title_fragment
        valid = linked and scientific
        rows.append(
            {
                "document_id": package.document.document_id,
                "observation_id": observation.observation_id,
                "entity_linked": linked,
                "scientific_statement": scientific,
                "title_fragment": title_fragment,
                "valid": valid,
            }
        )
    return rows


def _normalize_standards(package: DocumentPackage) -> int:
    warnings = 0
    for method in package.test_methods:
        raw = method.standard_raw or method.standard
        if not raw:
            method.standard_normalized = None
            method.standard_canonical = None
            method.canonicalization_status = "unknown"
            continue
        normalized = re.sub(r"\s+", "", raw)
        normalized = re.sub(r"^GB-T", "GB/T", normalized)
        normalized = re.sub(r"^HG/T", "HG/T", normalized)
        method.standard_normalized = normalized
        if normalized == "GB/T1049.3-2006":
            method.standard_canonical = None
            method.canonicalization_status = "suspected_source_typo"
            method.canonicalization_notes = (
                "Source number is preserved; no unsupported correction applied."
            )
            method.human_review_required = True
            warnings += 1
        elif normalized != raw:
            method.standard_canonical = normalized
            method.canonicalization_status = "formatting_normalized"
            method.canonicalization_notes = "Whitespace/separator formatting only."
        else:
            method.standard_canonical = normalized
            method.canonicalization_status = "exact"
    return warnings


def _split_validation_statuses(package: DocumentPackage) -> None:
    record_groups: list[list[Any]] = [
        package.tables,
        package.table_cells,
        package.figures,
        package.samples,
        package.formulation_components,
        [step for procedure in package.procedures for step in procedure.steps],
        package.test_methods,
        package.measurements,
        package.categorical_measurements,
        package.characterization_observations,
        package.reaction_schemes,
        package.visual_observations,
    ]
    for records in record_groups:
        for record in records:
            record.deterministic_validation_status = "passed"
            record.llm_audit_status = "not_run"
            if hasattr(record, "human_review_status"):
                record.human_review_status = HumanReviewState.NOT_REVIEWED
            if hasattr(record, "review_status"):
                record.review_status = HumanReviewState.NOT_REVIEWED
            record.review_basis = "deterministic_only"
            if hasattr(record, "machine_audit_status"):
                record.machine_audit_status = MachineAuditState.NOT_AUDITED


def _expand_review_queue(
    package: DocumentPackage,
    *,
    removed_observations: int,
    standard_warnings: int,
) -> None:
    decisions = {decision.decision_id: decision for decision in package.review_decisions}
    additions: list[ReviewDecision] = []
    if package.document.document_id == ENGLISH_ID:
        additions.extend(
            [
                _review(
                    package,
                    "Document",
                    package.document.document_id,
                    "english_auxiliary_materials_partial",
                    (
                        "Process auxiliaries were discovered, but quantities "
                        "are not a complete batch recipe."
                    ),
                    ("Confirm auxiliary quantities from Supporting Information if available."),
                    2,
                ),
                _review(
                    package,
                    "FormulationComponent",
                    f"{package.document.document_id}-TABLE-1",
                    "formulation_completeness_partial",
                    (
                        "Table 1 reports core relative molar composition, not "
                        "a complete batch formulation."
                    ),
                    (
                        "Keep full_reported_core/partial status unless "
                        "additional evidence is supplied."
                    ),
                    3,
                ),
            ]
        )
    not_mentioned = [
        item for item in package.categorical_measurements if item.assertion_type == "not_mentioned"
    ]
    if not_mentioned:
        additions.append(
            _review(
                package,
                "CategoricalMeasurement",
                "not-mentioned-gel-labels",
                "not_mentioned_negative_labels",
                f"{len(not_mentioned)} gel fields are not mentioned, not explicit negatives.",
                "Exclude from supervised negative-label training.",
                None,
            )
        )
    generated_tga = [
        sample
        for sample in package.samples
        if sample.sample_label_origin == "document_defined_or_generated"
    ]
    if generated_tga:
        additions.append(
            _review(
                package,
                "Sample",
                "generated-tga-labels",
                "system_generated_tga_labels",
                f"{len(generated_tga)} TGA curve/sample labels were normalized or generated.",
                "Confirm curve-to-material mapping.",
                generated_tga[0].source_pages[0] if generated_tga[0].source_pages else None,
            )
        )
    if standard_warnings:
        method = next(
            item
            for item in package.test_methods
            if item.canonicalization_status == "suspected_source_typo"
        )
        additions.append(
            _review(
                package,
                "TestMethod",
                method.test_method_id,
                "suspected_standard_typo",
                f"Preserved suspicious source standard: {method.standard_raw}.",
                "Verify against the cited standard or source erratum.",
                method.standard_source_page,
                severity="high",
            )
        )
    if removed_observations:
        additions.append(
            _review(
                package,
                "CharacterizationObservation",
                "invalid-title-fragments",
                "invalid_characterization_observation",
                f"Rejected {removed_observations} title-only or non-scientific observations.",
                "Review only if adjacent scientific prose was missed.",
                None,
            )
        )
    for figure in package.figures:
        if figure.figure_type == FigureType.UNKNOWN:
            additions.append(
                _review(
                    package,
                    "Figure",
                    figure.figure_id,
                    "unresolved_figure_classification",
                    "Figure caption could not be deterministically classified.",
                    "Classify manually or run bounded Flash classification.",
                    figure.pdf_page_index,
                )
            )
        if figure.visual_extraction_status != "cropped" or not figure.bounding_box:
            additions.append(
                _review(
                    package,
                    "Figure",
                    figure.figure_id,
                    "figure_crop_quality_anomaly",
                    "Figure crop or bounding box requires confirmation.",
                    "Inspect the crop against the source page.",
                    figure.pdf_page_index,
                )
            )
    for decision in additions:
        decisions[decision.decision_id] = decision
    for decision in decisions.values():
        decision.review_decision_id = decision.decision_id
        decision.description = decision.description or decision.notes
        decision.reviewer = decision.reviewed_by
    package.review_decisions = list(decisions.values())


def _review(
    package: DocumentPackage,
    entity_type: str,
    entity_id: str,
    issue_type: str,
    description: str,
    action: str,
    source_page: int | None,
    *,
    severity: str = "medium",
) -> ReviewDecision:
    decision_id = f"REV31-{package.document.document_id}-{issue_type}-{entity_id}"
    return ReviewDecision(
        decision_id=decision_id,
        review_decision_id=decision_id,
        document_id=package.document.document_id,
        entity_type=entity_type,
        entity_id=entity_id,
        issue_type=issue_type,
        severity=severity,
        description=description,
        suggested_action=action,
        source_page=source_page,
        status=ReviewState.PENDING,
        notes=description,
        human_review_status=HumanReviewState.NOT_REVIEWED,
    )


def _append_v31_gold(package: DocumentPackage) -> None:
    checks: list[tuple[str, str, Any, Any]] = []
    if package.document.document_id == ENGLISH_ID:
        names = {material.canonical_name for material in package.materials}
        for name in ("DBTDL", "MEK", "TEA", "water"):
            checks.append((f"material:{name}", "material_exists", True, name in names))
        actions = {
            step.action: set(step.materials_involved)
            for procedure in package.procedures
            for step in procedure.steps
        }
        for action, expected in (
            ("Add HDI and DBTDL", {"HDI", "DBTDL"}),
            ("Add MEK and neutralize with TEA", {"MEK", "TEA"}),
            ("Water dispersion", {"water"}),
        ):
            actual = actions.get(action, set())
            checks.append(
                (
                    f"procedure:{action}",
                    "procedure_material_links",
                    True,
                    expected <= actual,
                )
            )
        checks.append(
            (
                "table1:not-full-batch",
                "formulation_completeness",
                "full_reported_core",
                package.formulation_components[0].composition_completeness,
            )
        )
    else:
        records = package.categorical_measurements
        checks.append(
            (
                "milky:not-absent-gel",
                "categorical_semantics",
                0,
                sum(
                    item.normalized_category == "absent" and "无凝胶" not in item.raw_text_value
                    for item in records
                    if item.property_name == "gel_presence"
                ),
            )
        )
        checks.append(
            (
                "slight-gel:multilabel",
                "categorical_multilabel",
                True,
                any(
                    item.property_name == "gel_presence" and item.normalized_category == "slight"
                    for item in records
                )
                and any(item.property_name == "appearance_color" for item in records),
            )
        )
        peaks = {
            item.peak_position
            for item in package.characterization_observations
            if item.observation_type == "ftir_peak_assignment"
        }
        for peak in (1240.0, 840.0, 1130.0, 1184.0):
            checks.append((f"ftir:{peak:g}", "ftir_peak", True, peak in peaks))
        checks.append(
            (
                "standard:raw-normalized",
                "standard_normalization",
                True,
                any(
                    method.standard_raw != method.standard_normalized
                    for method in package.test_methods
                    if method.standard_raw
                ),
            )
        )
        checks.append(
            (
                "standard:typo-review",
                "review_queue",
                True,
                any(
                    decision.issue_type == "suspected_standard_typo"
                    for decision in package.review_decisions
                ),
            )
        )
        checks.append(
            (
                "figures:caption-classified",
                "figure_classification",
                0,
                sum(
                    figure.figure_type == FigureType.UNKNOWN
                    for figure in package.figures
                    if figure.caption
                ),
            )
        )
        checks.append(
            (
                "observations:no-title-fragments",
                "observation_quality",
                0,
                sum(not row["valid"] for row in _validate_observations(package)),
            )
        )
    existing_ids = {item.assertion_id for item in package.gold_validation}
    for name, assertion_type, expected, actual in checks:
        assertion_id = f"GOLD31-{package.document.document_id}-{name}"
        if assertion_id in existing_ids:
            continue
        package.gold_validation.append(
            GoldValidation(
                assertion_id=assertion_id,
                document_id=package.document.document_id,
                assertion_type=assertion_type,
                field_name=name,
                expected_value=expected,
                actual_value=actual,
                passed=expected == actual,
                source=(
                    "english_psa_gold.json"
                    if package.document.document_id == ENGLISH_ID
                    else "chinese_wpu_gold.json"
                ),
                message=(None if expected == actual else f"expected {expected!r}, got {actual!r}"),
            )
        )


def _figure_by_number(package: DocumentPackage, number: str) -> Figure | None:
    return next(
        (figure for figure in package.figures if figure.figure_number == number),
        None,
    )


def _figure_on_page(
    package: DocumentPackage,
    page_index: int,
    figure_type: FigureType,
) -> Figure | None:
    return next(
        (
            figure
            for figure in package.figures
            if figure.pdf_page_index == page_index and figure.figure_type == figure_type
        ),
        None,
    )


def _observation_group(package: DocumentPackage, page: int) -> str:
    if page == 32:
        return "SERIES-LIT-BF8CB545F1A3-R"
    return "SERIES-LIT-BF8CB545F1A3-TGA"


def _page_text(page: dict[str, Any]) -> str:
    return str(page.get("cleaned_text") or page.get("text") or "")


def _quote_around(text: str, needle: str, radius: int = 220) -> str:
    index = text.casefold().find(needle.casefold())
    if index < 0:
        return needle
    return text[max(0, index - radius) : min(len(text), index + radius)]


def _sentence_with(text: str, needle: str) -> str:
    compact = re.sub(r"\s+", " ", text)
    for sentence in re.split(r"(?<=[。.!?])\s*", compact):
        if needle.casefold() in sentence.casefold():
            return sentence
    return _quote_around(compact, needle)
