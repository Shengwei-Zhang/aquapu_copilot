"""Versioned polyurethane literature field registry.

The registry assigns every canonical field code to exactly one semantic storage
category. It is intentionally independent from extraction prompts and parser
artifacts so deterministic validators can use it without provider dependencies.
"""

from dataclasses import dataclass
from enum import StrEnum

PU_FIELD_DICTIONARY_VERSION = "pu-literature-fields-v1.0"


class StorageCategory(StrEnum):
    DOCUMENT_METADATA = "DocumentMetadata"
    SAMPLE = "Sample"
    FORMULATION_FACT = "FormulationFact"
    PROCEDURE_STEP = "ProcedureStep"
    TEST_METHOD = "TestMethod"
    MEASUREMENT = "Measurement"
    DERIVED_FEATURE = "DerivedFeature"
    AGGREGATE_STATISTIC = "AggregateStatistic"
    MODEL_METADATA = "ModelMetadata"


class FieldValueType(StrEnum):
    TEXT = "text"
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    RELATION = "relation"
    ARTIFACT_REFERENCE = "artifact_reference"


@dataclass(frozen=True, slots=True)
class FieldDefinition:
    code: str
    label_en: str
    label_zh: str
    storage_category: StorageCategory
    value_type: FieldValueType
    canonical_unit: str | None = None
    notes: str | None = None


def _field(
    code: str,
    label_en: str,
    label_zh: str,
    category: StorageCategory,
    value_type: FieldValueType = FieldValueType.NUMERIC,
    unit: str | None = None,
    notes: str | None = None,
) -> FieldDefinition:
    return FieldDefinition(code, label_en, label_zh, category, value_type, unit, notes)


_FIELDS = (
    # Document metadata and document-level analyses.
    _field(
        "document.title", "Title", "标题", StorageCategory.DOCUMENT_METADATA, FieldValueType.TEXT
    ),
    _field(
        "document.authors_or_inventors",
        "Authors or inventors",
        "作者或发明人",
        StorageCategory.DOCUMENT_METADATA,
        FieldValueType.TEXT,
    ),
    _field(
        "document.publication_year",
        "Publication year",
        "发表年份",
        StorageCategory.DOCUMENT_METADATA,
    ),
    _field("document.doi", "DOI", "DOI", StorageCategory.DOCUMENT_METADATA, FieldValueType.TEXT),
    _field(
        "document.patent_number",
        "Patent number",
        "专利号",
        StorageCategory.DOCUMENT_METADATA,
        FieldValueType.TEXT,
    ),
    _field(
        "document.institution",
        "Institution",
        "机构",
        StorageCategory.DOCUMENT_METADATA,
        FieldValueType.TEXT,
    ),
    _field(
        "document.journal_or_assignee",
        "Journal or assignee",
        "期刊或申请人",
        StorageCategory.DOCUMENT_METADATA,
        FieldValueType.TEXT,
    ),
    _field(
        "document.analysis.feature_count_definition",
        "Feature-count definition",
        "特征计数字段定义",
        StorageCategory.DOCUMENT_METADATA,
        FieldValueType.ARTIFACT_REFERENCE,
        notes="A supporting-information feature-count table defines fields; it is not sample data.",
    ),
    _field(
        "document.analysis.learning_curve",
        "Learning curve",
        "学习曲线",
        StorageCategory.DOCUMENT_METADATA,
        FieldValueType.ARTIFACT_REFERENCE,
    ),
    _field(
        "document.analysis.correlation_figure",
        "Correlation figure",
        "相关性图",
        StorageCategory.DOCUMENT_METADATA,
        FieldValueType.ARTIFACT_REFERENCE,
    ),
    # Sample identity and relations.
    _field(
        "sample.identity",
        "Sample identity",
        "样品标识",
        StorageCategory.SAMPLE,
        FieldValueType.TEXT,
    ),
    _field(
        "sample.role", "Sample role", "样品角色", StorageCategory.SAMPLE, FieldValueType.CATEGORICAL
    ),
    _field(
        "sample.relation",
        "Sample relation",
        "样品关系",
        StorageCategory.SAMPLE,
        FieldValueType.RELATION,
    ),
    # Formulation.
    _field("formulation.polyol", "Polyol", "多元醇", StorageCategory.FORMULATION_FACT),
    _field(
        "formulation.diisocyanate_polyisocyanate",
        "Diisocyanate/polyisocyanate",
        "二异氰酸酯/多异氰酸酯",
        StorageCategory.FORMULATION_FACT,
    ),
    _field(
        "formulation.internal_emulsifier",
        "Internal emulsifier",
        "内乳化剂",
        StorageCategory.FORMULATION_FACT,
    ),
    _field(
        "formulation.chain_extender", "Chain extender", "扩链剂", StorageCategory.FORMULATION_FACT
    ),
    _field("formulation.neutralizer", "Neutralizer", "中和剂", StorageCategory.FORMULATION_FACT),
    _field("formulation.catalyst", "Catalyst", "催化剂", StorageCategory.FORMULATION_FACT),
    _field("formulation.solvent", "Solvent", "溶剂", StorageCategory.FORMULATION_FACT),
    _field(
        "formulation.water_dispersion_medium",
        "Water/dispersion medium",
        "水/分散介质",
        StorageCategory.FORMULATION_FACT,
    ),
    _field("formulation.crosslinker", "Crosslinker", "交联剂", StorageCategory.FORMULATION_FACT),
    _field(
        "formulation.additive_filler_nanoparticle",
        "Additive/filler/nanoparticle",
        "添加剂/填料/纳米粒子",
        StorageCategory.FORMULATION_FACT,
    ),
    _field("formulation.substrate", "Substrate", "基材", StorageCategory.FORMULATION_FACT),
    _field(
        "formulation.nco_oh_ratio.reported",
        "Reported NCO/OH ratio",
        "文献报告的 NCO/OH 比",
        StorageCategory.FORMULATION_FACT,
    ),
    # Ordered procedure graph stages.
    _field(
        "process.synthesis_prepolymerization",
        "Synthesis/prepolymerization",
        "合成/预聚",
        StorageCategory.PROCEDURE_STEP,
        FieldValueType.CATEGORICAL,
    ),
    _field("process.neutralization", "Neutralization", "中和", StorageCategory.PROCEDURE_STEP),
    _field("process.dispersion", "Dispersion", "分散", StorageCategory.PROCEDURE_STEP),
    _field("process.chain_extension", "Chain extension", "扩链", StorageCategory.PROCEDURE_STEP),
    _field("process.coating", "Coating", "涂布", StorageCategory.PROCEDURE_STEP),
    _field("process.bonding", "Bonding", "粘接", StorageCategory.PROCEDURE_STEP),
    _field("process.curing_drying", "Curing/drying", "固化/干燥", StorageCategory.PROCEDURE_STEP),
    _field(
        "process.conditioning_aging",
        "Conditioning/aging",
        "调湿/老化",
        StorageCategory.PROCEDURE_STEP,
    ),
    _field(
        "process.test_preparation",
        "Test preparation",
        "测试制样",
        StorageCategory.PROCEDURE_STEP,
    ),
    # Typed method context. These are conditions, never results.
    _field(
        "test_method.substrate_pair",
        "Test substrate pair",
        "测试基材对",
        StorageCategory.TEST_METHOD,
        FieldValueType.TEXT,
    ),
    _field(
        "test_method.surface_treatment",
        "Surface treatment",
        "表面处理",
        StorageCategory.TEST_METHOD,
        FieldValueType.TEXT,
    ),
    _field(
        "test_method.specimen_geometry",
        "Specimen geometry",
        "试样几何",
        StorageCategory.TEST_METHOD,
        FieldValueType.TEXT,
    ),
    _field(
        "test_method.coat_weight_or_thickness",
        "Coat weight or thickness",
        "涂布量或厚度",
        StorageCategory.TEST_METHOD,
    ),
    _field(
        "test_method.cure_bond_conditioning",
        "Cure/bond/conditioning conditions",
        "固化/粘接/调湿条件",
        StorageCategory.TEST_METHOD,
        FieldValueType.TEXT,
    ),
    _field(
        "test_method.environment",
        "Test environment",
        "测试环境",
        StorageCategory.TEST_METHOD,
        FieldValueType.TEXT,
    ),
    _field("test_method.rate", "Test rate", "测试速率", StorageCategory.TEST_METHOD),
    _field(
        "test_method.aging_immersion",
        "Aging/immersion conditions",
        "老化/浸泡条件",
        StorageCategory.TEST_METHOD,
        FieldValueType.TEXT,
    ),
    # Dispersion measurements.
    _field(
        "dispersion.solids_content",
        "Solids content",
        "固含量",
        StorageCategory.MEASUREMENT,
        unit="%",
    ),
    _field("dispersion.viscosity", "Viscosity", "黏度", StorageCategory.MEASUREMENT, unit="mPa·s"),
    _field(
        "dispersion.viscosity_test_condition",
        "Viscosity test condition",
        "黏度测试条件",
        StorageCategory.TEST_METHOD,
        FieldValueType.TEXT,
    ),
    _field(
        "dispersion.particle_size", "Particle size", "粒径", StorageCategory.MEASUREMENT, unit="nm"
    ),
    _field("dispersion.pdi", "PDI", "多分散指数", StorageCategory.MEASUREMENT),
    _field(
        "dispersion.zeta_potential",
        "Zeta potential",
        "ζ 电位",
        StorageCategory.MEASUREMENT,
        unit="mV",
    ),
    _field("dispersion.ph", "pH", "pH", StorageCategory.MEASUREMENT),
    _field(
        "dispersion.storage_stability",
        "Storage stability",
        "储存稳定性",
        StorageCategory.MEASUREMENT,
        FieldValueType.CATEGORICAL,
    ),
    # Adhesive and mechanical measurements.
    _field(
        "adhesion.peel_strength",
        "Peel strength",
        "剥离强度",
        StorageCategory.MEASUREMENT,
        notes=("Preferred Stage 1B code; dry/wet state and peel angle belong to TestMethod."),
    ),
    _field("adhesion.dry_peel", "Dry peel", "干剥离强度", StorageCategory.MEASUREMENT),
    _field("adhesion.wet_peel", "Wet peel", "湿剥离强度", StorageCategory.MEASUREMENT),
    _field("adhesion.peel_90_degree", "90-degree peel", "90 度剥离", StorageCategory.MEASUREMENT),
    _field(
        "adhesion.peel_180_degree", "180-degree peel", "180 度剥离", StorageCategory.MEASUREMENT
    ),
    _field("adhesion.lap_shear", "Lap shear", "搭接剪切", StorageCategory.MEASUREMENT, unit="MPa"),
    _field("adhesion.tack", "Tack", "初粘力", StorageCategory.MEASUREMENT),
    _field("adhesion.holding_power", "Holding power", "持粘力", StorageCategory.MEASUREMENT),
    _field(
        "adhesion.failure_mode",
        "Failure mode",
        "破坏模式",
        StorageCategory.MEASUREMENT,
        FieldValueType.CATEGORICAL,
    ),
    _field(
        "mechanical.tensile_strength",
        "Tensile strength",
        "拉伸强度",
        StorageCategory.MEASUREMENT,
        unit="MPa",
    ),
    _field(
        "mechanical.elongation_at_break",
        "Elongation at break",
        "断裂伸长率",
        StorageCategory.MEASUREMENT,
        unit="%",
    ),
    _field("mechanical.modulus", "Modulus", "模量", StorageCategory.MEASUREMENT, unit="MPa"),
    _field("mechanical.toughness", "Toughness", "韧性", StorageCategory.MEASUREMENT),
    _field("mechanical.hardness", "Hardness", "硬度", StorageCategory.MEASUREMENT),
    # Water, thermal and optical measurements.
    _field("water.absorption", "Water absorption", "吸水率", StorageCategory.MEASUREMENT, unit="%"),
    _field(
        "water.contact_angle",
        "Water contact angle",
        "水接触角",
        StorageCategory.MEASUREMENT,
        unit="degree",
    ),
    _field(
        "water.sliding_angle",
        "Water sliding angle",
        "水滑动角",
        StorageCategory.MEASUREMENT,
        unit="degree",
    ),
    _field("thermal.tg_dsc", "Tg by DSC", "DSC 玻璃化温度", StorageCategory.MEASUREMENT, unit="°C"),
    _field("thermal.tg_dma", "Tg by DMA", "DMA 玻璃化温度", StorageCategory.MEASUREMENT, unit="°C"),
    _field(
        "thermal.hard_segment_tg",
        "Hard-segment Tg",
        "硬段玻璃化温度",
        StorageCategory.MEASUREMENT,
        unit="°C",
    ),
    _field(
        "thermal.soft_segment_tg",
        "Soft-segment Tg",
        "软段玻璃化温度",
        StorageCategory.MEASUREMENT,
        unit="°C",
    ),
    _field("thermal.td5", "Td5%", "5% 失重温度", StorageCategory.MEASUREMENT, unit="°C"),
    _field("thermal.loi", "LOI", "极限氧指数", StorageCategory.MEASUREMENT, unit="%"),
    _field("optical.gloss", "Gloss", "光泽度", StorageCategory.MEASUREMENT),
    _field(
        "optical.transmittance", "Transmittance", "透过率", StorageCategory.MEASUREMENT, unit="%"
    ),
    _field("optical.yellowness", "Yellowness", "黄度", StorageCategory.MEASUREMENT),
    _field("surface.roughness", "Roughness", "粗糙度", StorageCategory.MEASUREMENT),
    # Optional functional properties.
    _field(
        "functional.corrosion_resistance",
        "Corrosion resistance",
        "耐腐蚀性",
        StorageCategory.MEASUREMENT,
    ),
    _field(
        "functional.antibacterial",
        "Antibacterial performance",
        "抗菌性能",
        StorageCategory.MEASUREMENT,
    ),
    _field(
        "functional.self_healing",
        "Self-healing performance",
        "自修复性能",
        StorageCategory.MEASUREMENT,
    ),
    _field(
        "functional.anti_graffiti",
        "Anti-graffiti performance",
        "防涂鸦性能",
        StorageCategory.MEASUREMENT,
    ),
    # Deterministic derived views and chemistry calculations.
    _field(
        "derived.process.tr1", "Tr1 process view", "Tr1 工艺视图", StorageCategory.DERIVED_FEATURE
    ),
    _field(
        "derived.process.tr2", "Tr2 process view", "Tr2 工艺视图", StorageCategory.DERIVED_FEATURE
    ),
    _field(
        "derived.process.tr3", "Tr3 process view", "Tr3 工艺视图", StorageCategory.DERIVED_FEATURE
    ),
    _field(
        "derived.nco_oh_ratio",
        "Calculated NCO/OH ratio",
        "计算 NCO/OH 比",
        StorageCategory.DERIVED_FEATURE,
    ),
    _field(
        "derived.hard_segment_fraction",
        "Calculated hard-segment fraction",
        "计算硬段质量分数",
        StorageCategory.DERIVED_FEATURE,
    ),
    _field(
        "derived.theoretical_solids",
        "Calculated theoretical solids",
        "计算理论固含量",
        StorageCategory.DERIVED_FEATURE,
        unit="%",
    ),
    # Dataset-level descriptive statistics from supporting information.
    _field(
        "aggregate.dataset.mean", "Dataset mean", "数据集均值", StorageCategory.AGGREGATE_STATISTIC
    ),
    _field(
        "aggregate.dataset.standard_deviation",
        "Dataset standard deviation",
        "数据集标准差",
        StorageCategory.AGGREGATE_STATISTIC,
    ),
    _field(
        "aggregate.dataset.skewness",
        "Dataset skewness",
        "数据集偏度",
        StorageCategory.AGGREGATE_STATISTIC,
    ),
    _field(
        "aggregate.dataset.kurtosis",
        "Dataset kurtosis",
        "数据集峰度",
        StorageCategory.AGGREGATE_STATISTIC,
    ),
    # Random-forest model metadata.
    _field(
        "model.random_forest.n_estimators",
        "RF number of trees",
        "随机森林树数量",
        StorageCategory.MODEL_METADATA,
    ),
    _field(
        "model.random_forest.max_depth",
        "RF maximum depth",
        "随机森林最大深度",
        StorageCategory.MODEL_METADATA,
    ),
    _field(
        "model.random_forest.min_samples_split",
        "RF minimum samples to split",
        "随机森林分裂最小样本数",
        StorageCategory.MODEL_METADATA,
    ),
    _field(
        "model.random_forest.min_samples_leaf",
        "RF minimum samples per leaf",
        "随机森林叶节点最小样本数",
        StorageCategory.MODEL_METADATA,
    ),
    _field(
        "model.random_forest.max_features",
        "RF maximum features",
        "随机森林最大特征数",
        StorageCategory.MODEL_METADATA,
        FieldValueType.TEXT,
    ),
)

PU_FIELD_REGISTRY: dict[str, FieldDefinition] = {field.code: field for field in _FIELDS}

if len(PU_FIELD_REGISTRY) != len(_FIELDS):
    raise RuntimeError("PU field registry contains duplicate canonical field codes")


def get_field_definition(code: str) -> FieldDefinition:
    """Return one registered field or fail closed for unknown codes."""

    try:
        return PU_FIELD_REGISTRY[code]
    except KeyError as exc:
        raise ValueError(f"Unknown PU canonical field code: {code}") from exc


def require_storage_category(code: str, category: StorageCategory) -> FieldDefinition:
    """Validate that a canonical code belongs to exactly the requested category."""

    definition = get_field_definition(code)
    if definition.storage_category != category:
        raise ValueError(
            f"Field {code!r} belongs to {definition.storage_category.value}, not {category.value}"
        )
    return definition
