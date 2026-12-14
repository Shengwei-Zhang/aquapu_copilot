"""Write the Chinese field guide, blank independent test sheet and verified archive."""

import csv
import json
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

GEOMETRIES = ("T型剥离", "180度剥离")
TEST_FIELDS = (
    "研究或实验室编号",
    "配方编号",
    "独立制备批次",
    "试片编号",
    "试验日期",
    "剥离几何",
    "配方投料明细（各原料名称、牌号、投料量、单位）",
    "投料基准（总湿料、总固体或指定组分）",
    "多元醇名称及牌号",
    "多元醇数均分子量_g_mol",
    "二异氰酸酯名称及牌号",
    "NCO_OH摩尔比",
    "NCO_OH计算阶段和计入的羟基原料",
    "配方固含量_wt_pct",
    "两层基材名称及牌号",
    "膜1厚度_μm",
    "膜2厚度_μm",
    "基材表面处理",
    "涂胶面及面数",
    "涂布量_g_m2",
    "涂布量基准（湿胶或干胶、单面或双面合计）",
    "胶层湿膜厚度_μm",
    "胶层干膜厚度_μm",
    "预干燥温度_℃",
    "预干燥时间_min",
    "压合温度_℃",
    "压合压力_MPa",
    "压合时间_s",
    "养护温度_℃",
    "养护相对湿度_pct",
    "压合后至测试时间_h",
    "浸水条件",
    "试片实测宽度_mm",
    "剥离速度_mm_min",
    "测试温度_℃",
    "测试相对湿度_pct",
    "测试标准及版本",
    "载荷取值方式及区段",
    "原始载荷值",
    "原始载荷单位",
    "剥离强度_N_mm",
    "破坏模式",
    "载荷曲线文件",
    "预先约定的允许误差_N_mm",
    "备注",
)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def metric_row(title, mode, count, errors):
    return (
        f"| {title} | {mode} | {count} | {errors['forest_mae']:.3f} | "
        f"{errors['protocol_only_mae']:.3f} | {errors['training_median_mae']:.3f} |"
    )


def finish(out: Path):
    """Summarize actual evaluations and publish a checked ZIP next to the data directory."""
    out = Path(out)
    summary = json.loads((out / "验证_汇总.json").read_bytes())
    external = json.loads((out / "PET_PE_外测报告.json").read_bytes())
    changes = read_rows(out / "补录清单.csv")
    counts, measurements = [], []
    for name in GEOMETRIES:
        rows = read_rows(out / f"{name}.csv")
        studies = len({r["study_group"] for r in rows})
        recipes = len({r["formulation_group"] for r in rows})
        counts.append(f"{name}有 {len(rows)} 条观测，覆盖 {recipes} 个配方组、{studies} 个研究组。")
        for mode, label in (
            ("leave_formulation_out_within_document", "同篇留出整组配方"),
            ("leave_study_out", "留出整个研究组"),
        ):
            result = summary["targets"][name][mode]
            measurements.append(metric_row(name, label, result["n_rows"], result["pooled"]))
    measurements.append(
        metric_row("PET/PE T型", "新增文献外测", external["test_rows"], external["pooled"])
    )
    affected = len({r["row_id"] for r in changes})
    external_groups = len(external["test_study_groups"])
    body = [
        "# 水性聚氨酯剥离强度训练与验证",
        " ".join(counts),
        f"原文补录覆盖 {affected} 条既有观测，共 {len(changes)} 个输入单元格。"
        "同一配方在多种基材、养护时间或温度下可以有多条观测。[补录清单](./补录清单.csv)",
        "训练时以 `x__` 开头的列作为输入，`y` 是剥离强度，单位 N/mm。"
        "缺失值保留为空。按 `row_id` 回查原文与单位换算。",
        "## 实际验证误差",
        "各条留出观测等权计算平均绝对误差，单位 N/mm，数值越小越好。"
        "两个随机森林分别使用全部输入和仅制样及测试条件。第三个对照始终预测本折训练集的中位数。"
        "同篇配方留出只统计至少有两个配方组的文献。",
        "\n".join(
            [
                "| 目标 | 留出方式 | 观测数 | 配方与条件 | 仅制样与测试条件 | 训练中位数 |",
                "|---|---|---:|---:|---:|---:|",
                *measurements,
            ]
        ),
        f"PET/PE 专项模型使用既有资料中的 {external['train_rows']} 条 PET/PE 或 PET/PE40 数据训练，"
        f"在 {external_groups} 个新研究组的 {external['test_rows']} 条 PET/PE 观测上验证。"
        f"另有 {external['auxiliary_bopet_rows']} 条 BOPET/PE 观测仅供参考。"
        "各项输入在训练中的取值范围可用于判断新配方与训练数据的重合程度。"
        "[文献外测报告](./PET_PE_外测报告.json) · [特征覆盖与范围](./PET_PE_特征覆盖与范围.csv)",
        "## 独立实测回填",
        "最终应用仍需用实际基材、目标工艺和独立制备批次进行测量。"
        "先约定可接受的预测误差，再测试。每片试样填一行，重复试片各自保留原始载荷。"
        "同批同配方沿用相同编号，试片编号独立。配方投料明细中逐项写明原料、用量、单位和基准。"
        "记录原始力取值方式与载荷曲线。以牛顿计的平均剥离力除以毫米计的试片实测宽度，得到 N/mm。"
        "[独立实测回填](./独立实测回填.csv)",
    ]
    (out / "使用说明.md").write_text("\n\n".join(body) + "\n", encoding="utf-8")
    template = out / "独立实测回填.csv"
    if not template.exists():
        with template.open("x", encoding="utf-8-sig", newline="") as stream:
            csv.writer(stream).writerow(TEST_FIELDS)

    destination = out.with_suffix(".zip")
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "report.zip"
        with zipfile.ZipFile(stage, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(out.rglob("*")):
                if path.is_file() and not path.name.startswith("."):
                    info = zipfile.ZipInfo(str(path.relative_to(out.parent)), (1980, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    bundle.writestr(info, path.read_bytes())
        with zipfile.ZipFile(stage) as bundle:
            damaged = bundle.testzip()
            if damaged:
                raise ValueError(f"Archive verification failed at {damaged}")
        stage.replace(destination)
    return destination
