# AquaPU R&D Copilot 面试发布检查表

> **历史归档：**本文件保留早期面试与发布说明，仅供 lineage 审计。当前产品、
> 数据权威边界、运行和部署说明以仓库根目录
> [`README.md`](../../README.md) 为准。

本文件用于快速说明项目的产品闭环、技术架构和公开 Git 范围。默认公开版本只包含代码、合成 Demo、Gold 测试夹具与文档，不包含真实文献及其派生产物。

## 1. 五条产品链路

### A. 文献进入系统

`PDF/DOCX 上传 → 文本解析 → 实验段落识别 → DeepSeek 结构化提取 → Pydantic 校验 → 单位归一化 → 人工审核 → 批准后入库`

关键实现：

- `backend/services/document_parser.py`
- `backend/services/literature/`
- `backend/domain/unified_extraction_schemas.py`
- `backend/services/literature/human_review.py`
- `backend/services/workbook_exporter.py`

安全边界：LLM 输出不能直接写正式数据库；证据不足时保持未确认状态；人工审核未完成时不能进入 `eda_ready`。

### B. 文献知识问答

`用户问题 → 查询分类 → 向量检索 → 重排序 → 上下文组装 → LLM 生成 → 引文检查 → 返回答案`

关键实现：

- `backend/services/query_router.py`
- `backend/services/vector_store.py`
- `backend/services/rag_service.py`
- `backend/api/routers/assistant.py`

### C. 结构化数据分析

`筛选条件 → SQL/Pandas → 图表 → 趋势分析 → 结果导出`

关键实现：

- `backend/services/property_analytics.py`
- `backend/services/similarity_service.py`
- `backend/api/routers/experiments.py`
- `frontend/app.py`

### D. 性质建模

`选择目标性质 → 特征处理 → 数据泄漏控制 → 交叉验证 → 基线比较 → 指标与诊断 → 模型卡`

关键实现：

- `backend/services/property_features.py`
- `backend/services/modeling_service.py`
- `backend/api/routers/property_models.py`
- `docs/MODEL_CARD.md`

### E. 实验推荐

`约束输入 → 候选空间生成 → 化学/业务规则过滤 → 性能预测 → 不确定性与 OOD → 多样性筛选 → 三组候选方案`

关键实现：

- `backend/services/recommendation_service.py`
- `backend/domain/recommendations.py`
- `backend/api/routers/recommendations.py`

推荐结果是待验证假设，不是生产或安全结论。

## 2. 技术架构

```text
Browser
  └─ Streamlit frontend
       └─ FastAPI backend
            ├─ SQLModel: SQLite（本地）/ PostgreSQL（线上）
            ├─ ChromaDB（本地）/ Qdrant（线上）
            ├─ 本地目录（开发）/ S3 兼容对象存储（线上）
            └─ DeepSeek scenario router
```

| 层 | 本地开发 | 线上替换方案 |
|---|---|---|
| 前端 | Streamlit | Render Web Service |
| 后端 | FastAPI/Uvicorn | Render Web 或 Private Service |
| 关系数据库 | SQLite | PostgreSQL |
| 向量数据库 | ChromaDB | Qdrant Cloud |
| 文件与模型 | `data/` 本地目录 | S3 兼容对象存储 |
| LLM | Mock 或显式启用 DeepSeek | DeepSeek API |
| 部署 | Docker Compose | 多服务容器部署 |

当前演示版不包含企业身份认证、ELN/LIMS 集成或工业安全审批。

## 3. Git 发布范围

保留：

- `backend/`、`frontend/`、`config/`
- `tests/`、`.github/workflows/`
- `docs/`、根目录产品说明
- `data/demo/` 合成演示数据
- `evaluation/` Gold 与评估输入
- `data/registry/material_dictionary.csv`

不提交：

- `.env`、API Key、Streamlit 正式 secrets
- 真实 PDF/DOCX/XLSX
- `data/real_data/`、`data/interim/`、`data/review/`
- `data/cache/`、数据库、向量索引、模型文件
- `data/evaluation/` 运行时报告与 Attestation
- 上传文件和本地生成报告

## 4. 提交前门禁

```bash
ruff check .
mypy backend scripts
pytest
python scripts/validate_source_manifest.py --public
docker compose config --quiet
```

真实 DeepSeek smoke test必须显式启用，不属于默认 CI。提交前确认 `.env.example` 中所有密钥均为空或使用明显占位符。
