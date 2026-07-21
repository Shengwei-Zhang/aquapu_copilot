# AquaPU R&D Copilot GitHub Release Readiness Report

生成日期：2026-07-21

目标版本：`v0.1.0-rc1`
当前分支：`aquapu_copilot_dev`

## 1. 安全扫描结果

已执行：

```text
git status
git ls-files
tracked and historical credential-pattern scans with redacted output
```

并补充扫描所有可达提交、风险扩展名、超过 1 MB 的历史 blob、本地绝对
路径和提交身份元数据。

结果：

- 未发现非空 DeepSeek/OpenAI/Azure OpenAI API Key。
- 未发现 `sk-` 形式的真实密钥。
- 未发现被 Git 跟踪或进入历史的 `.env`、PDF、XLSX、SQLite、数据库、
  缓存或模型文件。
- 历史对象约 1.95 MiB，无超过 1 MB 的 blob。
- 命中项均为空变量名、安全占位符、错误消息或测试常量。
- 唯一本地绝对路径命中是防止硬编码路径的测试断言。
- Git 历史包含一个直接邮箱和一个 GitHub no-reply 邮箱，属于提交作者
  元数据，不是凭据或单位内部信息。报告未复述完整邮箱。

安全扫描结论：**通过，无发布阻断级密钥泄露。**

若提交作者不希望公开直接邮箱，需要在打标签前单独决定是否进行历史
重写；本任务遵守边界，未自动改写或删除 Git 历史。

## 2. 发现并处理的敏感文件

- 本地 `data/real_data/` 中的论文、`data/interim/` 中间产物、
  `data/review/` 审核工作簿、缓存、模型、数据库和日志均由
  `.gitignore` 排除。
- Git 跟踪清单中没有 PDF、XLSX、数据库或模型二进制文件。
- `.env.example` 中所有 API Key 均为空，Streamlit Secrets 示例仅含
  明确占位符。
- 保留的 CSV/JSON/JSONL 仅位于合成 demo、材料字典、source manifest
  和 compact Gold/evaluation fixture 范围。

## 3. README 修改内容

`README.md` 已按三分钟仓库导览重写为英文主文档，包含：

- 产品价值、问题、能力边界和准确状态；
- 系统架构与统一文献提取流程；
- DeepSeek 场景路由和失败策略；
- 证据链、机器审核和 Human Review Gate；
- Quick Start、Docker、CLI 和 API 入口；
- Gold/测试结果、项目结构、数据政策、限制、路线图和许可证。

README 明确未声称生产部署、大规模训练、全量人工批准或
`modeling_ready`。

## 4. 新增或更新文档

- `docs/ARCHITECTURE.md`
- `docs/DEEPSEEK_ROUTING.md`
- `docs/HUMAN_REVIEW_WORKFLOW.md`
- `docs/EVALUATION.md`
- `docs/DATA_POLICY.md`
- `docs/images/README.md`
- `LICENSE`
- `CONTRIBUTING.md`
- `SECURITY.md`

README 不引用不存在的截图。`docs/images/README.md` 仅定义未来真实、
脱敏截图的位置和检查规则。

## 5. CI 配置

`.github/workflows/ci.yml` 已配置：

- Python 3.11；
- pip 缓存；
- `python -m pip install -e ".[dev]"`；
- `ruff check .`；
- `mypy backend scripts`；
- `pytest -m "not deepseek_smoke"`；
- public source manifest 校验；
- Docker Compose 配置与构建。

CI 显式使用 mock provider，并将
`DEEPSEEK_ENABLE_REAL_API_TESTS=false`，不需要
真实 provider key。

## 6. Quick Start 验证结果

以下入口已验证：

- `.env.example` 可安全复制；
- `python -m backend.cli --help`：通过；
- `python -m backend.cli literature report`：通过，Gold `179/179`；
- `python -m backend.cli literature review export`：通过；
- `python -m backend.cli literature review validate`：通过；
- `python -m backend.cli llm route validate`：通过；
- `make pilot-quality-check`：通过。

Pilot CLI 输出被重定向到临时目录，未覆盖正式审核模板、Gold 或原始
产物。`pilot-quality-check` 已支持 source-only checkout：缺少非公开
pilot 产物时明确跳过对应操作，而不是失败。

## 7. Docker 配置验证结果

`docker compose config --quiet`：**通过**。

Compose 默认使用 mock LLM provider，仅代表本地演示部署，不代表项目
已经生产部署。

## 8. 数据版权边界

公开仓库不包含原始论文、用户上传文档、私有语料、真实 API 响应、
人工审核个人信息、数据库、向量索引或模型文件。

允许保留的公开数据为合成 demo、脱敏小型 fixture、Gold assertions、
Schema、最小测试文本、统计和 checksum。用户必须自行提供有合法处理
权限的文献。模型输出不得直接进入正式实验数据库。

## 9. 测试结果

本地完整 RC 快照：

```text
223 passed
1 optional DeepSeek smoke test skipped/deselected
```

本次 source-only 门禁：

```text
120 passed
104 skipped because non-public pilot assets/provider opt-in were absent
ruff: passed
mypy: passed (151 source files)
pilot-quality-check: passed
git diff --check: passed
```

为保证干净克隆可运行，补充了 4 个遗漏的 `pilot_assets` 集成测试标记。
这只修复测试边界，不修改提取逻辑、Gold 或审核状态。

测试期间没有调用真实 DeepSeek API、写正式数据库、训练模型、修改
Gold、修改人工审核状态、删除历史审计文件或覆盖正式审核模板。

说明：第一次完整测试使用的既有隔离副本仍包含本地 pilot assets，
因此部分测试 fixture 在临时目录中执行了确定性文献处理。它没有执行
正式提取 CLI，也没有持久化或覆盖项目产物。最终 source-only 门禁在
隐藏 `real_data` 后重新通过。

## 10. 当前仓库名称建议

展示名称已统一为 **AquaPU R&D Copilot**。Python 内部包名继续使用
`aquapu_copilot`。

当前 GitHub 仓库名仍为 `aquapu_copilot`。建议后续人工评估改名为：

```text
aquapu-rd-copilot
```

本任务未修改远程仓库名称。

## 11. 尚未完成事项

- 两篇 pilot 文献仍待人工审核，`pilot_human_approved=false`。
- 数据仍为 `excluded_pending_human_review`，未达到 `modeling_ready`。
- 尚无真实、脱敏的产品截图。
- 尚无生产认证、权限、托管数据库、对象存储和可观测性。
- 需要确认是否接受当前 Git 作者邮箱公开。
- 当前仓库没有配置名为 `origin` 的远程；推送前需人工添加或确认远程。
- GitHub 仓库改名和 Release 创建均需人工执行。

## 12. v0.1.0-rc1 标签结论

代码安全扫描、文档、CLI、Docker 配置、静态检查和质量门禁均通过。
因此在人工复核本 diff、接受提交作者邮箱公开、提交并合并到
`aquapu_copilot_release` 后，**可以创建 `v0.1.0-rc1` 标签**。

不得把该标签解释为生产就绪、人工批准完成或科学建模数据就绪。
