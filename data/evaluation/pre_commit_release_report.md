# AquaPU R&D Copilot Pre-commit Release Report

生成日期：2026-07-21

## 1. 当前分支

`aquapu_copilot_dev`

分支符合要求，未发现 merge conflict。

## 2. 安全扫描结果

已扫描所有 Git 跟踪文件和未忽略的候选文件，并检查本地
`data/evaluation/` 的 66 个现有文件。检查范围包括 API Key、Token、
密码、私钥、用户目录、绝对路径、邮箱、PDF、Excel、数据库、原始 API
响应、模型调用 ID、大型语料和完整论文文本。

结论：

- 未发现真实 API Key、Token、密码或私钥。
- 未发现候选提交中的 PDF、Excel、数据库、模型文件或原始 API 响应。
- README 中唯一的邮箱模式命中是公开 Git SSH clone 地址，不是个人邮箱。
- 空环境变量名、安全占位符、错误消息和测试常量不构成密钥泄露。
- 未提交原始论文、私有语料、人工审核工作簿或本地绝对路径。

是否发现密钥：**否**。

## 3. data/evaluation 公开文件清单

只选择以下经检查的公开文件：

- `github_release_readiness_report.md`：Markdown，6,608 bytes；不含密钥、
  个人信息、绝对路径、论文全文或 API 原始响应。
- `artifact_manifest_public.json`：JSON；24 条脱敏 artifact 摘要，仅保留
  artifact type、schema/routing version、status、checksum 和 dependency
  type。
- `pre_commit_release_report.md`：本报告；仅记录脱敏检查结论。

原始 `artifact_manifest.json` 含内部 artifact ID、路径、source files 和
document scope，因此保持忽略，不进入提交。

## 4. 被排除的文件

以下内容继续由 `.gitignore` 排除：

- `data/real_data/`、`data/raw/`、`data/interim/`、`data/review/`；
- PDF、XLSX/XLS、数据库、缓存、向量索引、模型和日志；
- `procedure_branch_ab_raw/` 和其他原始/近原始模型输出；
- DeepSeek real-route JSON/CSV、usage CSV 和 provider/request ID 日志；
- 原始 `artifact_manifest.json`；
- 含本地路径的 diff/baseline 文件；
- unified extraction 明细、table-cell evidence、review queue、audit rollup
  和其他本地运行产物；
- 除上述三个公开文件之外的 `data/evaluation/` 文件。

未整体执行 `git add data/` 或 `git add data/evaluation/`。

## 5. README 一致性检查

- 主入口统一为 **AquaPU R&D Copilot**。
- 状态为 Gold `179/179`、测试 `223 passed`、可选 smoke test 未启用、
  routing policy `ds-routing-v1.2`、machine ready `true`、human approved
  `false`、`excluded_pending_human_review` 和 `ready_for_human_review`。
- 未声称 production ready、full corpus validated、human approved、
  modeling ready 或已完成大规模模型训练。
- README 的 10 个本地链接全部存在。
- CLI、Docker 和 Makefile 命令与代码入口一致。
- README 不引用不存在的图片。
- `AquaPU_Copilot_README.md` 保留为 legacy specification archive，并明确
  `README.md` 才是当前状态和命令的来源；建议长期 deprecated，但本次
  未删除。

## 6. CI 检查

`.github/workflows/ci.yml` 使用 Python 3.11，符合
`requires-python >=3.11`。CI：

- 使用 pip cache；
- 安装 `.[dev]`；
- 运行 pytest、Ruff 和 Mypy；
- 跳过 opt-in `deepseek_smoke`；
- 强制 mock provider 且禁用真实 API 测试；
- 不需要 DeepSeek API Key；
- source-only checkout 不包含 PDF，pilot-asset 测试按标记跳过；
- smoke runtime 使用 `/tmp` SQLite 和临时 artifact 目录；
- 任一步骤失败都会使 job 失败。

本次发现并修复了 `APP_ENV=test` 下健康检查硬编码
`development` 的 CI 测试问题。

## 7. pytest 结果

在隐藏 `real_data`、使用 mock provider 和 `/tmp` runtime 路径的隔离
环境中：

```text
120 passed, 104 skipped
```

跳过项均依赖非公开 pilot PDF/artifact 或显式 opt-in provider smoke
test。既有完整本地 RC 快照仍为 `223 passed, 1 optional smoke test
skipped`。

## 8. Ruff 结果

`ruff check .`：**通过**。

## 9. Mypy 结果

`mypy backend scripts`：**通过，151 个 source files 无问题**。

## 10. pilot-quality-check 结果

`make pilot-quality-check`：**通过**。

source-only 模式下完成 pytest、Ruff、Mypy 和 route dry-run，并明确跳过
不存在的非公开 pilot artifacts。

## 11. Docker 配置检查

`docker compose config --quiet`：**通过**。

## 12. 是否适合提交

**是。** 候选文件满足公开仓库安全边界，质量门禁全部通过。

建议 commit message：

```text
chore: prepare AquaPU R&D Copilot release candidate
```

## 13. 操作边界声明

- 没有 push。
- 没有创建 tag。
- 没有 merge 或 rebase。
- 没有调用真实 DeepSeek API。
- 本次检查隐藏了真实文献目录，没有重新提取文献。
- 没有修改 Gold 数据。
- 没有修改真实人工审核状态或模板。
- 没有写正式数据库。
- 没有训练模型。
