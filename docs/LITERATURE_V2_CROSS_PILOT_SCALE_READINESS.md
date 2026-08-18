# Literature V2 Cross-Pilot Scale Readiness

本报告是三类已完成人工闭环 Pilot 的零调用对比。正式包与 unresolved/quarantine sidecar 分开统计；未将开发期修复调用直接外推为生产预算。

- 专利 completion attestation SHA-256：`e358f328be7ce7da5ec80eb3dfe5420be2dd88efee06090d465b21ae09a8eeda`
- 剩余 eligible：`37`
- excluded：`5`
- OCR excluded：`0`
- 本轮 provider/mock/fallback/OCR：`0/0/0/0`

## Pilot comparison

| Document | Type | Pages | Stage3A | Final S/F/P/M/Meas/Derived | Measurement retention | Human rows | Calls | Input | Output |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| LIT-1424950D5CED | journal_article | 11 | 134 | 5/35/12/4/15/30 | 33.33% | 135 | 13 | 91,117 | 48,439 |
| THS-EF260825E03E | master_thesis | 81 | 629 | 19/58/11/7/2/0 | 0.72% | 135 | 537 | 9,438,779 | 1,950,541 |
| PAT-666252D84970 | patent | 10 | 241 | 18/8/24/3/0/0 | 0.00% | 93 | 49 | 445,273 | 233,771 |

## 结论

- 期刊 Pilot 的 Measurement 保留率最高，适合作为紧凑 native-text 期刊的生产基准；但它使用较早的审阅契约，旧 workbook validator 留有结构和 replacement-evidence 问题，不能与后两项的 high-precision gate 等同。
- 学位论文的 629 个候选最终仅保留 2 个 Measurement，说明长文档的主要瓶颈是 Sample/TestMethod/Measurement 关系闭环，而不是候选召回。开发期 537 次调用不可作为生产基准。
- 专利最终 18 Samples、8 FormulationFacts、24 ProcedureSteps、0 Measurements；它适合配方、工艺和明确继承路径，不适合数值性能分析。20 条人工表级 EvidenceAnchor 不能替代 9 条缺失单元格证据。
- 生产策略应以小而可信的 formal package 加完整 sidecar 为目标。unresolved 是合法终态，不能通过猜测链接来换取更高 promotion 率。

## Canary

| Category | Document | Pages | Calls + transport | Max input | Max output | Human rows |
|---|---|---:|---:|---:|---:|---:|
| journal | LIT-BE96EA1BB581 | 11 | 18 + 3 | 298,350 | 51,300 | 68 |
| chinese_patent | PAT-7A94C83A6C17 | 17 | 13 + 3 | 207,900 | 36,450 | 35 |
| thesis | LIT-E41A64C91F28 | 75 | 27 + 3 | 453,600 | 76,050 | 154 |

Canary 预算按当前稳定策略估算：Stage2、Stage3A extraction、局部 completeness audit、Stage3B relation 和 transport reserve 分开；不计入历史开发、反复 replan 或旧 Pro/high 输出耗尽成本。

## Inventory boundary

维护中的 `data/real_data/literature/01_manifest/corpus_manifest.csv` 只登记三个 Pilot。剩余期刊/论文来自 `data/registry/corpus_manifest.csv`，专利来自在库公开专利源；输出明确标记 `pending_promotion`，在实际 Canary 执行前仍须写入并验证正式 V2 manifest。
