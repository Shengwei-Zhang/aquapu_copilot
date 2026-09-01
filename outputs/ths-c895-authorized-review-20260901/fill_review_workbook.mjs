import fs from "node:fs/promises";
import path from "node:path";

import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const [sourcePath, aiDecisionPath, outputPath, previewDir, auditPath] = process.argv.slice(2);
if (!sourcePath || !aiDecisionPath || !outputPath || !previewDir || !auditPath) {
  throw new Error(
    "usage: fill-review <source.xlsx> <ai-decisions.jsonl> <output.xlsx> <preview-dir> <audit.json>",
  );
}

const entitySheets = new Set([
  "Samples",
  "Formulation",
  "Procedures",
  "Test_Methods",
  "Measurements",
  "Derived_Features",
]);
const humanColumns = new Set([
  "review_decision",
  "corrected_value",
  "corrected_unit",
  "corrected_sample_id",
  "corrected_field_code",
  "replacement_evidence_ids",
  "reviewer_comment",
]);

const sampleIds = {
  wpu: "SMP-F32E446977C93053",
  madp2: "SMP-D67ACEAC8F2629BA",
  madp4: "SMP-D41B390657110B30",
  madp6: "SMP-0FCB4171345D9632",
  madp8: "SMP-BF4FD90FF3EDE3C8",
};

const sourceWorkbook = await SpreadsheetFile.importXlsx(await FileBlob.load(sourcePath));

const aiDecisionText = await fs.readFile(aiDecisionPath, "utf8");
const aiDecisions = new Map(
  aiDecisionText
    .split(/\r?\n/)
    .filter(Boolean)
    .map((line) => JSON.parse(line))
    .map((row) => [String(row.review_row_id), row]),
);

function copyGrid(values) {
  return values.map((row) => [...row]);
}

function usedValues(sheet) {
  return copyGrid(sheet.getUsedRange().values ?? []);
}

const before = Object.fromEntries(
  sourceWorkbook.worksheets.items.map((sheet) => [sheet.name, usedValues(sheet)]),
);

function ids(value) {
  if (Array.isArray(value)) return value.filter(Boolean).join(";");
  return String(value ?? "").replace(/,/g, ";");
}

function rowEvidence(row, headers) {
  return ids(row[headers.indexOf("evidence_ids")]);
}

function columnName(index) {
  let number = index + 1;
  let letters = "";
  while (number > 0) {
    number -= 1;
    letters = String.fromCharCode(65 + (number % 26)) + letters;
    number = Math.floor(number / 26);
  }
  return letters;
}

function baseDecision(ai, evidence) {
  if (!ai) throw new Error("Missing delegated-review decision for a review row");
  const decision = String(ai.review_decision ?? "").trim().toLowerCase();
  const comments = {
    accept: "Codex review（用户授权）：已核对证据锚点与原文，字段及归属可保留。",
    reject: `Codex review（用户授权）：${String(ai.reviewer_comment ?? "证据不足或候选不应进入正式结果。").trim()}`,
    defer: `Codex review（用户授权）：${String(ai.reviewer_comment ?? "当前证据不足以安全定案。").trim()}`,
    correct: `Codex review（用户授权）：${String(ai.reviewer_comment ?? "依据原文更正。").trim()}`,
  };
  return {
    review_decision: decision,
    corrected_value: ai.corrected_value ?? null,
    corrected_unit: ai.corrected_unit ?? null,
    corrected_sample_id: ai.corrected_sample_id ?? null,
    corrected_field_code: ai.corrected_field_code ?? null,
    replacement_evidence_ids: ids(ai.replacement_evidence_ids) || evidence,
    reviewer_comment: comments[decision] ?? "Codex review（用户授权）：待人工复核。",
  };
}

function fixed(decision, evidence, comment, corrections = {}) {
  return {
    review_decision: decision,
    corrected_value: corrections.corrected_value ?? null,
    corrected_unit: corrections.corrected_unit ?? null,
    corrected_sample_id: corrections.corrected_sample_id ?? null,
    corrected_field_code: corrections.corrected_field_code ?? null,
    replacement_evidence_ids: decision === "correct" || decision === "accept" ? evidence : null,
    reviewer_comment: `Codex review（用户授权）：${comment}`,
  };
}

function formulationDecision(excelRow, ai, evidence) {
  if (excelRow >= 2 && excelRow <= 5) {
    return fixed("accept", evidence, "已核对 PDF 表2-1；WPU 基准配方字段、数值和单位一致。\n");
  }
  if (excelRow >= 6 && excelRow <= 8) {
    return fixed("reject", evidence, "与同一 WPU 基准配方中的已保留候选重复，不重复发布。");
  }
  if (excelRow >= 9 && excelRow <= 33) {
    return fixed("reject", evidence, "该候选来自表3-1 的宽泛重复抽取，样品归属不可靠；保留后续带精确表格单元格锚点的对应记录。");
  }
  if (excelRow >= 34 && excelRow <= 41) {
    return fixed("reject", evidence, "“2%/4%/6%/8% MADP-WPU”在此处是性能比较样品标签，不足以单独证明一条配方投料事实，且与表3-1 精确配方记录重复。");
  }
  if (excelRow >= 42 && excelRow <= 46) {
    return fixed("defer", evidence, "涂覆流程中的水性分散体/水层描述不足以安全归属于“样品1”的正式配方，暂缓发布。");
  }
  if (excelRow >= 47 && excelRow <= 71) {
    const correctedSampleId =
      excelRow <= 51
        ? sampleIds.wpu
        : excelRow <= 56
          ? sampleIds.madp2
          : excelRow <= 61
            ? sampleIds.madp4
            : excelRow <= 66
              ? sampleIds.madp6
              : sampleIds.madp8;
    return fixed(
      "correct",
      evidence,
      "已核对 PDF 表3-1；数值和单位正确，但原工作簿误绑定到通用皮革样品编号，现更正为对应的 WPU/MADP-WPU 配方样品。",
      { corrected_sample_id: correctedSampleId },
    );
  }
  return baseDecision(ai, evidence);
}

const measurementSampleRows = new Map([
  [10, sampleIds.wpu],
  [11, sampleIds.wpu],
  [12, sampleIds.wpu],
  [14, sampleIds.wpu],
  [16, sampleIds.madp2],
  [18, sampleIds.madp2],
  [20, sampleIds.madp4],
  [22, sampleIds.madp4],
  [24, sampleIds.madp6],
  [26, sampleIds.madp6],
  [28, sampleIds.madp8],
  [30, sampleIds.madp8],
]);
const contactAngleRows = new Set([12, 16, 20, 24, 28]);

function measurementDecision(excelRow, ai, evidence) {
  if (excelRow >= 2 && excelRow <= 7) {
    return fixed("reject", evidence, "该 LOI 简化候选未保留不确定度且样品归属重复/错误；采用同表中带 ± 不确定度和正确样品 ID 的记录。");
  }
  if (measurementSampleRows.has(excelRow)) {
    const corrections = { corrected_sample_id: measurementSampleRows.get(excelRow) };
    if (contactAngleRows.has(excelRow)) corrections.corrected_unit = "degree";
    return fixed(
      "correct",
      evidence,
      "已核对 PDF 表3-6/表3-7；测量值有效，但原记录误绑定到通用皮革样品。现更正为对应的 WPU/MADP-WPU 薄膜样品；接触角单位统一为 degree。",
      corrections,
    );
  }
  if ((excelRow >= 8 && excelRow <= 9) || (excelRow >= 13 && excelRow <= 54)) {
    return fixed("accept", evidence, "已核对对应表格/图注证据，样品、性能值、单位及不确定度可保留。");
  }
  return baseDecision(ai, evidence);
}

const decisionCounts = { accept: 0, correct: 0, reject: 0, defer: 0, pending: 0 };
const auditRows = [];

for (const sheet of sourceWorkbook.worksheets.items) {
  if (!entitySheets.has(sheet.name)) continue;
  const values = sheet.getUsedRange().values ?? [];
  const headers = values[0].map((value) => String(value ?? ""));
  const reviewIdIndex = headers.indexOf("review_row_id");
  if (reviewIdIndex < 0) throw new Error(`Missing review_row_id in ${sheet.name}`);
  const humanIndexes = Object.fromEntries(
    [...humanColumns].map((column) => [column, headers.indexOf(column)]),
  );
  for (const [column, index] of Object.entries(humanIndexes)) {
    if (index < 0) throw new Error(`Missing ${column} in ${sheet.name}`);
  }

  for (let rowIndex = 1; rowIndex < values.length; rowIndex += 1) {
    const excelRow = rowIndex + 1;
    const row = values[rowIndex];
    const reviewRowId = String(row[reviewIdIndex] ?? "").trim();
    const ai = aiDecisions.get(reviewRowId);
    const evidence = rowEvidence(row, headers);
    let decision = baseDecision(ai, evidence);
    if (sheet.name === "Formulation") {
      decision = formulationDecision(excelRow, ai, evidence);
    } else if (sheet.name === "Measurements") {
      decision = measurementDecision(excelRow, ai, evidence);
    } else if (sheet.name === "Derived_Features") {
      decision = fixed(
        "defer",
        evidence,
        "该派生值依赖已更正/剔除的上游配方记录，应在正式导入并重新计算后再确认。",
      );
    }

    for (const column of humanColumns) {
      sheet.getRangeByIndexes(rowIndex, humanIndexes[column], 1, 1).values = [[decision[column] ?? null]];
    }
    decisionCounts[decision.review_decision] = (decisionCounts[decision.review_decision] ?? 0) + 1;
    auditRows.push({
      sheet: sheet.name,
      excel_row: excelRow,
      review_row_id: reviewRowId,
      decision: decision.review_decision,
      corrected_sample_id: decision.corrected_sample_id,
      corrected_unit: decision.corrected_unit,
      human_fields: decision,
    });
  }
}

const protectedDiffs = [];
const changedHumanCells = [];
for (const sheet of sourceWorkbook.worksheets.items) {
  const beforeValues = before[sheet.name] ?? [];
  const afterValues = usedValues(sheet);
  const headers = (afterValues[0] ?? []).map((value) => String(value ?? ""));
  const rowCount = Math.max(beforeValues.length, afterValues.length);
  const colCount = Math.max(
    ...beforeValues.map((row) => row.length),
    ...afterValues.map((row) => row.length),
    0,
  );
  for (let row = 0; row < rowCount; row += 1) {
    for (let col = 0; col < colCount; col += 1) {
      const prior = beforeValues[row]?.[col] ?? null;
      const current = afterValues[row]?.[col] ?? null;
      if (JSON.stringify(prior) === JSON.stringify(current)) continue;
      const change = { sheet: sheet.name, row: row + 1, column: col + 1, header: headers[col], prior, current };
      if (entitySheets.has(sheet.name) && humanColumns.has(headers[col])) {
        changedHumanCells.push(change);
      } else {
        protectedDiffs.push(change);
      }
    }
  }
}

if (protectedDiffs.length) {
  throw new Error(`Protected cells changed: ${JSON.stringify(protectedDiffs.slice(0, 5))}`);
}
if (auditRows.length !== aiDecisions.size) {
  throw new Error(`Review coverage mismatch: workbook=${auditRows.length}, delegated=${aiDecisions.size}`);
}
if (decisionCounts.pending) {
  throw new Error(`Pending decisions remain: ${decisionCounts.pending}`);
}

await fs.mkdir(path.dirname(outputPath), { recursive: true });
const output = await SpreadsheetFile.exportXlsx(sourceWorkbook);
await output.save(outputPath);

await fs.mkdir(previewDir, { recursive: true });
for (const sheet of sourceWorkbook.worksheets.items) {
  const used = sheet.getUsedRange();
  const values = used.values ?? [];
  const previewRows = Math.min(Math.max(values.length, 1), sheet.name === "Review_Summary" ? 30 : 24);
  const previewColumns = Math.min(Math.max(values[0]?.length ?? 1, 1), 37);
  const rendered = await sourceWorkbook.render({
    sheetName: sheet.name,
    range: `A1:${columnName(previewColumns - 1)}${previewRows}`,
    scale: previewColumns > 20 ? 0.55 : 0.8,
    format: "png",
  });
  await fs.writeFile(
    path.join(previewDir, `${sheet.name}.png`),
    new Uint8Array(await rendered.arrayBuffer()),
  );
}

const formulaErrors = await sourceWorkbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 300 },
  summary: "Authorized review workbook formula error scan",
});
await fs.writeFile(path.join(previewDir, "formula_errors.ndjson"), formulaErrors.ndjson, "utf8");

const decisionInspection = await sourceWorkbook.inspect({
  kind: "table",
  range: "Formulation!A1:AK71",
  include: "values,formulas",
  tableMaxRows: 71,
  tableMaxCols: 37,
  summary: "Formulation review decisions",
});
await fs.writeFile(path.join(previewDir, "formulation_inspect.ndjson"), decisionInspection.ndjson, "utf8");

await fs.writeFile(
  auditPath,
  `${JSON.stringify(
    {
      document_id: "THS-C895BF8B78B1",
      reviewer_identity: "Codex evidence review, explicitly authorized by the user",
      source_workbook: sourcePath,
      output_workbook: outputPath,
      review_row_count: auditRows.length,
      decision_counts: decisionCounts,
      protected_cell_change_count: protectedDiffs.length,
      changed_human_cell_count: changedHumanCells.length,
      rows: auditRows,
    },
    null,
    2,
  )}\n`,
  "utf8",
);

console.log(
  JSON.stringify({
    outputPath,
    auditPath,
    previewDir,
    reviewRows: auditRows.length,
    decisionCounts,
    changedHumanCells: changedHumanCells.length,
    protectedDiffs: protectedDiffs.length,
  }),
);
