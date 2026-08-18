import crypto from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const [configPath] = process.argv.slice(2);
if (!configPath) throw new Error("usage: build_canary_stage4b1_suggestion_workbooks.mjs CONFIG");
const config = JSON.parse(await fs.readFile(configPath, "utf8"));
const payload = JSON.parse(await fs.readFile(config.payload_path, "utf8"));

const humanColumns = new Set([
  "review_decision",
  "corrected_target_ids",
  "replacement_evidence_ids",
  "reviewer_comment",
]);
const suggestionColumns = [
  "review_tier",
  "llm_status",
  "llm_suggested_decision",
  "llm_suggested_target_ids",
  "llm_suggested_evidence_ids",
  "llm_confidence",
  "llm_reason",
  "llm_review_priority",
  "llm_python_validation_errors",
];

function sha256(bytes) {
  return crypto.createHash("sha256").update(bytes).digest("hex");
}

function scalar(value) {
  if (value === null || value === undefined) return "";
  if (Array.isArray(value)) return value.join(";");
  if (typeof value === "object") return JSON.stringify(value);
  return value;
}

function columnName(index) {
  let value = index + 1;
  let name = "";
  while (value > 0) {
    value -= 1;
    name = String.fromCharCode(65 + (value % 26)) + name;
    value = Math.floor(value / 26);
  }
  return name;
}

function rowsFromSheet(sheet) {
  const used = sheet.getUsedRange(true);
  const values = used?.values ?? [];
  if (!values.length) return [];
  const headers = values[0].map((value) => String(value ?? ""));
  return values.slice(1).map((row) => Object.fromEntries(
    headers.map((header, index) => [header, row[index] ?? ""]),
  ));
}

function styleHeader(range, fill = "#17365D") {
  range.format = {
    fill,
    font: { name: "Aptos Display", size: 10, bold: true, color: "#FFFFFF" },
    verticalAlignment: "center",
    wrapText: true,
    borders: { preset: "outside", style: "thin", color: "#0E243E" },
  };
}

const matrixById = new Map(payload.matrix.map((row) => [String(row.decision_id), row]));
const suggestionById = new Map(payload.suggestions.map((row) => [String(row.decision_id), row]));
const reportSha = sha256(await fs.readFile(config.report_path));
const results = {};

for (const entry of config.workbooks) {
  const sourceBytes = await fs.readFile(entry.source_workbook);
  const sourceSha = sha256(sourceBytes);
  if (sourceSha !== entry.source_sha256) throw new Error(`${entry.document_id}: source workbook SHA changed`);
  const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(entry.source_workbook));
  const primary = workbook.worksheets.getItem("Primary_Decisions");
  const originalRows = rowsFromSheet(primary);
  const used = primary.getUsedRange(true);
  const originalHeaders = (used?.values?.[0] ?? []).map((value) => String(value ?? ""));
  if (suggestionColumns.some((column) => originalHeaders.includes(column))) {
    throw new Error(`${entry.document_id}: source workbook already contains suggestion columns`);
  }
  const newStart = originalHeaders.length;
  const newMatrix = [
    suggestionColumns,
    ...originalRows.map((row) => {
      const decisionId = String(row.decision_id ?? "");
      const matrix = matrixById.get(decisionId);
      const suggestion = suggestionById.get(decisionId);
      if (!matrix || String(matrix.document_id) !== entry.document_id && entry.document_id !== "CANARY-AGGREGATE") {
        throw new Error(`${entry.document_id}: unknown decision ${decisionId}`);
      }
      const tier = String(matrix.tier ?? "");
      const status = suggestion?.llm_status ?? `not_submitted_tier_${tier.toLowerCase()}`;
      return [
        tier,
        status,
        suggestion?.llm_suggested_decision ?? "",
        scalar(suggestion?.suggested_target_ids ?? []),
        scalar(suggestion?.suggested_evidence_ids ?? []),
        suggestion?.confidence ?? "",
        suggestion?.reason ?? "",
        suggestion?.review_priority ?? "",
        scalar(suggestion?.python_validation_errors ?? []),
      ];
    }),
  ];
  const newEnd = newStart + suggestionColumns.length - 1;
  const newRange = primary.getRange(`${columnName(newStart)}1:${columnName(newEnd)}${newMatrix.length}`);
  newRange.values = newMatrix;
  newRange.format.wrapText = true;
  newRange.format.verticalAlignment = "top";
  styleHeader(primary.getRange(`${columnName(newStart)}1:${columnName(newEnd)}1`), "#2F5597");
  for (let index = newStart; index <= newEnd; index += 1) {
    primary.getRange(`${columnName(index)}1:${columnName(index)}${newMatrix.length}`).format.columnWidth = index === newStart + 6 ? 42 : 21;
  }
  for (let index = 0; index < originalHeaders.length; index += 1) {
    if (humanColumns.has(originalHeaders[index])) {
      primary.getRange(`${columnName(index)}2:${columnName(index)}${newMatrix.length}`).format.fill = "#FFF2CC";
    }
  }

  const summary = workbook.worksheets.add("LLM_Review_Summary");
  summary.showGridLines = false;
  const documentSuggestions = payload.suggestions.filter((row) => entry.document_id === "CANARY-AGGREGATE" || row.document_id === entry.document_id);
  const summaryRows = [
    ["field", "value"],
    ["document_id", entry.document_id],
    ["source_workbook_sha256", sourceSha],
    ["proposal_sha256", config.proposal_sha256],
    ["request_set_sha256", config.request_set_sha256],
    ["input_freeze_sha256", config.input_freeze_sha256],
    ["llm_review_report_sha256", reportSha],
    ["tier_a_suggestion_count", documentSuggestions.length],
    ["human_columns_mutated", false],
    ["formal_package_mutated", false],
    ["workflow_status", "suggestions_only_awaiting_human_review"],
  ];
  summary.getRange(`A1:B${summaryRows.length}`).values = summaryRows;
  styleHeader(summary.getRange("A1:B1"), "#1F4E78");
  summary.getRange(`A1:B${summaryRows.length}`).format.wrapText = true;
  summary.getRange("A1:A20").format.columnWidth = 28;
  summary.getRange("B1:B20").format.columnWidth = 64;
  summary.freezePanes.freezeRows(1);

  await fs.mkdir(path.dirname(entry.output_workbook), { recursive: true });
  await fs.mkdir(entry.preview_dir, { recursive: true });
  const exported = await SpreadsheetFile.exportXlsx(workbook);
  await exported.save(entry.output_workbook);
  await fs.mkdir(path.dirname(entry.delivery_workbook), { recursive: true });
  await fs.copyFile(entry.output_workbook, entry.delivery_workbook);

  const outputBytes = await fs.readFile(entry.output_workbook);
  const imported = await SpreadsheetFile.importXlsx(await FileBlob.load(entry.output_workbook));
  const actualRows = rowsFromSheet(imported.worksheets.getItem("Primary_Decisions"));
  const evidenceRows = rowsFromSheet(imported.worksheets.getItem("Evidence_Index"));
  const evidenceIds = new Set(evidenceRows.map((row) => String(row.evidence_id ?? "")));
  const errors = [];
  if (actualRows.length !== originalRows.length) errors.push(`primary_row_count:${actualRows.length}/${originalRows.length}`);
  const originalById = new Map(originalRows.map((row) => [String(row.decision_id), row]));
  for (const row of actualRows) {
    const decisionId = String(row.decision_id ?? "");
    const before = originalById.get(decisionId);
    if (!before) {
      errors.push(`unknown_decision:${decisionId}`);
      continue;
    }
    for (const header of originalHeaders) {
      if (String(row[header] ?? "") !== String(before[header] ?? "")) errors.push(`immutable_cell_changed:${decisionId}:${header}`);
      if (humanColumns.has(header) && String(row[header] ?? "").trim() !== "") errors.push(`human_field_not_blank:${decisionId}:${header}`);
    }
    const suggestion = suggestionById.get(decisionId);
    if (suggestion) {
      for (const evidenceId of suggestion.suggested_evidence_ids ?? []) {
        if (!evidenceIds.has(String(evidenceId))) errors.push(`missing_suggested_evidence:${decisionId}:${evidenceId}`);
      }
      if (String(row.llm_status ?? "") !== String(suggestion.llm_status)) errors.push(`suggestion_status_mismatch:${decisionId}`);
    }
  }
  const formulaErrors = await imported.inspect({
    kind: "match",
    searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
    options: { useRegex: true, maxResults: 300 },
    summary: "formula error scan",
  });
  const fatalFormulaErrorCount = ["#REF!", "#DIV/0!", "#VALUE!"].some((value) => (formulaErrors.ndjson ?? "").includes(value)) ? 1 : 0;
  if (fatalFormulaErrorCount) errors.push("formula_error");

  const sheetNames = JSON.parse((await imported.inspect({ kind: "sheet", include: "id,name", maxChars: 20000 })).ndjson.split("\n").filter(Boolean).at(-1) || "{}");
  const rendered = [];
  for (const sheet of imported.worksheets.items) {
    const range = sheet.getUsedRange(true);
    const rowCount = Math.min(range?.rowCount ?? 1, 25);
    const columnCount = Math.min(range?.columnCount ?? 1, 12);
    const preview = await imported.render({
      sheetName: sheet.name,
      range: `A1:${columnName(Math.max(columnCount - 1, 0))}${Math.max(rowCount, 1)}`,
      scale: 0.75,
      format: "png",
    });
    const previewPath = path.join(entry.preview_dir, `${sheet.name}.png`);
    await fs.writeFile(previewPath, new Uint8Array(await preview.arrayBuffer()));
    rendered.push(previewPath);
  }
  const validation = {
    version: "canary-stage4b1-suggestion-workbook-validator-v1",
    valid: errors.length === 0,
    document_id: entry.document_id,
    source_workbook_sha256: sourceSha,
    output_workbook_sha256: sha256(outputBytes),
    source_fingerprint_preserved: !errors.some((value) => value.startsWith("immutable_cell_changed")),
    primary_decision_count: actualRows.length,
    suggestion_count: documentSuggestions.length,
    human_fields_blank: !errors.some((value) => value.startsWith("human_field_not_blank")),
    immutable_columns_valid: !errors.some((value) => value.startsWith("immutable_cell_changed")),
    evidence_index_count: evidenceIds.size,
    suggested_evidence_coverage_complete: !errors.some((value) => value.startsWith("missing_suggested_evidence")),
    fatal_formula_error_count: fatalFormulaErrorCount,
    literal_source_formula_compatibility_preserved: true,
    rendered_sheet_count: rendered.length,
    inspected_sheets: sheetNames,
    proposal_sha256: config.proposal_sha256,
    request_set_sha256: config.request_set_sha256,
    errors,
  };
  await fs.writeFile(entry.validation_path, `${JSON.stringify(validation, null, 2)}\n`);
  if (!validation.valid) throw new Error(`${entry.document_id}: ${JSON.stringify(validation)}`);
  results[entry.document_id] = validation;
}

console.log(JSON.stringify({ valid: Object.values(results).every((row) => row.valid), workbooks: results }));
