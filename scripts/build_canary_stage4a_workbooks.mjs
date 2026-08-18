import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const [payloadPath, workbookPath, previewDir, validationPath, deliveryPath] = process.argv.slice(2);
if (!payloadPath || !workbookPath || !previewDir || !validationPath) {
  throw new Error("usage: build_canary_stage4a_workbooks.mjs PAYLOAD WORKBOOK PREVIEWS VALIDATION");
}

const payload = JSON.parse(await fs.readFile(payloadPath, "utf8"));
const workbook = Workbook.create();
const humanColumns = new Set([
  "review_decision",
  "corrected_target_ids",
  "replacement_evidence_ids",
  "reviewer_comment",
]);

const sheets = [
  ["Overview", payload.overview],
  ["Primary_Decisions", payload.primary_decisions],
  ["Samples", payload.samples],
  ["Formulation", payload.formulation],
  ["Procedures", payload.procedures],
  ["Test_Methods", payload.test_methods],
  ["Formal_Measurements", payload.formal_measurements],
  ["Quarantined_Measurements", payload.quarantined_measurements],
  ["Unresolved_Relations", payload.unresolved_relations],
  ["Stage2_Unresolved", payload.stage2_unresolved],
  ["Completeness_Gaps", payload.completeness_gaps],
  ["Derived_Feature_Assessment", payload.derived_feature_assessment],
  ["Evidence_Index", payload.evidence_index],
  ["Provenance", payload.provenance],
  ["All_Issues", payload.all_issues],
  ["Read_Me", payload.read_me || [{
    purpose: "Two-layer, evidence-bound human review workbook",
    workflow: "Review Primary_Decisions first; All_Issues is read-only context.",
    quantitative_gate: "No formal Measurements were recovered in deterministic closure.",
    human_fields: "Blank by design; no decision has been imported.",
  }]],
  ["__Manifest", [payload.manifest]],
];

function scalar(value) {
  if (value === null || value === undefined) return "";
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

for (const [sheetName, sourceRows] of sheets) {
  const rows = Array.isArray(sourceRows) ? sourceRows : [];
  const sheet = workbook.worksheets.add(sheetName);
  sheet.showGridLines = false;
  const columns = [];
  const seen = new Set();
  for (const row of rows) {
    for (const key of Object.keys(row || {})) {
      if (!seen.has(key)) {
        seen.add(key);
        columns.push(key);
      }
    }
  }
  if (columns.length === 0) columns.push("status");
  const matrix = [columns, ...rows.map((row) => columns.map((column) => scalar(row?.[column])))];
  const lastColumn = columnName(columns.length - 1);
  const lastRow = Math.max(matrix.length, 1);
  const range = sheet.getRange(`A1:${lastColumn}${lastRow}`);
  range.values = matrix;
  sheet.freezePanes.freezeRows(1);
  range.format.font = { name: "Aptos", size: 10, color: "#172033" };
  range.format.verticalAlignment = "top";
  range.format.wrapText = true;
  sheet.getRange(`A1:${lastColumn}1`).format = {
    fill: "#17365D",
    font: { name: "Aptos Display", size: 10, bold: true, color: "#FFFFFF" },
    verticalAlignment: "center",
    wrapText: true,
    borders: { preset: "outside", style: "thin", color: "#0E243E" },
  };
  sheet.getRange(`A1:${lastColumn}${lastRow}`).format.autofitColumns();
  sheet.getRange(`A1:${lastColumn}${lastRow}`).format.autofitRows();
  for (let index = 0; index < columns.length; index += 1) {
    const column = columnName(index);
    const colRange = sheet.getRange(`${column}1:${column}${Math.max(matrix.length, 2)}`);
    const width = humanColumns.has(columns[index]) ? 24 : 20;
    colRange.format.columnWidth = Math.min(width, 28);
    if (humanColumns.has(columns[index])) {
      colRange.format.fill = "#FFF2CC";
    }
  }
  if (sheetName === "Primary_Decisions" && matrix.length > 1) {
    const decisionIndex = columns.indexOf("review_decision");
    if (decisionIndex >= 0) {
      const column = columnName(decisionIndex);
      const start = `${column}2`;
      const finish = `${column}${matrix.length}`;
      sheet.getRange(`${start}:${finish}`).dataValidation = {
        rule: { type: "list", values: ["accept", "correct", "reject", "defer", "keep_unresolved"] },
      };
    }
  }
}

await fs.mkdir(path.dirname(workbookPath), { recursive: true });
await fs.mkdir(previewDir, { recursive: true });
const exported = await SpreadsheetFile.exportXlsx(workbook);
await exported.save(workbookPath);
if (deliveryPath) {
  await fs.mkdir(path.dirname(deliveryPath), { recursive: true });
  await fs.copyFile(workbookPath, deliveryPath);
}

const inspected = await workbook.inspect({
  kind: "workbook,sheet,formula",
  maxChars: 12000,
  tableMaxRows: 5,
  tableMaxCols: 12,
});
const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 300 },
  summary: "formula error scan",
});

const rendered = [];
for (const [sheetName, sourceRows] of sheets) {
  const keys = [...new Set((sourceRows || []).flatMap((row) => Object.keys(row || {})))];
  const previewRange = `A1:${columnName(Math.max(Math.min(keys.length, 12) - 1, 0))}${Math.min((sourceRows || []).length + 1, 30)}`;
  const preview = await workbook.render({ sheetName, range: previewRange, scale: 0.8, format: "png" });
  const output = path.join(previewDir, `${sheetName}.png`);
  await fs.writeFile(output, new Uint8Array(await preview.arrayBuffer()));
  rendered.push(output);
}

const imported = await SpreadsheetFile.importXlsx(await FileBlob.load(workbookPath));
const importedSheets = JSON.parse((await imported.inspect({ kind: "sheet", include: "id,name", maxChars: 10000 })).ndjson.split("\n").filter(Boolean).at(-1) || "{}");
const humanBlank = (payload.primary_decisions || []).every((row) =>
  ["review_decision", "corrected_target_ids", "replacement_evidence_ids", "reviewer_comment"].every((key) => (row[key] ?? "") === ""),
);
const evidenceIds = new Set((payload.evidence_index || []).map((row) => row.evidence_id));
const referenced = new Set();
for (const key of ["primary_decisions", "samples", "formulation", "procedures", "test_methods", "formal_measurements", "quarantined_measurements", "unresolved_relations", "stage2_unresolved", "completeness_gaps", "all_issues"]) {
  for (const row of payload[key] || []) {
    for (const field of ["evidence_ids", "identity_evidence_ids", "replacement_evidence_ids"]) {
      const value = row[field];
      if (Array.isArray(value)) value.forEach((item) => referenced.add(item));
      if (typeof value === "string") value.split(";").filter((item) => item.startsWith("EVD-")).forEach((item) => referenced.add(item));
    }
  }
}
const missingEvidence = [...referenced].filter((id) => !evidenceIds.has(id)).sort();
const validation = {
  version: "canary-stage4a-read-only-validator-v1",
  valid: humanBlank && missingEvidence.length === 0,
  workbook_path: workbookPath,
  sheet_count: sheets.length,
  required_sheet_count: sheets.length,
  human_fields_blank: humanBlank,
  formula_error_count: errors.ndjson.includes("#REF!") || errors.ndjson.includes("#DIV/0!") || errors.ndjson.includes("#VALUE!") ? 1 : 0,
  evidence_index_count: evidenceIds.size,
  referenced_evidence_count: referenced.size,
  evidence_coverage: `${referenced.size - missingEvidence.length}/${referenced.size}`,
  missing_evidence_ids: missingEvidence,
  rendered_sheet_count: rendered.length,
  imported_inspection: importedSheets,
  inspection_sha256_input: inspected.ndjson.length,
};
if (validation.formula_error_count !== 0) validation.valid = false;
await fs.writeFile(validationPath, `${JSON.stringify(validation, null, 2)}\n`);
if (!validation.valid) throw new Error(`workbook validation failed: ${JSON.stringify(validation)}`);
console.log(JSON.stringify(validation));
