import crypto from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const [configPath, reportPath] = process.argv.slice(2);
if (!configPath || !reportPath) {
  throw new Error("usage: preflight_canary_stage4b_human_roundtrip.mjs CONFIG REPORT");
}
const config = JSON.parse(await fs.readFile(configPath, "utf8"));
const humanColumns = new Set([
  "review_decision",
  "corrected_target_ids",
  "replacement_evidence_ids",
  "reviewer_comment",
]);
const allowedDecisions = new Set(["", "accept", "correct", "reject", "defer", "keep_unresolved"]);

function sha256(bytes) {
  return crypto.createHash("sha256").update(bytes).digest("hex");
}

function valueKey(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function parseIds(value) {
  if (Array.isArray(value)) return value.map(String).filter(Boolean);
  const text = String(value ?? "").trim();
  if (!text) return [];
  if (text.startsWith("[") && text.endsWith("]")) {
    try {
      const parsed = JSON.parse(text);
      if (Array.isArray(parsed)) return parsed.map(String).filter(Boolean);
    } catch {
      // Fall through to explicit separators.
    }
  }
  return text.split(/[;,\n]+/).map((item) => item.trim()).filter(Boolean);
}

function rowsFromSheet(sheet) {
  const used = sheet.getUsedRange(true);
  const values = used?.values ?? [];
  if (!values.length) return { headers: [], rows: [], values: [], formulas: [] };
  const headers = values[0].map((value) => String(value ?? ""));
  const rows = values.slice(1).map((row) => Object.fromEntries(
    headers.map((header, index) => [header, row[index] ?? ""]),
  ));
  return { headers, rows, values, formulas: used?.formulas ?? [] };
}

function formulaKey(formula) {
  return formula === null || formula === undefined ? "" : String(formula);
}

function locatorResolvable(value) {
  if (value && typeof value === "object") return Object.keys(value).length > 0;
  const text = String(value ?? "").trim();
  if (!text || text === "{}" || text === "null") return false;
  try {
    const parsed = JSON.parse(text);
    return parsed && typeof parsed === "object" && Object.keys(parsed).length > 0;
  } catch {
    return text.length > 0;
  }
}

const targetOwner = new Map();
const allowedTargetsByDocument = new Map();
for (const entry of config.workbooks) {
  const packagePayload = JSON.parse(await fs.readFile(entry.stage3b_package, "utf8"));
  const ids = new Set();
  for (const row of packagePayload.samples ?? []) ids.add(String(row.sample_id));
  for (const row of packagePayload.test_methods ?? []) ids.add(String(row.test_method_id));
  for (const row of packagePayload.experiment_series ?? []) ids.add(String(row.series_id));
  allowedTargetsByDocument.set(entry.document_id, ids);
  for (const id of ids) {
    if (targetOwner.has(id) && targetOwner.get(id) !== entry.document_id) {
      throw new Error(`cross-document canonical target collision: ${id}`);
    }
    targetOwner.set(id, entry.document_id);
  }
}

const downloadNames = await fs.readdir(config.download_dir);
const lockFiles = downloadNames.filter((name) => name.startsWith("~$") && name.includes("stage4b1"));
const documentResults = {};

for (const entry of config.workbooks) {
  const issues = [];
  const addIssue = (sheet, row, column, code, message) => issues.push({ sheet, row, column, code, message });
  const filledBytes = await fs.readFile(entry.filled_workbook);
  const referenceBytes = await fs.readFile(entry.reference_workbook);
  const referenceSha = sha256(referenceBytes);
  const filled = await SpreadsheetFile.importXlsx(await FileBlob.load(entry.filled_workbook));
  const reference = await SpreadsheetFile.importXlsx(await FileBlob.load(entry.reference_workbook));
  const referenceValidation = JSON.parse(await fs.readFile(entry.reference_validation, "utf8"));
  if (!referenceValidation.valid) addIssue("__Manifest", 0, "", "reference_validation_invalid", "Stage4B-1 reference workbook is not valid");
  if (referenceValidation.output_workbook_sha256 !== referenceSha) addIssue("__Manifest", 0, "", "reference_sha_mismatch", "Reference workbook SHA does not match its validation artifact");
  const filledSheets = filled.worksheets.items.map((sheet) => sheet.name);
  const referenceSheets = reference.worksheets.items.map((sheet) => sheet.name);
  if (JSON.stringify(filledSheets) !== JSON.stringify(referenceSheets)) {
    addIssue("workbook", 0, "", "sheet_set_changed", `filled=${filledSheets.join("|")} reference=${referenceSheets.join("|")}`);
  }

  for (const sheetName of referenceSheets) {
    let filledSheet;
    try {
      filledSheet = filled.worksheets.getItem(sheetName);
    } catch {
      continue;
    }
    const referenceSheet = reference.worksheets.getItem(sheetName);
    const before = rowsFromSheet(referenceSheet);
    const after = rowsFromSheet(filledSheet);
    if (before.values.length !== after.values.length || (before.values[0]?.length ?? 0) !== (after.values[0]?.length ?? 0)) {
      addIssue(sheetName, 0, "", "used_range_changed", `${before.values.length}x${before.values[0]?.length ?? 0} -> ${after.values.length}x${after.values[0]?.length ?? 0}`);
      continue;
    }
    const humanIndexes = new Set();
    if (sheetName === "Primary_Decisions") {
      before.headers.forEach((header, index) => {
        if (humanColumns.has(header)) humanIndexes.add(index);
      });
    }
    for (let rowIndex = 0; rowIndex < before.values.length; rowIndex += 1) {
      for (let columnIndex = 0; columnIndex < (before.values[rowIndex]?.length ?? 0); columnIndex += 1) {
        const column = before.headers[columnIndex] ?? `col_${columnIndex + 1}`;
        const cellRow = rowIndex + 1;
        if (!(sheetName === "Primary_Decisions" && rowIndex > 0 && humanIndexes.has(columnIndex))) {
          if (valueKey(before.values[rowIndex][columnIndex]) !== valueKey(after.values[rowIndex][columnIndex])) {
            addIssue(sheetName, cellRow, column, "immutable_cell_changed", `${valueKey(before.values[rowIndex][columnIndex])} -> ${valueKey(after.values[rowIndex][columnIndex])}`);
          }
        }
        if (formulaKey(before.formulas[rowIndex]?.[columnIndex]) !== formulaKey(after.formulas[rowIndex]?.[columnIndex])) {
          addIssue(sheetName, cellRow, column, "formula_changed", `${formulaKey(before.formulas[rowIndex]?.[columnIndex])} -> ${formulaKey(after.formulas[rowIndex]?.[columnIndex])}`);
        }
      }
    }
  }

  const primary = rowsFromSheet(filled.worksheets.getItem("Primary_Decisions"));
  const evidence = rowsFromSheet(filled.worksheets.getItem("Evidence_Index"));
  const evidenceById = new Map(evidence.rows.map((row) => [String(row.evidence_id ?? ""), row]));
  const allowedTargets = allowedTargetsByDocument.get(entry.document_id) ?? new Set();
  const decisionCounts = {};
  let changedHumanCellCount = 0;
  const referencePrimary = rowsFromSheet(reference.worksheets.getItem("Primary_Decisions"));
  const referenceById = new Map(referencePrimary.rows.map((row) => [String(row.decision_id), row]));
  for (let index = 0; index < primary.rows.length; index += 1) {
    const row = primary.rows[index];
    const excelRow = index + 2;
    const decisionId = String(row.decision_id ?? "");
    const decision = String(row.review_decision ?? "").trim().toLowerCase();
    decisionCounts[decision || "pending"] = (decisionCounts[decision || "pending"] ?? 0) + 1;
    if (!allowedDecisions.has(decision)) addIssue("Primary_Decisions", excelRow, "review_decision", "invalid_decision", decision);
    const before = referenceById.get(decisionId) ?? {};
    for (const column of humanColumns) {
      if (valueKey(row[column]) !== valueKey(before[column])) changedHumanCellCount += 1;
    }
    const correctedIds = parseIds(row.corrected_target_ids);
    for (const targetId of correctedIds) {
      if (!allowedTargets.has(targetId)) {
        const owner = targetOwner.get(targetId);
        addIssue("Primary_Decisions", excelRow, "corrected_target_ids", owner && owner !== entry.document_id ? "cross_document_target" : "illegal_corrected_target", targetId);
      }
    }
    const replacementEvidence = parseIds(row.replacement_evidence_ids);
    for (const evidenceId of replacementEvidence) {
      const anchor = evidenceById.get(evidenceId);
      if (!anchor) {
        addIssue("Primary_Decisions", excelRow, "replacement_evidence_ids", "replacement_evidence_missing", evidenceId);
      } else {
        const locator = anchor.canonical_locator ?? anchor.locator ?? "";
        if (!locatorResolvable(locator)) addIssue("Primary_Decisions", excelRow, "replacement_evidence_ids", "replacement_evidence_locator_unresolved", evidenceId);
        if (String(anchor.document_id ?? entry.document_id) !== entry.document_id) addIssue("Primary_Decisions", excelRow, "replacement_evidence_ids", "cross_document_evidence", evidenceId);
      }
    }
    if (decision === "correct" && correctedIds.length === 0 && replacementEvidence.length === 0) {
      addIssue("Primary_Decisions", excelRow, "review_decision", "correct_without_correction", decisionId);
    }
  }
  const formulaErrors = await filled.inspect({
    kind: "match",
    searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
    options: { useRegex: true, maxResults: 300 },
    summary: "formula error scan",
  });
  const fatalFormulaErrorCount = ["#REF!", "#DIV/0!", "#VALUE!"].some((value) => (formulaErrors.ndjson ?? "").includes(value)) ? 1 : 0;
  if (fatalFormulaErrorCount) addIssue("workbook", 0, "", "formula_error", "fatal Excel formula error found");

  await fs.mkdir(entry.preview_dir, { recursive: true });
  const rendered = [];
  for (const sheet of filled.worksheets.items) {
    const used = sheet.getUsedRange(true);
    const rowCount = Math.min(used?.rowCount ?? 1, 25);
    const columnCount = Math.min(used?.columnCount ?? 1, 12);
    const preview = await filled.render({ sheetName: sheet.name, range: `A1:${String.fromCharCode(64 + Math.max(columnCount, 1))}${Math.max(rowCount, 1)}`, scale: 0.7, format: "png" });
    const output = path.join(entry.preview_dir, `${sheet.name}.png`);
    await fs.writeFile(output, new Uint8Array(await preview.arrayBuffer()));
    rendered.push(output);
  }
  const result = {
    document_id: entry.document_id,
    filled_workbook: entry.filled_workbook,
    filled_workbook_sha256: sha256(filledBytes),
    reference_workbook_sha256: referenceSha,
    reference_fingerprint_valid: !issues.some((issue) => issue.code.startsWith("reference_")),
    primary_decision_count: primary.rows.length,
    decision_counts: decisionCounts,
    changed_human_cell_count: changedHumanCellCount,
    human_decisions: primary.rows,
    issue_count: issues.length,
    issues,
    rendered_sheet_count: rendered.length,
    formula_error_count: fatalFormulaErrorCount,
    valid: issues.length === 0,
  };
  documentResults[entry.document_id] = result;
}

const report = {
  version: "canary-stage4b-human-roundtrip-preflight-v1",
  status: Object.values(documentResults).every((row) => row.valid) && lockFiles.length === 0 ? "valid" : "invalid",
  valid: Object.values(documentResults).every((row) => row.valid) && lockFiles.length === 0,
  provider_mock_fallback_ocr_added: [0, 0, 0, 0],
  temporary_lock_files: lockFiles,
  documents: documentResults,
};
await fs.mkdir(path.dirname(reportPath), { recursive: true });
await fs.writeFile(reportPath, `${JSON.stringify(report, null, 2)}\n`);
console.log(JSON.stringify(report));
if (!report.valid) process.exitCode = 2;
