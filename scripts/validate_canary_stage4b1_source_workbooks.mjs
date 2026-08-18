import crypto from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const [configPath, outputPath] = process.argv.slice(2);
if (!configPath || !outputPath) {
  throw new Error("usage: validate_canary_stage4b1_source_workbooks.mjs CONFIG OUTPUT");
}

const config = JSON.parse(await fs.readFile(configPath, "utf8"));
const humanColumns = new Set([
  "review_decision",
  "corrected_target_ids",
  "replacement_evidence_ids",
  "reviewer_comment",
]);

function sha256(bytes) {
  return crypto.createHash("sha256").update(bytes).digest("hex");
}

function scalar(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "object") return JSON.stringify(value);
  return value;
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

const results = {};
for (const entry of config.workbooks) {
  const sourceBytes = await fs.readFile(entry.workbook_path);
  const workbookSha = sha256(sourceBytes);
  const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(entry.workbook_path));
  const payload = JSON.parse(await fs.readFile(entry.payload_path, "utf8"));
  const primarySheet = workbook.worksheets.getItem("Primary_Decisions");
  const manifestSheet = workbook.worksheets.getItem("__Manifest");
  const evidenceSheet = workbook.worksheets.getItem("Evidence_Index");
  const actualRows = rowsFromSheet(primarySheet);
  const expectedRows = payload.primary_decisions ?? [];
  const manifestRows = rowsFromSheet(manifestSheet);
  const evidenceRows = rowsFromSheet(evidenceSheet);
  const errors = [];
  if (actualRows.length !== expectedRows.length) {
    errors.push(`primary_row_count:${actualRows.length}/${expectedRows.length}`);
  }
  const expectedById = new Map(expectedRows.map((row) => [String(row.decision_id), row]));
  const seen = new Set();
  for (const row of actualRows) {
    const decisionId = String(row.decision_id ?? "");
    if (!decisionId || seen.has(decisionId)) errors.push(`duplicate_or_blank_decision:${decisionId}`);
    seen.add(decisionId);
    const expected = expectedById.get(decisionId);
    if (!expected) {
      errors.push(`unknown_decision:${decisionId}`);
      continue;
    }
    for (const [key, value] of Object.entries(expected)) {
      const actual = row[key] ?? "";
      if (humanColumns.has(key)) {
        if (String(actual).trim() !== "") errors.push(`human_field_not_blank:${decisionId}:${key}`);
      } else if (String(actual) !== String(scalar(value))) {
        errors.push(`immutable_cell_changed:${decisionId}:${key}`);
      }
    }
  }
  const formulaErrors = await workbook.inspect({
    kind: "match",
    searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
    options: { useRegex: true, maxResults: 300 },
    summary: "formula error scan",
  });
  const formulaText = formulaErrors.ndjson ?? "";
  const literalEvidenceFormulaCompatibility = (payload.evidence_index ?? []).filter(
    (row) => String(row.exact_source_quote ?? "").startsWith("="),
  );
  const formulaErrorCount = (
    formulaText.includes("#REF!")
    || formulaText.includes("#DIV/0!")
    || formulaText.includes("#VALUE!")
  ) ? 1 : 0;
  if (formulaErrorCount) errors.push(`formula_errors:${formulaErrorCount}`);
  const manifest = manifestRows[0] ?? {};
  for (const [key, value] of Object.entries(payload.manifest ?? {})) {
    if (String(manifest[key] ?? "") !== String(scalar(value))) errors.push(`fingerprint_mismatch:${key}`);
  }
  const priorValidation = JSON.parse(await fs.readFile(entry.validation_path, "utf8"));
  if (!priorValidation.valid || priorValidation.human_fields_blank !== true || priorValidation.formula_error_count !== 0) {
    errors.push("prior_read_only_validation_invalid");
  }
  if ((priorValidation.missing_evidence_ids ?? []).length) errors.push("evidence_index_missing_ids");
  results[entry.document_id] = {
    workbook_path: entry.workbook_path,
    workbook_sha256: workbookSha,
    expected_sha256: entry.expected_sha256,
    sha_matches: workbookSha === entry.expected_sha256,
    fingerprint_valid: !errors.some((error) => error.startsWith("fingerprint_mismatch")),
    primary_decision_count: actualRows.length,
    immutable_columns_valid: !errors.some((error) => error.startsWith("immutable_cell_changed")),
    human_fields_blank: !errors.some((error) => error.startsWith("human_field_not_blank")),
    formula_error_count: formulaErrorCount,
    literal_evidence_formula_compatibility_count: literalEvidenceFormulaCompatibility.length,
    literal_evidence_formula_compatibility_ids: literalEvidenceFormulaCompatibility.map((row) => row.evidence_id),
    evidence_index_count: evidenceRows.length,
    prior_evidence_coverage: priorValidation.evidence_coverage,
    errors,
    valid: workbookSha === entry.expected_sha256 && errors.length === 0,
  };
}

const documentIds = Object.keys(results).filter((id) => id !== "CANARY-AGGREGATE");
const documentDecisionCount = documentIds.reduce((sum, id) => sum + results[id].primary_decision_count, 0);
const aggregateCount = results["CANARY-AGGREGATE"]?.primary_decision_count ?? -1;
const report = {
  version: "canary-stage4b1-source-workbook-preflight-v1",
  valid: Object.values(results).every((result) => result.valid) && aggregateCount === documentDecisionCount,
  aggregate_not_submitted_to_provider: true,
  aggregate_decisions_equal_document_union: aggregateCount === documentDecisionCount,
  document_decision_count: documentDecisionCount,
  aggregate_decision_count: aggregateCount,
  workbooks: results,
};
await fs.mkdir(path.dirname(outputPath), { recursive: true });
await fs.writeFile(outputPath, `${JSON.stringify(report, null, 2)}\n`, "utf8");
if (!report.valid) process.exitCode = 2;
