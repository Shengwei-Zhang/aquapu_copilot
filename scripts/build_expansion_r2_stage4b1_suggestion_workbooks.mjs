import crypto from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const [configPath] = process.argv.slice(2);
if (!configPath) throw new Error("usage: build_expansion_r2_stage4b1_suggestion_workbooks.mjs CONFIG");
const config = JSON.parse(await fs.readFile(configPath, "utf8"));
const payload = JSON.parse(await fs.readFile(config.payload_path, "utf8"));

const humanColumns = new Set([
  "review_decision",
  "corrected_value",
  "corrected_unit",
  "corrected_sample_id",
  "corrected_field_code",
  "replacement_evidence_ids",
  "reviewer_comment",
]);
const suggestionColumns = [
  "stage4b1_decision_id",
  "stage4b1_llm_status",
  "stage4b1_llm_suggested_decision",
  "stage4b1_llm_suggested_target_ids",
  "stage4b1_llm_suggested_evidence_ids",
  "stage4b1_llm_confidence",
  "stage4b1_llm_reason",
  "stage4b1_llm_review_priority",
  "stage4b1_llm_python_validation_errors",
];

function sha256(bytes) {
  return crypto.createHash("sha256").update(bytes).digest("hex");
}

function scalar(value) {
  if (value === null || value === undefined) return "";
  if (Array.isArray(value)) {
    return value.some((item) => item && typeof item === "object") ? JSON.stringify(value) : value.join(";");
  }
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

function styleHeader(range, fill = "#2F5597") {
  range.format = {
    fill,
    font: { name: "Aptos Display", size: 10, bold: true, color: "#FFFFFF" },
    verticalAlignment: "center",
    wrapText: true,
    borders: { preset: "outside", style: "thin", color: "#0E243E" },
  };
}

const matrixByCandidate = new Map(payload.matrix.map((row) => [String(row.candidate_id), row]));
const suggestionByCandidate = new Map(payload.suggestions.map((row) => [String(row.candidate_id), row]));
const reportSha = sha256(await fs.readFile(config.report_path));
const results = {};

for (const entry of config.workbooks) {
  const sourceBytes = await fs.readFile(entry.source_workbook);
  const sourceSha = sha256(sourceBytes);
  if (sourceSha !== entry.source_sha256) throw new Error(`${entry.document_id}: source workbook SHA changed`);
  const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(entry.source_workbook));
  const evidenceSheet = workbook.worksheets.getItem("Evidence_Index");
  const originalEvidenceRows = rowsFromSheet(evidenceSheet);
  const originalEvidenceIds = new Set(originalEvidenceRows.map((row) => String(row.evidence_id ?? "")));
  const documentReviewRows = payload.review_rows.filter((row) => row.document_id === entry.document_id);
  const additionalEvidence = new Map();
  for (const reviewRow of documentReviewRows) {
    for (const evidence of reviewRow.evidence_projection ?? []) {
      const evidenceId = String(evidence.evidence_id ?? "");
      if (!evidenceId || originalEvidenceIds.has(evidenceId)) continue;
      const locator = evidence.canonical_locator ?? {};
      additionalEvidence.set(evidenceId, {
        evidence_id: evidenceId,
        document_id: entry.document_id,
        page: locator.page ?? locator.source_page ?? "",
        table_id: evidence.table_id ?? locator.source_table_id ?? "",
        cell_ref: (locator.source_cell_ids ?? []).join(";"),
        header_path: "",
        source_quote: evidence.exact_text ?? evidence.source_quote ?? "",
        locator_type: locator.locator_type ?? (evidence.is_table_cell ? "table_cell" : "text_span"),
        parse_method: "stage4b1_pack_bound_evidence_projection",
      });
    }
  }
  if (additionalEvidence.size > 0) {
    const evidenceUsed = evidenceSheet.getUsedRange(true);
    const evidenceHeaders = (evidenceUsed?.values?.[0] ?? []).map((value) => String(value ?? ""));
    const startRow = originalEvidenceRows.length + 2;
    const rows = [...additionalEvidence.values()].sort((a, b) => a.evidence_id.localeCompare(b.evidence_id));
    const values = rows.map((row) => evidenceHeaders.map((header) => scalar(row[header])));
    const endColumn = columnName(evidenceHeaders.length - 1);
    evidenceSheet.getRange(`A${startRow}:${endColumn}${startRow + rows.length - 1}`).values = values;
  }
  const unresolved = workbook.worksheets.getItem("Unresolved_Quarantined");
  const originalRows = rowsFromSheet(unresolved);
  const used = unresolved.getUsedRange(true);
  const originalHeaders = (used?.values?.[0] ?? []).map((value) => String(value ?? ""));
  if (suggestionColumns.some((column) => originalHeaders.includes(column))) {
    throw new Error(`${entry.document_id}: source workbook already contains Stage4B-1 suggestion columns`);
  }
  const start = originalHeaders.length;
  const matrix = [
    suggestionColumns,
    ...originalRows.map((row) => {
      const candidateId = String(row.entity_id ?? "");
      const decision = matrixByCandidate.get(candidateId);
      const suggestion = suggestionByCandidate.get(candidateId);
      if (decision && String(decision.document_id) !== entry.document_id) {
        throw new Error(`${entry.document_id}: cross-document decision ${candidateId}`);
      }
      return [
        decision?.decision_id ?? "",
        suggestion?.llm_status ?? "not_targeted",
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
  const end = start + suggestionColumns.length - 1;
  const endRow = matrix.length;
  const newRange = unresolved.getRange(`${columnName(start)}1:${columnName(end)}${endRow}`);
  newRange.values = matrix;
  newRange.format.wrapText = true;
  newRange.format.verticalAlignment = "top";
  styleHeader(unresolved.getRange(`${columnName(start)}1:${columnName(end)}1`));
  for (let index = start; index <= end; index += 1) {
    unresolved.getRange(`${columnName(index)}1:${columnName(index)}${endRow}`).format.columnWidth = index === start + 6 ? 46 : 22;
  }
  for (let index = 0; index < originalHeaders.length; index += 1) {
    if (humanColumns.has(originalHeaders[index])) {
      unresolved.getRange(`${columnName(index)}2:${columnName(index)}${Math.max(endRow, 2)}`).format.fill = "#FFF2CC";
    }
  }

  const highImpactHeaders = [
    "decision_id",
    "document_id",
    "pack_id",
    "pack_kind",
    "candidate_id",
    "canonical_field_code",
    "raw_value",
    "raw_unit",
    "table_id",
    "header_path",
    "candidate_evidence_count",
    "source_quote",
    "canonical_locator",
    "downstream_impacted_measurement_count",
    "stage3b_terminal_status",
    "llm_status",
    "llm_suggested_decision",
    "llm_suggested_target_ids",
    "llm_suggested_evidence_ids",
    "llm_confidence",
    "llm_reason",
    "llm_review_priority",
    "llm_python_validation_errors",
    "review_decision",
    "corrected_target_ids",
    "replacement_evidence_ids",
    "reviewer_comment",
  ];
  const reviewRows = documentReviewRows;
  const highImpact = workbook.worksheets.add("High_Impact_Review");
  highImpact.showGridLines = false;
  const highImpactValues = [
    highImpactHeaders,
    ...reviewRows.map((row) => highImpactHeaders.map((header) => scalar(row[header]))),
  ];
  const highImpactEndColumn = columnName(highImpactHeaders.length - 1);
  highImpact.getRange(`A1:${highImpactEndColumn}${Math.max(highImpactValues.length, 1)}`).values = highImpactValues;
  styleHeader(highImpact.getRange(`A1:${highImpactEndColumn}1`), "#7030A0");
  highImpact.getRange(`A1:${highImpactEndColumn}${Math.max(highImpactValues.length, 1)}`).format.wrapText = true;
  highImpact.getRange(`A1:${highImpactEndColumn}${Math.max(highImpactValues.length, 1)}`).format.verticalAlignment = "top";
  highImpact.freezePanes.freezeRows(1);
  highImpact.freezePanes.freezeColumns(5);
  for (let index = 0; index < highImpactHeaders.length; index += 1) {
    const header = highImpactHeaders[index];
    let width = 20;
    if (["decision_id", "candidate_id", "pack_id", "canonical_field_code"].includes(header)) width = 31;
    if (["llm_suggested_evidence_ids", "header_path", "canonical_locator"].includes(header)) width = 38;
    if (["source_quote", "llm_reason", "reviewer_comment"].includes(header)) width = 48;
    highImpact.getRange(`${columnName(index)}:${columnName(index)}`).format.columnWidth = width;
    if (["review_decision", "corrected_target_ids", "replacement_evidence_ids", "reviewer_comment"].includes(header)) {
      highImpact.getRange(`${columnName(index)}2:${columnName(index)}${Math.max(highImpactValues.length, 2)}`).format.fill = "#FFF2CC";
    }
  }
  if (reviewRows.length > 0) {
    const reviewDecisionColumn = columnName(highImpactHeaders.indexOf("review_decision"));
    highImpact.getRange(`${reviewDecisionColumn}2:${reviewDecisionColumn}${highImpactValues.length}`).dataValidation = {
      rule: { type: "list", values: ["pending", "accept", "correct", "reject", "defer"] },
    };
  }
  const highImpactDataEnd = highImpactValues.length;
  if (highImpactDataEnd > 1) {
    highImpact.getRange(`A2:${highImpactEndColumn}${highImpactDataEnd}`).format.rowHeight = 72;
  }

  const summary = workbook.worksheets.add("LLM_Review_Summary");
  summary.showGridLines = false;
  const documentSuggestions = payload.suggestions.filter((row) => row.document_id === entry.document_id);
  const summaryRows = [
    ["field", "value"],
    ["document_id", entry.document_id],
    ["source_workbook_sha256", sourceSha],
    ["proposal_sha256", config.proposal_sha256],
    ["request_set_sha256", config.request_set_sha256],
    ["input_freeze_sha256", config.input_freeze_sha256],
    ["llm_review_report_sha256", reportSha],
    ["high_impact_suggestion_count", documentSuggestions.length],
    ["human_columns_mutated", false],
    ["formal_package_mutated", false],
    ["workflow_status", "suggestions_only_awaiting_human_review"],
  ];
  summary.getRange(`A1:B${summaryRows.length}`).values = summaryRows;
  styleHeader(summary.getRange("A1:B1"), "#1F4E78");
  summary.getRange(`A1:B${summaryRows.length}`).format.wrapText = true;
  summary.getRange("A1:A20").format.columnWidth = 30;
  summary.getRange("B1:B20").format.columnWidth = 68;
  summary.freezePanes.freezeRows(1);

  await fs.mkdir(path.dirname(entry.output_workbook), { recursive: true });
  await fs.mkdir(entry.preview_dir, { recursive: true });
  const exported = await SpreadsheetFile.exportXlsx(workbook);
  const temporaryWorkbook = path.join(entry.preview_dir, ".candidate.xlsx");
  await exported.save(temporaryWorkbook);
  const exportedBytes = await fs.readFile(temporaryWorkbook);
  const existingOutput = await fs.readFile(entry.output_workbook).catch(() => null);
  if (existingOutput && sha256(existingOutput) !== sha256(exportedBytes)) {
    throw new Error(`${entry.document_id}: write-once suggestion workbook changed`);
  }
  if (!existingOutput) await fs.copyFile(temporaryWorkbook, entry.output_workbook);
  await fs.mkdir(path.dirname(entry.delivery_workbook), { recursive: true });
  const existingDelivery = await fs.readFile(entry.delivery_workbook).catch(() => null);
  if (existingDelivery && sha256(existingDelivery) !== sha256(exportedBytes)) {
    throw new Error(`${entry.document_id}: write-once delivery workbook changed`);
  }
  if (!existingDelivery) await fs.copyFile(temporaryWorkbook, entry.delivery_workbook);
  await fs.unlink(temporaryWorkbook);

  const outputBytes = await fs.readFile(entry.output_workbook);
  const imported = await SpreadsheetFile.importXlsx(await FileBlob.load(entry.output_workbook));
  const actualRows = rowsFromSheet(imported.worksheets.getItem("Unresolved_Quarantined"));
  const actualHighImpactRows = rowsFromSheet(imported.worksheets.getItem("High_Impact_Review"));
  const evidenceRows = rowsFromSheet(imported.worksheets.getItem("Evidence_Index"));
  const evidenceIds = new Set(evidenceRows.map((row) => String(row.evidence_id ?? "")));
  const errors = [];
  if (actualRows.length !== originalRows.length) errors.push(`row_count:${actualRows.length}/${originalRows.length}`);
  if (actualHighImpactRows.length !== reviewRows.length) errors.push(`high_impact_row_count:${actualHighImpactRows.length}/${reviewRows.length}`);
  const originalById = new Map(originalRows.map((row) => [String(row.entity_id ?? row.review_row_id ?? ""), row]));
  for (const row of actualRows) {
    const rowId = String(row.entity_id ?? row.review_row_id ?? "");
    const before = originalById.get(rowId);
    if (!before) {
      errors.push(`unknown_row:${rowId}`);
      continue;
    }
    for (const header of originalHeaders) {
      if (String(row[header] ?? "") !== String(before[header] ?? "")) errors.push(`immutable_cell_changed:${rowId}:${header}`);
      // Preserve the Stage4A source state byte-for-byte.  Some source rows use
      // the template value "pending"; that is not a human decision and must
      // remain unchanged rather than being rewritten to blank.
    }
    const suggestion = suggestionByCandidate.get(rowId);
    if (suggestion) {
      for (const evidenceId of suggestion.suggested_evidence_ids ?? []) {
        if (!evidenceIds.has(String(evidenceId))) errors.push(`missing_suggested_evidence:${rowId}:${evidenceId}`);
      }
      if (String(row.stage4b1_llm_status ?? "") !== String(suggestion.llm_status)) errors.push(`suggestion_status_mismatch:${rowId}`);
    }
  }
  for (const row of actualHighImpactRows) {
    const candidateId = String(row.candidate_id ?? "");
    const source = reviewRows.find((item) => String(item.candidate_id) === candidateId);
    if (!source) {
      errors.push(`unknown_high_impact_candidate:${candidateId}`);
      continue;
    }
    for (const column of ["review_decision", "corrected_target_ids", "replacement_evidence_ids", "reviewer_comment"]) {
      if (String(row[column] ?? "").trim() !== "") errors.push(`high_impact_human_field_not_blank:${candidateId}:${column}`);
    }
    for (const evidenceId of source.llm_suggested_evidence_ids ?? []) {
      if (!evidenceIds.has(String(evidenceId))) errors.push(`missing_high_impact_evidence:${candidateId}:${evidenceId}`);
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

  const rendered = [];
  for (const sheet of imported.worksheets.items) {
    const range = sheet.getUsedRange(true);
    const rowCount = Math.min(range?.rowCount ?? 1, 18);
    const columnCount = Math.min(range?.columnCount ?? 1, 12);
    const preview = await imported.render({
      sheetName: sheet.name,
      range: `A1:${columnName(Math.max(columnCount - 1, 0))}${Math.max(rowCount, 1)}`,
      scale: 0.7,
      format: "png",
    });
    const previewPath = path.join(entry.preview_dir, `${sheet.name}.png`);
    await fs.writeFile(previewPath, new Uint8Array(await preview.arrayBuffer()));
    rendered.push(previewPath);
  }
  if (reviewRows.length > 0) {
    const focused = await imported.render({
      sheetName: "High_Impact_Review",
      range: `M1:${highImpactEndColumn}${Math.min(reviewRows.length + 1, 10)}`,
      scale: 0.85,
      format: "png",
    });
    const focusedPath = path.join(entry.preview_dir, "High_Impact_Review_Suggestions.png");
    await fs.writeFile(focusedPath, new Uint8Array(await focused.arrayBuffer()));
    rendered.push(focusedPath);
  }
  const validation = {
    version: "production-expansion-r2-stage4b1-suggestion-workbook-validator-v1",
    valid: errors.length === 0,
    document_id: entry.document_id,
    source_workbook_sha256: sourceSha,
    output_workbook_sha256: sha256(outputBytes),
    unresolved_row_count: actualRows.length,
    suggestion_count: documentSuggestions.length,
    high_impact_review_row_count: actualHighImpactRows.length,
    human_fields_blank: !errors.some((value) => value.includes("human_field_not_blank")),
    immutable_columns_valid: !errors.some((value) => value.startsWith("immutable_cell_changed")),
    evidence_index_count: evidenceIds.size,
    suggested_evidence_coverage_complete: !errors.some((value) => value.startsWith("missing_suggested_evidence")),
    fatal_formula_error_count: fatalFormulaErrorCount,
    rendered_sheet_count: rendered.length,
    proposal_sha256: config.proposal_sha256,
    request_set_sha256: config.request_set_sha256,
    errors,
  };
  await fs.writeFile(entry.validation_path, `${JSON.stringify(validation, null, 2)}\n`);
  if (!validation.valid) throw new Error(`${entry.document_id}: ${JSON.stringify(validation)}`);
  results[entry.document_id] = validation;
}

console.log(JSON.stringify({ valid: Object.values(results).every((row) => row.valid), workbooks: results }));
