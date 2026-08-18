import fs from "node:fs/promises";
import path from "node:path";

const artifactToolPath = process.env.AQUAPU_ARTIFACT_TOOL_PATH;
if (!artifactToolPath) {
  throw new Error("AQUAPU_ARTIFACT_TOOL_PATH is required");
}
const { SpreadsheetFile, Workbook } = await import(artifactToolPath);

const [payloadPath, workbookPath, previewDir] = process.argv.slice(2);
if (!payloadPath || !workbookPath || !previewDir) {
  throw new Error("usage: build_stage4a_artifact_tool.mjs PAYLOAD WORKBOOK PREVIEW_DIR");
}

const payload = JSON.parse(await fs.readFile(payloadPath, "utf8"));
const workbook = Workbook.create();
const entitySheets = new Set(payload.entity_sheets);
const readOnlySheets = new Set(payload.read_only_sheets);
const humanColumns = new Set(payload.human_columns ?? [
  "review_decision",
  "corrected_value",
  "corrected_unit",
  "corrected_sample_id",
  "corrected_field_code",
  "replacement_evidence_ids",
  "reviewer_comment",
]);
const llmColumns = new Set([
  "llm_suggested_decision",
  "llm_suggested_corrected_value",
  "llm_suggested_corrected_unit",
  "llm_suggested_corrected_field_code",
  "llm_suggested_evidence_ids",
  "llm_suggestion_reason",
  "llm_suggestion_confidence",
  "llm_suggestion_risk_flags",
  "llm_suggestion_status",
]);

function excelColumn(index) {
  let value = index + 1;
  let out = "";
  while (value > 0) {
    const rem = (value - 1) % 26;
    out = String.fromCharCode(65 + rem) + out;
    value = Math.floor((value - 1) / 26);
  }
  return out;
}

function safeValue(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "number" || typeof value === "boolean") return value;
  const text = String(value);
  if (text.startsWith("'")) return text;
  const stripped = text.trimStart();
  if (["=", "+", "-", "@"].some((prefix) => stripped.startsWith(prefix))) {
    return `'${text}`;
  }
  return text;
}

function stableValue(value) {
  if (Array.isArray(value)) {
    return value.map(stableValue);
  }
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value)
        .sort(([left], [right]) => left.localeCompare(right))
        .map(([key, item]) => [key, stableValue(item)]),
    );
  }
  return value;
}

function tableName(index, sheetName) {
  const safe = sheetName.replace(/[^A-Za-z0-9]/g, "").slice(0, 18) || "Sheet";
  return `T${index + 1}${safe}`;
}

const patentSheetOrder = [
  "Patent_Overview",
  "Samples",
  "Formulation",
  "Inheritance_Relations",
  "Procedure_Assignment",
  "Test_Methods",
  "Quarantined_Measurements",
  "Missing_Table_Evidence",
  "Evidence_Review_Issues",
  "Derived_Feature_Assessment",
  "Evidence_Index",
  "Provenance",
  "Read_Me",
];
const sheetOrder =
  payload.manifest?.workbook_profile === "patent-stage4a-review-v1"
    ? patentSheetOrder
    : Object.keys(payload.sheets);
for (const name of sheetOrder) {
  workbook.worksheets.add(name);
}
workbook.worksheets.add("__Manifest");

for (const [sheetIndex, name] of sheetOrder.entries()) {
  const sheet = workbook.worksheets.getItem(name);
  const headers = payload.headers[name] ?? [];
  const rows = payload.sheets[name] ?? [];
  const matrix = [
    headers.map(safeValue),
    ...rows.map((row) => headers.map((header) => safeValue(row[header]))),
  ];
  if (matrix.length === 1 && name === "Missing_Facts") {
    for (let index = 0; index < 20; index += 1) {
      matrix.push(headers.map(() => ""));
    }
  }
  const rowCount = Math.max(matrix.length, 1);
  const columnCount = Math.max(headers.length, 1);
  const usedRange = sheet.getRangeByIndexes(0, 0, rowCount, columnCount);
  usedRange.values = matrix;
  sheet.showGridLines = false;
  sheet.freezePanes.freezeRows(1);
  usedRange.format.wrapText = true;
  usedRange.format.verticalAlignment = "top";
  usedRange.format.borders = {
    preset: "all",
    style: "thin",
    color: "#D9E2F3",
  };
  const headerRange = sheet.getRangeByIndexes(0, 0, 1, columnCount);
  headerRange.format.fill = "#1F4E78";
  headerRange.format.font = { bold: true, color: "#FFFFFF" };
  headerRange.format.rowHeight = 26;
  if (rowCount > 1) {
    const dataRows = sheet.getRangeByIndexes(1, 0, rowCount - 1, columnCount);
    dataRows.format.rowHeight = ["Review_Summary", "Field_Dictionary"].includes(name)
      ? 24
      : ["Evidence_Index", "Unresolved_Relations"].includes(name)
        ? 60
        : 42;
  }

  if (rowCount > 1) {
    sheet.tables.add(
      `A1:${excelColumn(columnCount - 1)}${rowCount}`,
      true,
      tableName(sheetIndex, name),
    );
  }
  for (let column = 0; column < columnCount; column += 1) {
    const header = headers[column] ?? "";
    const columnRange = sheet.getRangeByIndexes(0, column, rowCount, 1);
    let width = 18;
    if (
      [
        "review_row_id",
        "entity_id",
        "candidate_id",
        "evidence_ids",
        "replacement_evidence_ids",
        "source_quote",
        "reviewer_comment",
        "reason",
        "header_path",
        "issue_codes",
      ].includes(header)
    ) {
      width = 38;
    } else if (["canonical_field_code", "relative_source_path"].includes(header)) {
      width = 32;
    }
    columnRange.format.columnWidth = width;
    if (rowCount > 1) {
      const dataRange = sheet.getRangeByIndexes(1, column, rowCount - 1, 1);
      if (readOnlySheets.has(name)) {
        dataRange.format.fill = "#F2F2F2";
      } else if (humanColumns.has(header) || name === "Missing_Facts") {
        dataRange.format.fill = "#FFF2CC";
      } else if (llmColumns.has(header)) {
        dataRange.format.fill = "#DDEBF7";
      } else if (entitySheets.has(name)) {
        dataRange.format.fill = "#F2F2F2";
      }
    }
  }
  const validationLists = payload.validation_lists?.[name] ?? {};
  for (const [header, values] of Object.entries(validationLists)) {
    if (!headers.includes(header)) continue;
    const column = headers.indexOf(header);
    sheet
      .getRangeByIndexes(1, column, Math.max(rowCount - 1, 1), 1)
      .dataValidation = {
      rule: { type: "list", values },
    };
  }
  if (
    entitySheets.has(name) &&
    headers.includes("review_decision") &&
    !Object.hasOwn(validationLists, "review_decision")
  ) {
    const decisionColumn = headers.indexOf("review_decision");
    sheet
      .getRangeByIndexes(1, decisionColumn, Math.max(rowCount - 1, 1), 1)
      .dataValidation = {
      rule: {
        type: "list",
        values: ["pending", "accept", "correct", "reject", "defer"],
      },
    };
  }
  if (name === "Missing_Facts") {
    const dispositionColumn = headers.indexOf("disposition");
    const entityColumn = headers.indexOf("entity_type");
    sheet
      .getRangeByIndexes(1, dispositionColumn, Math.max(rowCount - 1, 20), 1)
      .dataValidation = {
      rule: {
        type: "list",
        values: ["report_missing", "add_candidate", "defer"],
      },
    };
    sheet
      .getRangeByIndexes(1, entityColumn, Math.max(rowCount - 1, 20), 1)
      .dataValidation = {
      rule: {
        type: "list",
        values: [
          "sample",
          "formulation_fact",
          "procedure_step",
          "test_method",
          "measurement",
        ],
      },
    };
  }
}

const manifestSheet = workbook.worksheets.getItem("__Manifest");
const manifestRows = [
  ["key", "value"],
  ...Object.entries(payload.manifest).map(([key, value]) => [
    key,
    typeof value === "object" && value !== null
      ? JSON.stringify(stableValue(value))
      : safeValue(value),
  ]),
];
manifestSheet
  .getRangeByIndexes(0, 0, manifestRows.length, 2)
  .values = manifestRows;
manifestSheet.showGridLines = false;
manifestSheet.freezePanes.freezeRows(1);
manifestSheet.getRange("A1:B1").format.fill = "#1F4E78";
manifestSheet.getRange("A1:B1").format.font = { bold: true, color: "#FFFFFF" };
manifestSheet.getRange(`A1:B${manifestRows.length}`).format.wrapText = true;
manifestSheet.getRange(`A1:A${manifestRows.length}`).format.columnWidth = 38;
manifestSheet.getRange(`B1:B${manifestRows.length}`).format.columnWidth = 85;
manifestSheet.visibility = "hidden";

await fs.mkdir(path.dirname(workbookPath), { recursive: true });
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(workbookPath);

const inspection = await workbook.inspect({
  kind: "workbook,sheet,table,formula",
  maxChars: 12000,
  tableMaxRows: 4,
  tableMaxCols: 8,
  tableMaxCellChars: 80,
});
await fs.writeFile(
  `${workbookPath}.inspect.ndjson`,
  typeof inspection === "string" ? inspection : inspection.ndjson,
  "utf8",
);

await fs.mkdir(previewDir, { recursive: true });
for (const name of sheetOrder) {
  const headers = payload.headers[name] ?? [];
  const previewRows = Math.min((payload.sheets[name] ?? []).length + 1, 20);
  const previewColumns = Math.min(Math.max(headers.length, 1), 12);
  const range = `A1:${excelColumn(previewColumns - 1)}${Math.max(previewRows, 2)}`;
  const preview = await workbook.render({
    sheetName: name,
    range,
    autoCrop: "all",
    scale: 1,
    format: "png",
  });
  const bytes = new Uint8Array(await preview.arrayBuffer());
  const safeName = name.replace(/[^A-Za-z0-9_-]/g, "_");
  await fs.writeFile(path.join(previewDir, `${safeName}.png`), bytes);
}

console.log(
  JSON.stringify({
    workbookPath,
    sheetCount: sheetOrder.length + 1,
    renderedVisibleSheetCount: sheetOrder.length,
    providerCalls: 0,
  }),
);
