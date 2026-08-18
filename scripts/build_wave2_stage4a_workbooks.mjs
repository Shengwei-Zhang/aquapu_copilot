import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

function excelColumn(index) {
  let value = index + 1;
  let result = "";
  while (value > 0) {
    const remainder = (value - 1) % 26;
    result = String.fromCharCode(65 + remainder) + result;
    value = Math.floor((value - 1) / 26);
  }
  return result;
}

function safeCell(value) {
  if (value === null || value === undefined) return "";
  if (Array.isArray(value) || typeof value === "object") {
    return JSON.stringify(value);
  }
  if (typeof value === "string" && /^[=+\-@]/.test(value)) return `'${value}`;
  return value;
}

function matrix(headers, rows) {
  return [headers, ...rows.map((row) => headers.map((header) => safeCell(row[header])))];
}

for (const payloadPath of process.argv.slice(2)) {
  const payload = JSON.parse(await fs.readFile(payloadPath, "utf8"));
  const workbook = Workbook.create();
  const entitySheets = new Set([
    "Samples",
    "Formulation",
    "Procedures",
    "Test_Methods",
    "Measurements",
    "Derived_Features",
    "Unresolved_Quarantined",
  ]);
  let sheetIndex = 0;
  for (const sheetName of payload.sheet_order) {
    const sheet = workbook.worksheets.add(sheetName);
    sheet.showGridLines = false;
    let headers;
    let rows;
    if (sheetName === "__Manifest") {
      headers = ["key", "value"];
      rows = Object.entries(payload.manifest).map(([key, value]) => ({
        key,
        value: key === "generated_at" ? `generated-at:${value}` : value,
      }));
    } else {
      headers = payload.headers[sheetName];
      rows = payload.sheets[sheetName] || [];
    }
    const values = matrix(headers, rows);
    const endColumn = excelColumn(headers.length - 1);
    const endRow = values.length;
    const used = sheet.getRange(`A1:${endColumn}${endRow}`);
    used.values = values;
    sheet.getRange(`A1:${endColumn}1`).format = {
      fill: "#1F4E78",
      font: { bold: true, color: "#FFFFFF" },
      wrapText: true,
      verticalAlignment: "center",
    };
    sheet.getRange(`A1:${endColumn}${endRow}`).format.borders = {
      preset: "inside",
      style: "thin",
      color: "#D9E2F3",
    };
    if (endRow > 1) {
      sheet.getRange(`A2:${endColumn}${endRow}`).format = {
        wrapText: true,
        verticalAlignment: "top",
      };
      const tableName = `T${sheetIndex}_${sheetName}`.replace(/[^A-Za-z0-9_]/g, "_");
      const table = sheet.tables.add(`A1:${endColumn}${endRow}`, true, tableName);
      table.style = "TableStyleMedium2";
      table.showBandedColumns = false;
      table.showFilterButton = true;
    }
    sheet.freezePanes.freezeRows(1);
    used.format.autofitColumns();
    used.format.autofitRows();
    for (let column = 0; column < headers.length; column += 1) {
      const header = headers[column];
      let width = 18;
      if (["source_quote", "reviewer_comment", "evidence_ids", "issue_codes"].includes(header)) width = 42;
      if (["review_row_id", "entity_id", "canonical_field_code"].includes(header)) width = 32;
      sheet.getRange(`${excelColumn(column)}:${excelColumn(column)}`).format.columnWidth = width;
    }
    if (entitySheets.has(sheetName) && headers.includes("review_decision")) {
      const column = excelColumn(headers.indexOf("review_decision"));
      sheet.getRange(`${column}2:${column}${Math.max(endRow, 500)}`).dataValidation = {
        rule: { type: "list", values: ["pending", "accept", "correct", "reject", "defer"] },
      };
    }
    if (sheetName === "Missing_Facts") {
      const disposition = excelColumn(headers.indexOf("disposition"));
      sheet.getRange(`${disposition}2:${disposition}500`).dataValidation = {
        rule: { type: "list", values: ["report_missing", "add_candidate", "defer"] },
      };
      const entity = excelColumn(headers.indexOf("entity_type"));
      sheet.getRange(`${entity}2:${entity}500`).dataValidation = {
        rule: { type: "list", values: ["sample", "formulation_fact", "procedure_step", "test_method", "measurement"] },
      };
    }
    sheetIndex += 1;
  }
  await fs.mkdir(path.dirname(payload.workbook_path), { recursive: true });
  const output = await SpreadsheetFile.exportXlsx(workbook);
  await output.save(payload.workbook_path);
  await fs.mkdir(payload.preview_dir, { recursive: true });
  const verification = { sheets: {}, formula_errors: "" };
  for (const sheetName of payload.sheet_order) {
    const inspection = await workbook.inspect({
      kind: "region",
      sheetId: sheetName,
      range: "A1:H12",
      maxChars: 1800,
    });
    verification.sheets[sheetName] = inspection.ndjson;
    const preview = await workbook.render({
      sheetName,
      range: "A1:H12",
      scale: 0.7,
      format: "png",
    });
    await fs.writeFile(
      path.join(payload.preview_dir, `${String(sheetIndex).padStart(2, "0")}_${sheetName}.png`),
      new Uint8Array(await preview.arrayBuffer()),
    );
  }
  const formulaErrors = await workbook.inspect({
    kind: "match",
    searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
    options: { useRegex: true, maxResults: 300 },
    summary: "final formula error scan",
  });
  verification.formula_errors = formulaErrors.ndjson;
  await fs.writeFile(
    path.join(payload.preview_dir, "visual_verification.json"),
    JSON.stringify(verification, null, 2),
  );
}
