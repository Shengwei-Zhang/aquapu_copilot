import crypto from "node:crypto";
import fs from "node:fs/promises";

import JSZip from "jszip";

const [originalPath, decisionAuditPath, outputPath, auditPath] = process.argv.slice(2);
if (!originalPath || !decisionAuditPath || !outputPath || !auditPath) {
  throw new Error(
    "usage: stitch-review <original.xlsx> <artifact-decision-audit.json> <output.xlsx> <audit.json>",
  );
}

const originalBytes = await fs.readFile(originalPath);
const decisionAuditBytes = await fs.readFile(decisionAuditPath);
const decisionAudit = JSON.parse(decisionAuditBytes.toString("utf8"));
const originalZip = await JSZip.loadAsync(originalBytes);

const sheetNumbers = {
  Samples: 3,
  Formulation: 4,
  Procedures: 5,
  Test_Methods: 6,
  Measurements: 7,
  Derived_Features: 8,
};
const humanColumns = {
  review_decision: "V",
  corrected_value: "W",
  corrected_unit: "X",
  corrected_sample_id: "Y",
  corrected_field_code: "Z",
  replacement_evidence_ids: "AA",
  reviewer_comment: "AB",
};

function sha256(bytes) {
  return crypto.createHash("sha256").update(bytes).digest("hex");
}

function escapeXml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function replaceCellValue(xml, ref, value) {
  const pattern = new RegExp(
    `<c\\b([^>]*\\br="${ref}"[^>]*)(?:\\/>|>[\\s\\S]*?<\\/c>)`,
  );
  const match = xml.match(pattern);
  if (!match) throw new Error(`Original workbook is missing styled review cell ${ref}`);
  let attributes = match[1]
    .replace(/\s+t="[^"]*"/g, "")
    .replace(/\s*\/$/, "")
    .trimEnd();
  attributes = attributes ? `${attributes} t="inlineStr"` : ` r="${ref}" t="inlineStr"`;
  const replacement = `<c${attributes.startsWith(" ") ? "" : " "}${attributes}><is><t xml:space="preserve">${escapeXml(value)}</t></is></c>`;
  return xml.replace(pattern, replacement);
}

let patchedCellCount = 0;
const patchedCells = [];
const rowsBySheet = Map.groupBy(decisionAudit.rows ?? [], (row) => row.sheet);
for (const [sheetName, sheetNumber] of Object.entries(sheetNumbers)) {
  const sheetPath = `xl/worksheets/sheet${sheetNumber}.xml`;
  const originalFile = originalZip.file(sheetPath);
  if (!originalFile) throw new Error(`Missing worksheet XML: ${sheetPath}`);
  let originalXml = await originalFile.async("string");
  for (const row of rowsBySheet.get(sheetName) ?? []) {
    for (const [field, column] of Object.entries(humanColumns)) {
      const value = row.human_fields?.[field];
      if (value === null || value === undefined || value === "") continue;
      const ref = `${column}${row.excel_row}`;
      originalXml = replaceCellValue(originalXml, ref, value);
      patchedCellCount += 1;
      patchedCells.push({ sheet: sheetName, ref, field, value });
    }
  }
  originalZip.file(sheetPath, originalXml);
}

const outputBytes = await originalZip.generateAsync({
  type: "nodebuffer",
  compression: "DEFLATE",
  compressionOptions: { level: 6 },
});
await fs.writeFile(outputPath, outputBytes);
await fs.writeFile(
  auditPath,
  `${JSON.stringify(
    {
      original_path: originalPath,
      artifact_decision_audit_path: decisionAuditPath,
      output_path: outputPath,
      original_sha256: sha256(originalBytes),
      artifact_decision_audit_sha256: sha256(decisionAuditBytes),
      output_sha256: sha256(outputBytes),
      patched_cell_count: patchedCellCount,
      patched_cells: patchedCells,
      preservation_strategy:
        "Only non-empty V:AB human-review fields from the artifact-tool-authored decision audit were written into the original OOXML worksheets; all other original ZIP members and worksheet XML were retained.",
    },
    null,
    2,
  )}\n`,
  "utf8",
);

console.log(
  JSON.stringify({
    outputPath,
    patchedCellCount,
    outputSha256: sha256(outputBytes),
  }),
);
