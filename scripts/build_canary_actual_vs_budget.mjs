import fs from "node:fs/promises";
import path from "node:path";

const artifactToolPath = process.env.AQUAPU_ARTIFACT_TOOL_PATH;
if (!artifactToolPath) {
  throw new Error("AQUAPU_ARTIFACT_TOOL_PATH is required");
}
const { Workbook } = await import(artifactToolPath);

const [payloadPath, outputPath] = process.argv.slice(2);
if (!payloadPath || !outputPath) {
  throw new Error("usage: build_canary_actual_vs_budget.mjs PAYLOAD OUTPUT_CSV");
}

function csvCell(value) {
  if (value === null || value === undefined) return "";
  const text = String(value);
  const safe = ["=", "+", "-", "@"].some((prefix) =>
    text.trimStart().startsWith(prefix),
  )
    ? `'${text}`
    : text;
  return /[",\r\n]/.test(safe) ? `"${safe.replaceAll('"', '""')}"` : safe;
}

const payload = JSON.parse(await fs.readFile(payloadPath, "utf8"));
const rows = payload.rows;
if (!Array.isArray(rows) || rows.length === 0) {
  throw new Error("canary rows must be a non-empty array");
}
const headers = Object.keys(rows[0]);
const matrix = [headers, ...rows.map((row) => headers.map((header) => row[header]))];
const csvText = `${matrix.map((row) => row.map(csvCell).join(",")).join("\n")}\n`;
const workbook = await Workbook.fromCSV(csvText, { sheetName: "Canary Actual vs Budget" });
const columnName = (index) => {
  let name = "";
  for (let value = index; value > 0; value = Math.floor((value - 1) / 26)) {
    name = String.fromCharCode(65 + ((value - 1) % 26)) + name;
  }
  return name;
};
const inspected = await workbook.inspect({
  kind: "region",
  sheetId: "Canary Actual vs Budget",
  range: `A1:${columnName(headers.length)}${matrix.length}`,
  maxChars: 3000,
});
if (!inspected) {
  throw new Error("artifact-tool CSV validation failed");
}
await fs.mkdir(path.dirname(outputPath), { recursive: true });
await fs.writeFile(outputPath, csvText, "utf8");
await fs.writeFile(
  `${outputPath}.artifact_validation.json`,
  `${JSON.stringify(
    {
      valid: true,
      artifact_tool_import_valid: true,
      row_count: rows.length,
      column_count: headers.length,
      output_path: outputPath,
    },
    null,
    2,
  )}\n`,
  "utf8",
);
