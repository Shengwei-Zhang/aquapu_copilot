import fs from "node:fs/promises";
import path from "node:path";

const artifactToolPath = process.env.AQUAPU_ARTIFACT_TOOL_PATH;
if (!artifactToolPath) {
  throw new Error("AQUAPU_ARTIFACT_TOOL_PATH is required");
}
const { Workbook } = await import(artifactToolPath);

const [payloadPath, outputDir] = process.argv.slice(2);
if (!payloadPath || !outputDir) {
  throw new Error("usage: build_scale_readiness_csvs.mjs PAYLOAD OUTPUT_DIR");
}

function csvCell(value) {
  if (value === null || value === undefined) return "";
  let text;
  if (typeof value === "object") text = JSON.stringify(value);
  else text = String(value);
  if (["=", "+", "-", "@"].some((prefix) => text.trimStart().startsWith(prefix))) {
    text = `'${text}`;
  }
  return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

const payload = JSON.parse(await fs.readFile(payloadPath, "utf8"));
await fs.mkdir(outputDir, { recursive: true });
const validation = {};
for (const [filename, rows] of Object.entries(payload)) {
  const headers = rows.length ? Object.keys(rows[0]) : [];
  const matrix = [headers, ...rows.map((row) => headers.map((header) => row[header]))];
  const csvText = `${matrix.map((row) => row.map(csvCell).join(",")).join("\n")}\n`;
  const workbook = await Workbook.fromCSV(csvText, { sheetName: "Data" });
  const inspected = await workbook.inspect({
    kind: "region",
    sheetId: "Data",
    range: `A1:${String.fromCharCode(64 + Math.max(headers.length, 1))}${Math.max(matrix.length, 1)}`,
    maxChars: 1200,
  });
  if (!inspected || headers.length === 0) {
    throw new Error(`artifact-tool CSV validation failed for ${filename}`);
  }
  await fs.writeFile(path.join(outputDir, filename), csvText, "utf8");
  validation[filename] = {
    row_count: rows.length,
    column_count: headers.length,
    artifact_tool_import_valid: true,
  };
}
await fs.writeFile(
  path.join(outputDir, "csv_artifact_validation.json"),
  `${JSON.stringify(validation, null, 2)}\n`,
  "utf8",
);
