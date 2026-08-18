import fs from "node:fs/promises";
import path from "node:path";

const artifactToolPath = process.env.AQUAPU_ARTIFACT_TOOL_PATH;
if (!artifactToolPath) {
  throw new Error("AQUAPU_ARTIFACT_TOOL_PATH is required");
}
const { FileBlob, SpreadsheetFile } = await import(artifactToolPath);

const [workbookPath, outputDir] = process.argv.slice(2);
if (!workbookPath || !outputDir) {
  throw new Error("usage: inspect_patent_stage4a_roundtrip.mjs WORKBOOK OUTPUT_DIR");
}

const input = await FileBlob.load(workbookPath);
const workbook = await SpreadsheetFile.importXlsx(input);
await fs.mkdir(outputDir, { recursive: true });

const summary = await workbook.inspect({
  kind: "workbook,sheet,table,formula",
  maxChars: 16000,
  tableMaxRows: 5,
  tableMaxCols: 10,
  tableMaxCellChars: 100,
});
await fs.writeFile(
  path.join(outputDir, "workbook_inspect.ndjson"),
  typeof summary === "string" ? summary : summary.ndjson,
  "utf8",
);

const formulaErrors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 300 },
  summary: "round-trip preflight formula error scan",
});
await fs.writeFile(
  path.join(outputDir, "formula_error_scan.ndjson"),
  typeof formulaErrors === "string" ? formulaErrors : formulaErrors.ndjson,
  "utf8",
);

const sheetSummary = await workbook.inspect({
  kind: "sheet",
  include: "id,name",
  maxChars: 8000,
});
await fs.writeFile(
  path.join(outputDir, "sheet_summary.ndjson"),
  typeof sheetSummary === "string" ? sheetSummary : sheetSummary.ndjson,
  "utf8",
);

const sheetNames = [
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
for (const sheetName of sheetNames) {
  const sheet = workbook.worksheets.getItem(sheetName);
  const used = sheet.getUsedRange(true);
  const preview = await workbook.render({
    sheetName,
    range: used.address,
    autoCrop: "all",
    scale: 0.75,
    format: "png",
  });
  const bytes = new Uint8Array(await preview.arrayBuffer());
  await fs.writeFile(path.join(outputDir, `${sheetName}.png`), bytes);
}

console.log(
  JSON.stringify({
    workbookPath,
    sheetCount: sheetNames.length + 1,
    renderedVisibleSheetCount: sheetNames.length,
    providerCalls: 0,
  }),
);
