import fs from "node:fs/promises";
import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const basePath = "/Users/zhangsw/Downloads/LIT-F565FED81802_review (5).xlsx";
const reviewedPath = "/Users/zhangsw/Downloads/LIT-F565FED81802_reviewed_by_ChatGPT.xlsx";
const tempDir = "/private/tmp/codex-review-fix-01a09f7c";
const intermediatePath = `${tempDir}/artifact_reviewed_intermediate.xlsx`;
const entitySheets = [
  "Samples",
  "Formulation",
  "Procedures",
  "Test_Methods",
  "Measurements",
  "Derived_Features",
];
const reviewerColumns = [
  "review_decision",
  "corrected_value",
  "corrected_unit",
  "corrected_sample_id",
  "corrected_field_code",
  "replacement_evidence_ids",
  "reviewer_comment",
];
const repairedRowId = "RR-3E9027232274F866";
const repairedEvidenceId = "EVD-53792011A0AB5B9377FE";

await fs.mkdir(tempDir, { recursive: true });
const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(basePath));
const reviewed = await SpreadsheetFile.importXlsx(await FileBlob.load(reviewedPath));

for (const sheetName of entitySheets) {
  const baseSheet = workbook.worksheets.getItem(sheetName);
  const reviewedSheet = reviewed.worksheets.getItem(sheetName);
  const baseValues = baseSheet.getUsedRange().values;
  const reviewedValues = reviewedSheet.getUsedRange().values;
  if (baseValues.length <= 1) continue;

  const baseHeaders = baseValues[0].map((value) => String(value ?? ""));
  const reviewedHeaders = reviewedValues[0].map((value) => String(value ?? ""));
  const baseIndex = Object.fromEntries(baseHeaders.map((name, index) => [name, index]));
  const reviewedIndex = Object.fromEntries(reviewedHeaders.map((name, index) => [name, index]));
  const reviewedById = new Map(
    reviewedValues
      .slice(1)
      .filter((row) => row[reviewedIndex.review_row_id])
      .map((row) => [String(row[reviewedIndex.review_row_id]), row]),
  );

  const outputRows = [];
  for (const baseRow of baseValues.slice(1)) {
    const reviewRowId = String(baseRow[baseIndex.review_row_id] ?? "");
    if (!reviewRowId) {
      outputRows.push(reviewerColumns.map((column) => baseRow[baseIndex[column]] ?? null));
      continue;
    }
    const sourceRow = reviewedById.get(reviewRowId);
    if (!sourceRow) throw new Error(`Missing reviewed row ${sheetName}:${reviewRowId}`);
    const outputRow = reviewerColumns.map((column) => {
      const value = sourceRow[reviewedIndex[column]];
      return value === "" || value === undefined ? null : value;
    });
    if (reviewRowId === repairedRowId) {
      outputRow[reviewerColumns.indexOf("replacement_evidence_ids")] = repairedEvidenceId;
    }
    outputRows.push(outputRow);
  }
  baseSheet.getRange(`V2:AB${baseValues.length}`).values = outputRows;
}

const baseMissing = workbook.worksheets.getItem("Missing_Facts");
const reviewedMissing = reviewed.worksheets.getItem("Missing_Facts");
const missingRows = reviewedMissing
  .getUsedRange()
  .values.slice(1)
  .filter((row) => row.some((value) => value !== null && value !== undefined && value !== ""))
  .map((row) => row.map((value) => (value === "" || value === undefined ? null : value)));
if (missingRows.length) {
  baseMissing.getRange(`A2:O${missingRows.length + 1}`).values = missingRows;
}

workbook.recalculate();
for (const [sheetName, range] of [
  ["Samples", "V1:AB15"],
  ["Formulation", "V1:AB14"],
  ["Test_Methods", "V1:AB4"],
  ["Missing_Facts", `A1:O${missingRows.length + 1}`],
]) {
  const inspection = await workbook.inspect({
    kind: "table",
    range: `${sheetName}!${range}`,
    include: "values,formulas",
    tableMaxRows: 20,
    tableMaxCols: 7,
    maxChars: 12000,
  });
  console.log(inspection.ndjson);
  const preview = await workbook.render({ sheetName, range, scale: 1.5, format: "png" });
  await fs.writeFile(
    `${tempDir}/review_${sheetName}.png`,
    new Uint8Array(await preview.arrayBuffer()),
  );
}
const formulaErrors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 300 },
  summary: "final formula error scan",
});
console.log(formulaErrors.ndjson);

const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(intermediatePath);
console.log(JSON.stringify({ intermediatePath }));
