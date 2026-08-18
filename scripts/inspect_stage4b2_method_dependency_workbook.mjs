import fs from "node:fs/promises";
import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const [referencePath, filledPath, outputJson, previewDir] = process.argv.slice(2);
if (!referencePath || !filledPath || !outputJson || !previewDir) {
  throw new Error(
    "usage: inspect-stage4b2 <reference.xlsx> <filled.xlsx> <output.json> <preview-dir>",
  );
}

async function importWorkbook(path) {
  const blob = await FileBlob.load(path);
  return SpreadsheetFile.importXlsx(blob);
}

function workbookValues(workbook) {
  const result = {};
  for (const sheet of workbook.worksheets.items) {
    const used = sheet.getUsedRange();
    result[sheet.name] = {
      address: used.address,
      values: used.values,
      formulas: used.formulas,
    };
  }
  return result;
}

const reference = await importWorkbook(referencePath);
const filled = await importWorkbook(filledPath);
const referenceValues = workbookValues(reference);
const filledValues = workbookValues(filled);
const cellAddress = (rowIndex, columnIndex) => {
  let number = columnIndex + 1;
  let letters = "";
  while (number > 0) {
    number -= 1;
    letters = String.fromCharCode(65 + (number % 26)) + letters;
    number = Math.floor(number / 26);
  }
  return `${letters}${rowIndex + 1}`;
};
const differences = [];
for (const sheetName of new Set([
  ...Object.keys(referenceValues),
  ...Object.keys(filledValues),
])) {
  const beforeRows = referenceValues[sheetName]?.values ?? [];
  const afterRows = filledValues[sheetName]?.values ?? [];
  const rowCount = Math.max(beforeRows.length, afterRows.length);
  const columnCount = Math.max(
    ...beforeRows.map((row) => row.length),
    ...afterRows.map((row) => row.length),
    0,
  );
  for (let row = 0; row < rowCount; row += 1) {
    for (let column = 0; column < columnCount; column += 1) {
      const before = beforeRows[row]?.[column] ?? null;
      const after = afterRows[row]?.[column] ?? null;
      if (JSON.stringify(before) !== JSON.stringify(after)) {
        differences.push({
          sheet: sheetName,
          cell: cellAddress(row, column),
          before,
          after,
        });
      }
    }
  }
}
const output = {
  reference: referenceValues,
  filled: filledValues,
  differences,
};

await fs.mkdir(previewDir, { recursive: true });
for (const sheet of filled.worksheets.items) {
  const rendered = await filled.render({
    sheetName: sheet.name,
    autoCrop: "all",
    scale: sheet.name === "Method_Dependency_Review" ? 0.7 : 1,
    format: "png",
  });
  await fs.writeFile(
    `${previewDir}/${sheet.name}.png`,
    new Uint8Array(await rendered.arrayBuffer()),
  );
}

const errors = await filled.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 300 },
  summary: "Filled Stage4B2 formula error scan",
});
await fs.writeFile(`${previewDir}/formula_errors.ndjson`, errors.ndjson, "utf8");
await fs.writeFile(outputJson, JSON.stringify(output), "utf8");
console.log(
  JSON.stringify({
    referenceSheets: reference.worksheets.items.map((sheet) => sheet.name),
    filledSheets: filled.worksheets.items.map((sheet) => sheet.name),
    outputJson,
    previewDir,
    differenceCount: differences.length,
  }),
);
