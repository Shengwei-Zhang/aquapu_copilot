import fs from "node:fs/promises";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const [payloadPath, outputPath, previewDir] = process.argv.slice(2);
if (!payloadPath || !outputPath || !previewDir) {
  throw new Error("usage: builder <payload.json> <output.xlsx> <preview-dir>");
}

const payload = JSON.parse(await fs.readFile(payloadPath, "utf8"));
const workbook = Workbook.create();

const navy = "#17365D";
const teal = "#0F6B78";
const paleBlue = "#D9EAF7";
const paleYellow = "#FFF2CC";
const paleGreen = "#E2F0D9";
const paleRed = "#FCE4D6";
const lightGray = "#E7E6E6";
const darkText = "#1F2937";
const white = "#FFFFFF";

function styleTitle(sheet, range) {
  sheet.getRange(range).format = {
    fill: navy,
    font: { bold: true, color: white, size: 14 },
    verticalAlignment: "center",
  };
}

function styleHeaders(sheet, range) {
  sheet.getRange(range).format = {
    fill: teal,
    font: { bold: true, color: white },
    wrapText: true,
    verticalAlignment: "center",
    borders: { preset: "outside", style: "thin", color: "#A6A6A6" },
  };
}

function styleBody(sheet, range) {
  sheet.getRange(range).format = {
    font: { color: darkText, size: 9 },
    verticalAlignment: "top",
    wrapText: true,
  };
}

const summary = workbook.worksheets.add("Review_Summary");
summary.showGridLines = false;
summary.getRange("A1:F1").merge();
summary.getRange("A1").values = [[
  "THS-EF260825E03E — Stage 4B-2 TestMethod Dependency Review",
]];
styleTitle(summary, "A1:F1");
summary.getRange("A1:F1").format.rowHeight = 28;
summary.getRange("A3:B12").values = [
  ["Metric", "Value"],
  ["Dependency conflicts", 16],
  ["Python exact replacements", 0],
  ["Python unique-compatible candidates", 3],
  ["Provider-reviewed no-candidate rows", 13],
  ["LLM unresolved suggestions", 13],
  ["Current dependency gate", "blocked — awaiting round-2 human resolution"],
  ["Formal Measurements before import", 0],
  ["Stage 4B-2 decisions imported", 0],
  ["Prior human decisions mutated", false],
];
styleHeaders(summary, "A3:B3");
styleBody(summary, "A4:B12");
summary.getRange("A14:F19").values = [
  ["Instructions", null, null, null, null, null],
  ["1", "Review all 16 conflicts. Round-1 Measurement and TestMethod decisions are read-only.", null, null, null, null],
  ["2", "Choose relink_method, restore_test_method, reject_measurement, or defer.", null, null, null, null],
  ["3", "relink_method requires replacement_test_method_id from Accepted_Methods.", null, null, null, null],
  ["4", "restore_test_method requires the original method ID and supporting replacement evidence.", null, null, null, null],
  ["5", "Do not edit source values, evidence, Python/LLM suggestions, or round-1 decisions.", null, null, null, null],
];
summary.getRange("A14:F14").merge();
summary.getRange("A14").format = {
  fill: paleBlue,
  font: { bold: true, color: navy },
};
for (let row = 15; row <= 19; row += 1) {
  summary.getRange(`B${row}:F${row}`).merge();
}
styleBody(summary, "A15:F19");
summary.getRange("A:A").format.columnWidth = 24;
summary.getRange("B:B").format.columnWidth = 44;
summary.getRange("C:F").format.columnWidth = 14;
summary.freezePanes.freezeRows(1);

const review = workbook.worksheets.add("Method_Dependency_Review");
review.showGridLines = false;
const reviewHeaders = [
  "measurement_id",
  "property_code",
  "raw_value",
  "raw_unit",
  "normalized_value",
  "normalized_unit",
  "sample_id",
  "sample_human_decision",
  "measurement_human_decision_round1",
  "original_test_method_id",
  "original_method_human_decision_round1",
  "original_method_reviewer_comment",
  "original_method_identity",
  "measurement_evidence_ids",
  "original_method_evidence_ids",
  "python_classification",
  "python_exact_replacement_suggestion",
  "python_unique_compatible_candidate",
  "candidate_comparison_summary",
  "llm_suggested_resolution",
  "llm_suggested_test_method_id",
  "llm_suggested_evidence_ids",
  "llm_reason",
  "llm_confidence",
  "llm_status",
  "downstream_derived_feature_impact",
  "dependency_issue_code",
  "resolution_decision",
  "replacement_test_method_id",
  "replacement_evidence_ids",
  "reviewer_comment",
];
const reviewValues = payload.conflicts.map((row) =>
  reviewHeaders.map((header) => row[header] ?? null),
);
review.getRangeByIndexes(0, 0, 1, reviewHeaders.length).values = [reviewHeaders];
review.getRangeByIndexes(1, 0, reviewValues.length, reviewHeaders.length).values =
  reviewValues;
styleHeaders(review, `A1:AE1`);
styleBody(review, `A2:AE${reviewValues.length + 1}`);
review.getRange(`A1:AE${reviewValues.length + 1}`).format.borders = {
  insideHorizontal: { style: "thin", color: "#D9E1F2" },
  bottom: { style: "thin", color: "#A6A6A6" },
};
review.getRange(`H2:K${reviewValues.length + 1}`).format.fill = lightGray;
review.getRange(`P2:S${reviewValues.length + 1}`).format.fill = paleBlue;
review.getRange(`T2:Y${reviewValues.length + 1}`).format.fill = paleGreen;
review.getRange(`AB2:AE${reviewValues.length + 1}`).format.fill = paleYellow;
review.getRange(`AA2:AA${reviewValues.length + 1}`).format.fill = paleRed;
review.getRange(`X2:X${reviewValues.length + 1}`).format.numberFormat = "0.00";
review.getRange(`AB2:AB${reviewValues.length + 1}`).dataValidation = {
  rule: {
    type: "list",
    values: [
      "relink_method",
      "restore_test_method",
      "reject_measurement",
      "defer",
    ],
  },
};
const methodIds = [
  ...new Set([
    ...payload.accepted_methods.map((row) => row.test_method_id),
    ...payload.conflicts.map((row) => row.original_test_method_id),
  ]),
];
review.getRange(`AC2:AC${reviewValues.length + 1}`).dataValidation = {
  rule: { type: "list", values: methodIds },
};
review.tables.add(
  `A1:AE${reviewValues.length + 1}`,
  true,
  "MethodDependencyReviewTable",
);
review.freezePanes.freezeRows(1);
review.freezePanes.freezeColumns(2);
for (const column of ["A", "B", "G", "J", "P", "Q", "R", "T", "U", "X", "Y", "AA", "AB", "AC"]) {
  review.getRange(`${column}:${column}`).format.columnWidth = 18;
}
for (const column of ["C", "D", "E", "F", "H", "I", "K"]) {
  review.getRange(`${column}:${column}`).format.columnWidth = 13;
}
for (const column of ["L", "M", "N", "O", "S", "V", "W", "Z", "AD", "AE"]) {
  review.getRange(`${column}:${column}`).format.columnWidth = 34;
}
review.getRange(`A2:AE${reviewValues.length + 1}`).format.rowHeight = 72;

const methods = workbook.worksheets.add("Accepted_Methods");
methods.showGridLines = false;
const methodHeaders = [
  "test_method_id",
  "property_code",
  "property_name",
  "conditioning_state",
  "conditioning_medium",
  "conditioning_duration",
  "substrate_pair",
  "test_rate",
  "peel_angle",
  "temperature",
  "standard",
  "evidence_ids",
  "human_decision",
];
methods.getRangeByIndexes(0, 0, 1, methodHeaders.length).values = [methodHeaders];
methods.getRangeByIndexes(
  1,
  0,
  payload.accepted_methods.length,
  methodHeaders.length,
).values = payload.accepted_methods.map((row) =>
  methodHeaders.map((header) => row[header] ?? null),
);
styleHeaders(methods, "A1:M1");
styleBody(methods, `A2:M${payload.accepted_methods.length + 1}`);
methods.getRange(`A1:M${payload.accepted_methods.length + 1}`).format.borders = {
  insideHorizontal: { style: "thin", color: "#D9E1F2" },
};
methods.tables.add(
  `A1:M${payload.accepted_methods.length + 1}`,
  true,
  "AcceptedMethodsTable",
);
methods.freezePanes.freezeRows(1);
methods.getRange("A:B").format.columnWidth = 24;
methods.getRange("C:M").format.columnWidth = 20;
methods.getRange("L:L").format.columnWidth = 42;

const evidence = workbook.worksheets.add("Evidence_Index");
evidence.showGridLines = false;
const evidenceHeaders = [
  "evidence_id",
  "document_id",
  "page",
  "table_id",
  "cell_ref",
  "header_path",
  "source_quote",
  "locator_type",
  "parse_method",
  "index_status",
];
evidence.getRangeByIndexes(0, 0, 1, evidenceHeaders.length).values = [
  evidenceHeaders,
];
evidence.getRangeByIndexes(
  1,
  0,
  payload.evidence_index.length,
  evidenceHeaders.length,
).values = payload.evidence_index.map((row) =>
  evidenceHeaders.map((header) => row[header] ?? null),
);
styleHeaders(evidence, "A1:J1");
styleBody(evidence, `A2:J${payload.evidence_index.length + 1}`);
evidence.tables.add(
  `A1:J${payload.evidence_index.length + 1}`,
  true,
  "Stage4B2EvidenceTable",
);
evidence.freezePanes.freezeRows(1);
evidence.getRange("A:B").format.columnWidth = 26;
evidence.getRange("C:F").format.columnWidth = 16;
evidence.getRange("G:G").format.columnWidth = 70;
evidence.getRange("H:J").format.columnWidth = 18;
evidence.getRange(`A2:J${payload.evidence_index.length + 1}`).format.rowHeight =
  48;

const manifest = workbook.worksheets.add("__Manifest");
manifest.showGridLines = false;
const manifestRows = Object.entries(payload.manifest).map(([key, value]) => [
  key,
  value && typeof value === "object"
    ? JSON.stringify(value)
    : value,
]);
manifest.getRange("A1:B1").values = [["key", "value"]];
manifest.getRangeByIndexes(1, 0, manifestRows.length, 2).values = manifestRows;
styleHeaders(manifest, "A1:B1");
styleBody(manifest, `A2:B${manifestRows.length + 1}`);
manifest.getRange("A:A").format.columnWidth = 42;
manifest.getRange("B:B").format.columnWidth = 90;
manifest.freezePanes.freezeRows(1);

await fs.mkdir(previewDir, { recursive: true });
for (const [sheetName, range] of [
  ["Review_Summary", "A1:F19"],
  ["Method_Dependency_Review", "A1:AE17"],
  ["Accepted_Methods", "A1:M8"],
  ["Evidence_Index", "A1:J20"],
  ["__Manifest", "A1:B20"],
]) {
  const preview = await workbook.render({
    sheetName,
    range,
    scale: sheetName === "Method_Dependency_Review" ? 0.7 : 1,
    format: "png",
  });
  await fs.writeFile(
    `${previewDir}/${sheetName}.png`,
    new Uint8Array(await preview.arrayBuffer()),
  );
}

const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 300 },
  summary: "Stage4B2 formula error scan",
});
await fs.writeFile(`${previewDir}/formula_errors.ndjson`, errors.ndjson, "utf8");

const compact = await workbook.inspect({
  kind: "table",
  range: "Method_Dependency_Review!A1:AE5",
  include: "values,formulas",
  tableMaxRows: 5,
  tableMaxCols: 31,
});
await fs.writeFile(`${previewDir}/inspect.ndjson`, compact.ndjson, "utf8");

await fs.mkdir(outputPath.slice(0, outputPath.lastIndexOf("/")), {
  recursive: true,
});
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputPath);
console.log(
  JSON.stringify({
    outputPath,
    conflictRows: payload.conflicts.length,
    evidenceRows: payload.evidence_index.length,
    previewDir,
  }),
);
