import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const [configPath] = process.argv.slice(2);
if (!configPath) throw new Error("usage: render_canary_stage4b1_suggestion_columns.mjs CONFIG");
const config = JSON.parse(await fs.readFile(configPath, "utf8"));
for (const entry of config.workbooks) {
  const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(entry.output_workbook));
  const primary = workbook.worksheets.getItem("Primary_Decisions");
  const used = primary.getUsedRange(true);
  const lastRow = Math.min(used?.rowCount ?? 1, 30);
  const preview = await workbook.render({
    sheetName: "Primary_Decisions",
    range: `M1:U${lastRow}`,
    scale: 0.8,
    format: "png",
  });
  const output = path.join(entry.preview_dir, "Primary_Decisions_LLM.png");
  await fs.writeFile(output, new Uint8Array(await preview.arrayBuffer()));
}
