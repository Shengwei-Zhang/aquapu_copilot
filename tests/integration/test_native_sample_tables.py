"""End-to-end comparison against the printed grid in the local DDI/IPDI paper."""

import json
from pathlib import Path

import pytest

from backend.core.config import Settings
from backend.domain.literature_v2 import CorpusManifestEntry
from backend.services.literature.corpus_manifest import write_manifest
from backend.services.literature.stage2_pipeline import Stage2PipelineService
from backend.services.literature.stage3a_pipeline import (
    Stage3APipelineService,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3b_pipeline import Stage3BPipelineService

PAPER = Path("data/real_data/literature/DDI_IPDI型水性聚氨酯胶黏剂的合成及性能研究_李鋆.pdf")
SOURCE_SHA = "f66c749fa762175dc75c5508229c5ebd60d0e81d7d8850802d699dff105bcc49"


@pytest.mark.artifact_data(str(PAPER))
def test_published_sample_table_cells_match_pdf(tmp_path: Path) -> None:
    source = PAPER.resolve()
    entry = CorpusManifestEntry(
        document_id="LIT-F66C749FA762",
        original_file_name=source.name,
        relative_path=source.name,
        sha256=SOURCE_SHA,
        file_size_bytes=source.stat().st_size,
        language="zh",
        document_type="journal_article",
        source_format="pdf",
    )
    manifest = tmp_path / "manifest.csv"
    write_manifest(manifest, [entry])
    settings = Settings(
        _env_file=None,
        literature_v2_corpus_root=source.parent,
        literature_v2_parsed_root=tmp_path / "parsed",
        literature_v2_stage2_root=tmp_path / "stage2",
        literature_v2_stage3a_root=tmp_path / "stage3a",
        literature_v2_stage3b_root=tmp_path / "stage3b",
    )
    stage2 = Stage2PipelineService(settings).run(
        manifest_path=manifest,
        document_id=entry.document_id,
        mode="mock-local",
        stop_after="classification",
    )
    stage3 = Stage3APipelineService(settings).run(
        document_id=entry.document_id, mode="mock-local", stage2_dir=stage2.output_dir
    )
    assert validate_stage3a_artifact_set(stage3.output_dir)["valid"]
    records = [
        json.loads(line)
        for line in (stage3.output_dir / "extraction_candidates.jsonl").read_text().splitlines()
    ]
    measurements = [r["raw_payload"] for r in records if r["candidate_type"] == "measurement"]
    # Table 3, PDF p. 3. Values and precision transcribed independently from the page.
    expected = {
        "WPU1": ("30.70", "73.02", "74.24"),
        "WPU2": ("29.64", "86.75", "62.65"),
        "WPU3": ("31.32", "70.10", "84.41"),
        "WPU4": ("28.52", "81.43", "78.11"),
        "WPU5": ("22.85", "134.1", "47.39"),
        "WPU6": ("22.07", "126.2", "26.65"),
    }
    properties = ("dispersion.solids_content", "dispersion.particle_size", "dispersion.viscosity")
    units = ("%", "nm", "mPa·s")
    assert len(measurements) == 18
    assert {
        (p["local_sample_ref"], p["canonical_property_code"], p["raw_unit"]): p["raw_value"]
        for p in measurements
    } == {
        (sample, prop, unit): value
        for sample, values in expected.items()
        for prop, unit, value in zip(properties, units, values, strict=True)
    }
    tables = [
        json.loads(line)
        for line in (stage2.output_dir / "table_semantics.jsonl").read_text().splitlines()
    ]
    (table3,) = [t for t in tables if t["caption"].startswith("表3")]
    assert table3["pdf_page_index"] == 2
    cells = {c["evidence_id"]: c for c in table3["physical_cells"]}
    for payload in measurements:
        (value,) = (cells[key] for key in payload["cell_evidence_ids"])
        (row,) = (cells[key] for key in payload["row_header_evidence_ids"])
        (header,) = (cells[key] for key in payload["column_header_evidence_ids"])
        assert value["bbox"] and row["row_index"] == value["row_index"]
        assert row["raw_text"] == payload["local_sample_ref"]
        assert header["column_index"] == value["column_index"]
        assert value["raw_text"].replace(" ", "") == payload["raw_value"]

    ratios = {
        r["raw_payload"]["local_sample_ref"]: r["raw_payload"]["raw_value"].replace(" ", "")
        for r in records
        if r["candidate_type"] == "formulation_fact"
        and any("质量比" in s for s in r["raw_payload"]["header_path"])
    }
    assert list(ratios.get(s) for s in expected) == ["0∶1", "1∶3", "1∶2", "1∶1", "2∶1", "3∶1"]

    resolved = Stage3BPipelineService(settings).run(
        document_id=entry.document_id,
        mode="mock-local",
        stage2_dir=stage2.output_dir,
        stage3a_dir=stage3.output_dir,
    )
    package = json.loads((resolved.output_dir / "resolved_document_package.json").read_text())
    names = {s["sample_id"]: s["sample_code"] for s in package["samples"]}
    anchors = {a["evidence_id"] for a in package["evidence_anchors"]}
    by_sample = {code: {} for code in expected}
    for fact in package["formulation_facts"]:
        identity = fact.get("chemical_identity")
        if not identity:
            continue
        assert identity["verification_evidence_ids"]
        assert set(identity["verification_evidence_ids"]) <= anchors
        material = fact["material_name_raw"].split()[0]
        by_sample[names[fact["sample_id"]]][material] = fact
    for facts in by_sample.values():
        assert {k: f["chemical_identity"]["pubchem_cid"] for k, f in facts.items()} == {
            "IPDI": 169132,
            "DMPA": 78501,
            "EDA": 3301,
            "BDO": 8064,
            "TEA": 8471,
            "DDI": None,
            "PTMEG": None,
        }
        assert facts["DDI"]["chemical_identity"]["smiles"] is None
        assert facts["PTMEG"]["chemical_identity"]["number_average_molar_mass_g_mol"] == 2000
        assert facts["TEA"]["raw_unit"] == "mL"
    assert by_sample["WPU4"]["DDI"]["raw_value"] == "12.09"
    assert by_sample["WPU6"]["DDI"]["raw_value"] == "23.43"
