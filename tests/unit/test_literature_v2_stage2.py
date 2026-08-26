"""Synthetic Stage 2 profiling, chunking, and safety tests."""

import json
from pathlib import Path

import pytest
from docx import Document
from pydantic import ValidationError

from backend.core.config import Settings
from backend.domain.literature_v2 import (
    ChunkCategory,
    ChunkClassification,
    ChunkClassificationBatch,
    CorpusManifestEntry,
    DocumentLanguage,
    DocumentType,
    ManifestStatus,
    SectionMapEntry,
    SectionRole,
    SourceFormat,
    SourceTable,
    Stage2ChunkingConfig,
    Stage2DocumentProfile,
    StructureAwareChunk,
    TableCandidateType,
    TableSemanticClassification,
    TableSemanticClassificationBatch,
)
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.base import ProviderCallMetrics
from backend.llm.budget import BudgetedRoutedProvider, ProviderBudgetExceeded
from backend.llm.routing.executor import RoutedExecutor
from backend.llm.routing.models import ModelTier, TaskContext, ThinkingMode
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.corpus_manifest import write_manifest
from backend.services.literature.parsers.base import sha256_file
from backend.services.literature.stage2_pipeline import (
    Stage2BlockedError,
    Stage2PipelineService,
    _all_evidence_ids,
    _bound_profile_response_model,
    _close_profile_evidence,
    _complete_missing_table_semantics,
    _quarantine_invalid_chunk_classification_evidence,
    _quarantine_invalid_table_semantics,
    _unresolved_oversized_chunk_classification,
    _validate_profile_evidence,
    validate_chunk_classification_batch,
    validate_stage2_artifact_set,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_oversized_single_chunk_is_preserved_as_explicit_unresolved() -> None:
    chunk = StructureAwareChunk(
        chunk_id="CHK-OVERSIZED",
        document_id="DOC",
        source_hash="a" * 64,
        text="完整不可拆分上下文",
        token_estimate=50_000,
        section_roles=[SectionRole.AMBIGUOUS],
        source_table_ids=["TBL-1"],
        evidence_ids=["EVD-1"],
    )

    result = _unresolved_oversized_chunk_classification(chunk)

    assert result.chunk_id == chunk.chunk_id
    assert result.relevant is True
    assert result.categories == [ChunkCategory.AMBIGUOUS]
    assert result.confidence == 0.0
    assert result.requires_table_context is True
    assert result.evidence_ids == chunk.evidence_ids


def test_out_of_pack_chunk_evidence_is_isolated_without_borrowing() -> None:
    chunks = [
        StructureAwareChunk(
            chunk_id="CHK-1",
            document_id="DOC",
            source_hash="a" * 64,
            text="chunk one",
            token_estimate=2,
            section_roles=[SectionRole.AMBIGUOUS],
            evidence_ids=["EVD-1"],
        ),
        StructureAwareChunk(
            chunk_id="CHK-2",
            document_id="DOC",
            source_hash="a" * 64,
            text="chunk two",
            token_estimate=2,
            section_roles=[SectionRole.AMBIGUOUS],
            evidence_ids=["EVD-2"],
        ),
    ]
    response = ChunkClassificationBatch(
        results=[
            ChunkClassification(
                chunk_id="CHK-1",
                relevant=True,
                categories=[ChunkCategory.MEASUREMENT],
                confidence=0.9,
                reason="valid",
                evidence_ids=["EVD-1"],
            ),
            ChunkClassification(
                chunk_id="CHK-2",
                relevant=True,
                categories=[ChunkCategory.MEASUREMENT],
                confidence=0.9,
                reason="invalid borrowed evidence",
                evidence_ids=["EVD-1"],
            ),
        ]
    )

    normalized = _quarantine_invalid_chunk_classification_evidence(chunks, response)

    assert normalized.results[0] == response.results[0]
    assert normalized.results[1].categories == [ChunkCategory.AMBIGUOUS]
    assert normalized.results[1].confidence == 0.0
    assert normalized.results[1].evidence_ids == ["EVD-2"]
    assert "outside this chunk's frozen evidence pack" in normalized.results[1].reason
    assert validate_chunk_classification_batch(chunks, normalized) == []


def _profile_payload() -> dict[str, object]:
    resolved = lambda value: {  # noqa: E731
        "value": value,
        "unresolved": False,
        "evidence_ids": ["EVD-1"],
    }
    return {
        "document_id": "DOC",
        "source_hash": "a" * 64,
        "document_type": resolved("journal_article"),
        "primary_language": resolved("en"),
        "title": resolved("Title"),
        "authors_or_inventors": resolved(["Author"]),
        "year": resolved(2026),
        "doi_or_patent_number": {
            "value": None,
            "unresolved": True,
            "evidence_ids": [],
        },
        "journal_institution_or_assignee": resolved("Journal"),
        "document_relationship": resolved("main_article"),
        "likely_experimental_regions": resolved(["Experimental"]),
        "ambiguous_section_titles": {
            "value": None,
            "unresolved": True,
            "evidence_ids": [],
        },
    }


def test_profile_null_without_evidence_is_explicit_unresolved() -> None:
    payload = _profile_payload()
    payload["ambiguous_section_titles"] = {
        "value": None,
        "unresolved": False,
        "evidence_ids": [],
    }
    profile = Stage2DocumentProfile.model_validate(payload)
    assert profile.ambiguous_section_titles.value is None
    assert profile.ambiguous_section_titles.unresolved is True


@pytest.mark.parametrize(
    ("frozen_type", "expected"),
    [
        (DocumentType.MASTER_THESIS, "master_thesis"),
        (DocumentType.DOCTORAL_THESIS, "doctoral_thesis"),
    ],
)
def test_generic_thesis_profile_alias_binds_only_to_frozen_subtype(
    frozen_type: DocumentType,
    expected: str,
) -> None:
    payload = _profile_payload()
    payload["document_type"] = {
        "value": "thesis",
        "unresolved": False,
        "evidence_ids": ["EVD-1"],
    }
    original = json.loads(json.dumps(payload))

    response_model = _bound_profile_response_model(frozen_type)
    profile = response_model.model_validate(payload)

    assert profile.document_type.value == expected
    assert payload == original
    assert response_model.model_json_schema() == Stage2DocumentProfile.model_json_schema()


@pytest.mark.parametrize("alias", ["Thesis", " thesis ", "degree_thesis"])
def test_profile_document_type_alias_rejects_non_exact_variants(alias: str) -> None:
    payload = _profile_payload()
    payload["document_type"] = {
        "value": alias,
        "unresolved": False,
        "evidence_ids": ["EVD-1"],
    }

    with pytest.raises(ValidationError, match="document_type must resolve"):
        _bound_profile_response_model(DocumentType.MASTER_THESIS).model_validate(payload)


def test_generic_thesis_alias_is_rejected_for_non_thesis_frozen_type() -> None:
    payload = _profile_payload()
    payload["document_type"] = {
        "value": "thesis",
        "unresolved": False,
        "evidence_ids": ["EVD-1"],
    }

    with pytest.raises(ValidationError, match="document_type must resolve"):
        _bound_profile_response_model(DocumentType.JOURNAL_ARTICLE).model_validate(payload)


def test_budget_exhaustion_retains_profile_and_is_resumable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, manifest, document_id = _workspace(
        tmp_path,
        "# Experimental\n\nWPU-A was synthesized and tested.",
        document_type=DocumentType.MASTER_THESIS,
        language=DocumentLanguage.EN,
    )
    service = Stage2PipelineService(settings)

    def exhaust_budget(*_args: object, **_kwargs: object) -> object:
        raise ProviderBudgetExceeded(
            "remaining output budget cannot preserve frozen max_tokens"
        )

    monkeypatch.setattr(service, "_map_sections", exhaust_budget)
    result = service.run(
        manifest_path=manifest,
        document_id=document_id,
        mode="mock-local",
        stop_after="classification",
    )

    profile_path = result.output_dir / "document_profile.json"
    checkpoint = json.loads(
        (result.output_dir / "stage2_checkpoint.json").read_text(encoding="utf-8")
    )
    validation = validate_stage2_artifact_set(result.output_dir)

    assert result.report.status == "failed"
    assert profile_path.is_file()
    assert checkpoint["completed_stage"] == "interrupted"
    assert checkpoint["artifacts"]["document_profile"]["path"] == profile_path.name
    assert validation["valid"] is False
    assert validation["status"] == "budget_blocked"
    assert "ProviderBudgetExceeded" in validation["issues"][0]


def test_profile_scalar_list_fields_are_wrapped_without_rewriting_text() -> None:
    payload = _profile_payload()
    payload["likely_experimental_regions"] = {
        "value": "实验部分",
        "unresolved": False,
        "evidence_ids": ["EVD-1"],
    }
    profile = Stage2DocumentProfile.model_validate(payload)
    assert profile.likely_experimental_regions.value == ["实验部分"]


def test_profile_evidence_closure_retains_pack_bound_citations(
    tmp_path: Path,
) -> None:
    settings, manifest, document_id = _workspace(
        tmp_path,
        "# Experimental\n\nWPU-A was synthesized and tested.",
        document_type=DocumentType.MASTER_THESIS,
        language=DocumentLanguage.EN,
    )
    service = Stage2PipelineService(settings)
    entry, _ = service._source_entry(manifest, document_id)  # noqa: SLF001
    artifact = service._load_or_parse(entry)  # noqa: SLF001
    known_evidence = _all_evidence_ids(artifact)[0]
    payload = _profile_payload()
    for field in payload.values():
        if isinstance(field, dict) and field.get("evidence_ids"):
            field["evidence_ids"] = [known_evidence]
    payload["ambiguous_section_titles"] = {
        "value": ["Experimental"],
        "unresolved": False,
        "evidence_ids": [known_evidence, "EVD-OUT-OF-PACK"],
    }
    profile = Stage2DocumentProfile.model_validate(payload)

    closed, warnings = _close_profile_evidence(profile, artifact)

    assert closed.ambiguous_section_titles.evidence_ids == [known_evidence]
    assert closed.ambiguous_section_titles.value == ["Experimental"]
    assert warnings and "profile-evidence-closure-v1" in warnings[0]
    _validate_profile_evidence(closed, artifact)


def test_profile_evidence_closure_fails_closed_without_valid_citation(
    tmp_path: Path,
) -> None:
    settings, manifest, document_id = _workspace(
        tmp_path,
        "# Experimental\n\nWPU-A was synthesized and tested.",
        document_type=DocumentType.MASTER_THESIS,
        language=DocumentLanguage.EN,
    )
    service = Stage2PipelineService(settings)
    entry, _ = service._source_entry(manifest, document_id)  # noqa: SLF001
    artifact = service._load_or_parse(entry)  # noqa: SLF001
    known_evidence = _all_evidence_ids(artifact)[0]
    payload = _profile_payload()
    for field in payload.values():
        if isinstance(field, dict) and field.get("evidence_ids"):
            field["evidence_ids"] = [known_evidence]
    payload["ambiguous_section_titles"] = {
        "value": ["Experimental"],
        "unresolved": False,
        "evidence_ids": ["EVD-OUT-OF-PACK"],
    }
    profile = Stage2DocumentProfile.model_validate(payload)

    closed, warnings = _close_profile_evidence(profile, artifact)

    assert closed == profile
    assert warnings == []
    with pytest.raises(ValueError, match="ambiguous_section_titles"):
        _validate_profile_evidence(closed, artifact)


def test_failed_stage2_report_preserves_primary_validation_error(tmp_path: Path) -> None:
    output_dir = tmp_path / "stage2"
    output_dir.mkdir()
    primary_error = (
        "ValueError: Profile field ambiguous_section_titles references unknown evidence IDs"
    )
    (output_dir / "stage2_report.json").write_text(
        json.dumps({"status": "failed", "errors": [primary_error]}),
        encoding="utf-8",
    )

    validation = validate_stage2_artifact_set(output_dir)

    assert validation == {
        "valid": False,
        "status": "failed",
        "issues": [primary_error],
    }


def _workspace(
    tmp_path: Path,
    text: str,
    *,
    document_type: DocumentType,
    language: DocumentLanguage,
    suffix: str = ".md",
) -> tuple[Settings, Path, str]:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / f"synthetic{suffix}"
    source.write_text(text, encoding="utf-8")
    digest = sha256_file(source)
    document_id = f"S2-{digest[:12].upper()}"
    entry = CorpusManifestEntry(
        document_id=document_id,
        original_file_name=source.name,
        relative_path=source.name,
        sha256=digest,
        file_size_bytes=source.stat().st_size,
        language=language,
        document_type=document_type,
        status=ManifestStatus.PENDING,
        source_format=(SourceFormat.MARKDOWN if suffix == ".md" else SourceFormat.PDF),
    )
    manifest = corpus / "manifest.csv"
    write_manifest(manifest, [entry])
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        literature_v2_config=PROJECT_ROOT / "config/literature_extraction_v2.yaml",
        deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
        literature_v2_corpus_root=corpus,
        literature_v2_manifest_path=manifest,
        literature_v2_parsed_root=corpus / "parsed",
        literature_v2_stage2_root=corpus / "stage2",
        literature_v2_reports_root=corpus / "reports",
        literature_v2_dry_run_reports_root=corpus / "reports/dry-run",
        deepseek_routing_cache_dir=tmp_path / "cache",
        deepseek_routing_usage_path=tmp_path / "routing-usage.csv",
    )
    return settings, manifest, document_id


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


@pytest.mark.parametrize(
    ("text", "document_type", "language", "expected_role"),
    [
        (
            "# Experimental\n\nWPU-A was synthesized from PPG and IPDI.",
            DocumentType.JOURNAL_ARTICLE,
            DocumentLanguage.EN,
            SectionRole.SYNTHESIS_PROCEDURE,
        ),
        (
            "# 实验部分\n\n加入DMPA后于80 ℃反应2 h。",
            DocumentType.JOURNAL_ARTICLE,
            DocumentLanguage.ZH,
            SectionRole.SYNTHESIS_PROCEDURE,
        ),
        (
            "# 第2章 文献综述\n\n已有研究报道水性聚氨酯。",
            DocumentType.MASTER_THESIS,
            DocumentLanguage.ZH,
            SectionRole.THESIS_LITERATURE_REVIEW,
        ),
    ],
)
def test_mock_profile_and_section_mapping(
    tmp_path: Path,
    text: str,
    document_type: DocumentType,
    language: DocumentLanguage,
    expected_role: SectionRole,
) -> None:
    settings, manifest, document_id = _workspace(
        tmp_path,
        text,
        document_type=document_type,
        language=language,
    )

    result = Stage2PipelineService(settings).run(
        manifest_path=manifest,
        document_id=document_id,
        mode="mock-local",
        stop_after="classification",
    )
    sections = _jsonl(result.artifact_paths["section_map"])

    assert result.report.status == "classified"
    assert any(row["role"] == expected_role.value for row in sections)
    assert validate_stage2_artifact_set(result.output_dir)["valid"]
    assert result.usage.real_provider_calls == 0


def test_patent_claim_is_not_promoted_to_experiment(tmp_path: Path) -> None:
    settings, manifest, document_id = _workspace(
        tmp_path,
        "# 实施例1\n\n将聚醚加入反应釜。\n\n# 权利要求1\n\n一种组合物，包括多元醇。",
        document_type=DocumentType.PATENT,
        language=DocumentLanguage.ZH,
    )

    result = Stage2PipelineService(settings).run(
        manifest_path=manifest,
        document_id=document_id,
        mode="mock-local",
        stop_after="classification",
    )
    classifications = _jsonl(result.artifact_paths["chunk_classification"])

    assert any("claims_only" in row["categories"] for row in classifications)
    assert any("sample_definition" in row["categories"] for row in classifications)


def test_secondary_and_ambiguous_chunks_remain_traceable(tmp_path: Path) -> None:
    settings, manifest, document_id = _workspace(
        tmp_path,
        "# Abstract\n\nWet peel reached 4.2 N/15 mm.\n\n# Unclear QX\n\nUnresolved context.",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
    )

    result = Stage2PipelineService(settings).run(
        manifest_path=manifest,
        document_id=document_id,
        mode="mock-local",
        stop_after="classification",
    )
    classifications = _jsonl(result.artifact_paths["chunk_classification"])

    assert any(row["secondary_mention"] for row in classifications)
    assert any("ambiguous" in row["categories"] for row in classifications)
    assert all(row["evidence_ids"] for row in classifications)


def test_mixed_conclusion_and_references_are_split_by_span(
    tmp_path: Path,
) -> None:
    settings, manifest, document_id = _workspace(
        tmp_path,
        "Conclusion\nWet performance improved.\nReferences\n[1] Prior work.",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
    )

    result = Stage2PipelineService(settings).run(
        manifest_path=manifest,
        document_id=document_id,
        mode="mock-local",
        stop_after="classification",
    )
    chunks = _jsonl(result.artifact_paths["chunks"])
    classifications = _jsonl(result.artifact_paths["chunk_classification"])

    assert len(chunks) == 2
    assert (
        chunks[0]["source_spans"][0]["character_end"]
        <= chunks[1]["source_spans"][0]["character_start"]
    )
    assert classifications[0]["secondary_mention"] is True
    assert "secondary_summary" in classifications[0]["categories"]
    assert classifications[1]["categories"] == ["reference"]


def test_abstract_and_conclusion_are_secondary_not_primary_packs(
    tmp_path: Path,
) -> None:
    settings, manifest, document_id = _workspace(
        tmp_path,
        "# Abstract\n\nA result summary.\n\n# Conclusion\n\nA final result summary.",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
    )

    result = Stage2PipelineService(settings).run(
        manifest_path=manifest,
        document_id=document_id,
        mode="mock-local",
        stop_after="classification",
    )
    classifications = _jsonl(result.artifact_paths["chunk_classification"])
    packs = _jsonl(result.artifact_paths["candidate_context_packs"])

    assert classifications
    assert all(row["secondary_mention"] for row in classifications)
    assert all(pack["context_scope"] == "secondary" for pack in packs)


def test_introduction_background_never_enters_primary_pack(
    tmp_path: Path,
) -> None:
    settings, manifest, document_id = _workspace(
        tmp_path,
        "# Introduction\n\nPrevious studies broadly discussed polyurethane.",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
    )

    result = Stage2PipelineService(settings).run(
        manifest_path=manifest,
        document_id=document_id,
        mode="mock-local",
        stop_after="classification",
    )
    packs = _jsonl(result.artifact_paths["candidate_context_packs"])

    assert not any(pack["context_scope"] == "primary" for pack in packs)


def test_figure_axis_table_candidate_is_audited_but_excluded(
    tmp_path: Path,
) -> None:
    settings, manifest, document_id = _workspace(
        tmp_path,
        "| Temperature (C) | Intensity |\n|---|---|\n| 20 | 0.1 |\n| 40 | 0.4 |",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
    )

    result = Stage2PipelineService(settings).run(
        manifest_path=manifest,
        document_id=document_id,
        mode="mock-local",
        stop_after="classification",
    )
    semantics = _jsonl(result.artifact_paths["table_semantics"])
    chunks = _jsonl(result.artifact_paths["chunks"])

    assert semantics[0]["candidate_type"] == "figure_axis"
    assert semantics[0]["reason"]
    assert not any(row["source_table_ids"] for row in chunks)


def test_relation_statement_is_not_split_and_requests_context(tmp_path: Path) -> None:
    settings, manifest, document_id = _workspace(
        tmp_path,
        "# Experimental\n\nWPU-B was prepared similarly to WPU-A except for DMPA.",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
    )

    result = Stage2PipelineService(settings).run(
        manifest_path=manifest,
        document_id=document_id,
        mode="mock-local",
        stop_after="classification",
    )
    chunks = _jsonl(result.artifact_paths["chunks"])
    classifications = _jsonl(result.artifact_paths["chunk_classification"])

    assert any(row["relation_statement_preserved"] for row in chunks)
    assert any(
        row["requires_previous_context"] and row["requires_next_context"] for row in classifications
    )


def test_missing_and_duplicate_chunk_results_fail_closed() -> None:
    chunk = StructureAwareChunk(
        chunk_id="CHK-1",
        document_id="DOC",
        source_hash="a" * 64,
        text="ambiguous",
        token_estimate=3,
        evidence_ids=["EV-1"],
    )
    missing = ChunkClassificationBatch(results=[])

    with pytest.raises(ValueError, match="missing"):
        validate_chunk_classification_batch([chunk], missing)
    item = ChunkClassification(
        chunk_id="CHK-1",
        relevant=True,
        categories=[ChunkCategory.AMBIGUOUS],
        confidence=0.4,
        reason="ambiguous",
        evidence_ids=["EV-1"],
    )
    with pytest.raises(ValidationError, match="duplicate"):
        ChunkClassificationBatch(results=[item, item])
    invalid = ChunkClassificationBatch(
        results=[item.model_copy(update={"chunk_id": "CHK-UNKNOWN", "evidence_ids": ["EV-X"]})]
    )
    with pytest.raises(ValueError, match="unknown"):
        validate_chunk_classification_batch([chunk], invalid)


def test_invented_sample_names_are_dropped_with_warning() -> None:
    chunk = StructureAwareChunk(
        chunk_id="CHK-1",
        document_id="DOC",
        source_hash="a" * 64,
        text="WPU-A was synthesized from IPDI.",
        token_estimate=8,
        evidence_ids=["EV-1"],
    )
    batch = ChunkClassificationBatch(
        results=[
            ChunkClassification(
                chunk_id="CHK-1",
                relevant=True,
                categories=[ChunkCategory.FORMULATION],
                sample_names=["WPU-A", "Invented-Sample-99"],
                confidence=0.8,
                reason="mentions formulation",
                evidence_ids=["EV-1"],
            )
        ]
    )

    warnings = validate_chunk_classification_batch([chunk], batch)

    assert batch.results[0].sample_names == ["WPU-A"]
    assert any("Invented-Sample-99" in warning for warning in warnings)


def test_resume_reuses_completed_stage2_artifacts(tmp_path: Path) -> None:
    settings, manifest, document_id = _workspace(
        tmp_path,
        "# Experimental\n\nWPU-A was synthesized.",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
    )
    service = Stage2PipelineService(settings)
    first = service.run(
        manifest_path=manifest,
        document_id=document_id,
        mode="mock-local",
        stop_after="classification",
    )
    second = Stage2PipelineService(settings).run(
        manifest_path=manifest,
        document_id=document_id,
        mode="mock-local",
        stop_after="classification",
        resume=True,
    )

    assert first.report.status == "classified"
    assert second.resumed
    assert second.report.checkpoint_hits == 1
    assert second.usage.provider_calls == 0


def test_multilevel_table_retains_cell_and_header_provenance(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / "table.docx"
    document = Document()
    document.add_heading("Performance testing", level=1)
    table = document.add_table(rows=3, cols=2)
    table.cell(0, 0).text = "Property"
    table.cell(0, 1).text = "Peel strength"
    table.cell(1, 0).text = "Condition"
    table.cell(1, 1).text = "Wet"
    table.cell(2, 0).text = "WPU-A"
    table.cell(2, 1).text = "4.2 N/15 mm"
    for index in range(1, 31):
        row = table.add_row()
        row.cells[0].text = f"WPU-{index}"
        row.cells[1].text = (
            f"{4.2 + index / 10:.1f} N/15 mm " + "synthetic provenance payload " * 12
        )
    document.save(source)
    digest = sha256_file(source)
    entry = CorpusManifestEntry(
        document_id="S2-TABLE",
        original_file_name=source.name,
        relative_path=source.name,
        sha256=digest,
        file_size_bytes=source.stat().st_size,
        language=DocumentLanguage.EN,
        document_type=DocumentType.JOURNAL_ARTICLE,
        status=ManifestStatus.PENDING,
        source_format=SourceFormat.DOCX,
    )
    manifest = corpus / "manifest.csv"
    write_manifest(manifest, [entry])
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        literature_v2_config=PROJECT_ROOT / "config/literature_extraction_v2.yaml",
        deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
        literature_v2_corpus_root=corpus,
        literature_v2_manifest_path=manifest,
        literature_v2_parsed_root=corpus / "parsed",
        literature_v2_stage2_root=corpus / "stage2",
        literature_v2_reports_root=corpus / "reports",
        literature_v2_dry_run_reports_root=corpus / "reports/dry-run",
    )

    result = Stage2PipelineService(settings).run(
        manifest_path=manifest,
        document_id=entry.document_id,
        mode="mock-local",
        stop_after="classification",
    )
    chunks = _jsonl(result.artifact_paths["chunks"])
    table_chunks = [row for row in chunks if row["source_table_ids"]]
    table_chunk = table_chunks[0]
    header_ids = {
        cell["source_cell_id"] for cell in table_chunk["table_cells"] if cell["row_index"] < 2
    }

    assert table_chunk["source_cell_ids"]
    assert any(cell["header_path"] for cell in table_chunk["table_cells"])
    assert len(table_chunks) > 1
    assert header_ids
    assert all(header_ids <= set(chunk["source_cell_ids"]) for chunk in table_chunks)
    assert all(
        cell["locator"]["table_header_path"] == cell["header_path"]
        for chunk in table_chunks
        for cell in chunk["table_cells"]
    )


def test_corrupt_pdf_blocks_provider_before_parsing(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / "corrupt.pdf"
    source.write_bytes(b"%PDF-1.7\ntruncated")
    digest = sha256_file(source)
    entry = CorpusManifestEntry(
        document_id="S2-CORRUPT",
        original_file_name=source.name,
        relative_path=source.name,
        sha256=digest,
        file_size_bytes=source.stat().st_size,
        language=DocumentLanguage.EN,
        document_type=DocumentType.JOURNAL_ARTICLE,
        status=ManifestStatus.PENDING,
        source_format=SourceFormat.PDF,
    )
    manifest = corpus / "manifest.csv"
    write_manifest(manifest, [entry])
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        literature_v2_config=PROJECT_ROOT / "config/literature_extraction_v2.yaml",
        deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
        literature_v2_corpus_root=corpus,
        literature_v2_manifest_path=manifest,
        literature_v2_parsed_root=corpus / "parsed",
        literature_v2_stage2_root=corpus / "stage2",
        literature_v2_reports_root=corpus / "reports",
        literature_v2_dry_run_reports_root=corpus / "reports/dry-run",
    )

    result = Stage2PipelineService(settings).run(
        manifest_path=manifest,
        document_id=entry.document_id,
        mode="mock-local",
        stop_after="classification",
    )

    assert result.report.status == "blocked"
    assert result.report.preflight_status == "corrupt_or_truncated"
    assert result.usage.provider_calls == 0


def test_real_mode_requires_all_safety_gates(tmp_path: Path) -> None:
    settings, manifest, document_id = _workspace(
        tmp_path,
        "# Experimental\n\nWPU-A was synthesized.",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
    )

    with pytest.raises(Stage2BlockedError, match="allow-real-api"):
        Stage2PipelineService(settings).run(
            manifest_path=manifest,
            document_id=document_id,
            mode="real",
            stop_after="classification",
        )


def test_chunking_configuration_rejects_invalid_bounds() -> None:
    with pytest.raises(ValidationError):
        Stage2ChunkingConfig(target_tokens=1300, max_tokens=1200)


def test_section_and_classifier_contracts_reject_duplicate_ids() -> None:
    section = SectionMapEntry(
        section_id="SEC-1",
        role=SectionRole.AMBIGUOUS,
        source_block_ids=["BLK-1"],
        evidence_ids=["EV-1"],
        confidence=0.4,
        reason="ambiguous",
    )
    with pytest.raises(ValidationError):
        from backend.domain.literature_v2 import SectionMapResponse

        SectionMapResponse(document_id="DOC", sections=[section, section])


class _CountingProvider:
    def __init__(self) -> None:
        self.calls = 0
        self.last_call_metrics: ProviderCallMetrics | None = None

    def generate_routed(
        self,
        payload: dict[str, object],
        response_model: type[ChunkClassificationBatch],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        del payload, response_model, timeout_seconds, max_retries
        self.calls += 1
        self.last_call_metrics = ProviderCallMetrics(
            model="configured-by-route",
            latency_seconds=0,
            retry_count=0,
            repair_count=0,
            input_character_count=10,
            output_character_count=10,
            success=True,
            prompt_tokens=3,
            completion_tokens=2,
        )
        return ChunkClassificationBatch(
            results=[
                ChunkClassification(
                    chunk_id="CHK-1",
                    relevant=True,
                    categories=[ChunkCategory.AMBIGUOUS],
                    confidence=0.4,
                    reason="bounded ambiguity",
                    evidence_ids=["EV-1"],
                )
            ]
        ).model_dump_json()


class _FailingProvider(_CountingProvider):
    def generate_routed(
        self,
        payload: dict[str, object],
        response_model: type[ChunkClassificationBatch],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        del payload, response_model, timeout_seconds, max_retries
        self.calls += 1
        raise RuntimeError("synthetic provider failure")


def test_cache_and_version_pins_control_repeat_provider_calls(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
        deepseek_routing_cache_dir=tmp_path / "cache",
        deepseek_routing_usage_path=tmp_path / "usage.csv",
    )
    provider = _CountingProvider()
    policy = load_routing_policy(settings)
    executor = RoutedExecutor(provider=provider, policy=policy, settings=settings)
    kwargs = {
        "context": TaskContext(
            task_type=TaskType.LITERATURE_CHUNK_CLASSIFICATION,
            document_id="DOC",
            input_token_estimate=20,
        ),
        "messages": [{"role": "user", "content": "bounded chunk"}],
        "response_model": ChunkClassificationBatch,
        "schema_version": "literature-stage2-v1.1",
    }

    first = executor.execute(**kwargs, prompt_version="prompt-v1")
    second = executor.execute(**kwargs, prompt_version="prompt-v1")
    changed_prompt = executor.execute(**kwargs, prompt_version="prompt-v2")
    changed_policy_executor = RoutedExecutor(
        provider=provider,
        policy=policy.model_copy(update={"version": "ds-routing-test-v2"}),
        settings=settings,
    )
    changed_policy = changed_policy_executor.execute(
        **kwargs,
        prompt_version="prompt-v2",
    )

    assert not first.cache_hit
    assert second.cache_hit
    assert not changed_prompt.cache_hit
    assert not changed_policy.cache_hit
    assert provider.calls == 3


def test_stage2_routes_simple_and_ambiguous_semantics(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
    )
    executor = RoutedExecutor(
        provider=_CountingProvider(),
        policy=load_routing_policy(settings),
        settings=settings,
    )

    simple = executor.router.route(
        TaskContext(
            task_type=TaskType.LITERATURE_DOCUMENT_PROFILE,
            document_id="DOC",
            input_token_estimate=100,
        )
    )
    ambiguous = executor.router.route(
        TaskContext(
            task_type=TaskType.LITERATURE_CHUNK_CLASSIFICATION_AMBIGUOUS,
            document_id="DOC",
            input_token_estimate=100,
            has_ambiguous_fields=True,
        )
    )
    normal_table = executor.router.route(
        TaskContext(
            task_type=TaskType.TABLE_SEMANTIC_CLASSIFICATION,
            document_id="DOC",
            input_token_estimate=100,
        )
    )
    complex_table = executor.router.route(
        TaskContext(
            task_type=TaskType.TABLE_SEMANTIC_CLASSIFICATION,
            document_id="DOC",
            input_token_estimate=100,
            has_ambiguous_fields=True,
        )
    )

    assert simple.model_tier == ModelTier.FLASH
    assert simple.thinking_mode == ThinkingMode.DISABLED
    assert ambiguous.model_tier == ModelTier.PRO
    assert ambiguous.thinking_mode == ThinkingMode.ENABLED
    assert normal_table.model_tier == ModelTier.FLASH
    assert complex_table.model_tier == ModelTier.PRO
    assert complex_table.reasoning_effort == "high"


def test_provider_failure_is_reported_without_mock_fallback(tmp_path: Path) -> None:
    settings, manifest, document_id = _workspace(
        tmp_path,
        "# Experimental\n\nWPU-A was synthesized.",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
    )
    provider = _FailingProvider()
    executor = RoutedExecutor(
        provider=provider,
        policy=load_routing_policy(settings),
        settings=settings,
    )

    result = Stage2PipelineService(settings, executor=executor).run(
        manifest_path=manifest,
        document_id=document_id,
        mode="mock-local",
        stop_after="classification",
        resume=False,
    )

    assert result.report.status == "failed"
    assert result.usage.failures == 1
    assert provider.calls == 1
    assert "synthetic provider failure" in result.report.errors[0]


def test_failed_provider_attempt_consumes_real_api_budget() -> None:
    provider = _FailingProvider()
    budgeted = BudgetedRoutedProvider(
        provider,
        RealAPIBudget(
            max_billable_calls=1,
            max_input_tokens=1000,
            max_output_tokens=1000,
        ),
    )

    with pytest.raises(RuntimeError, match="synthetic provider failure"):
        budgeted.generate_routed(
            {"model": "configured-by-route", "messages": []},
            ChunkClassificationBatch,
            timeout_seconds=1,
            max_retries=0,
        )

    assert budgeted.snapshot()["billable_calls"] == 1


def test_missing_table_semantic_target_becomes_explicit_unresolved() -> None:
    tables = [
        SourceTable(
            table_id="TBL-1",
            document_id="DOC",
            extraction_method="native",
            source_checksum="a" * 64,
        ),
        SourceTable(
            table_id="TBL-2",
            document_id="DOC",
            extraction_method="native",
            source_checksum="b" * 64,
        ),
    ]
    completed = _complete_missing_table_semantics(
        tables,
        TableSemanticClassificationBatch(results=[]),
    )
    assert [item.table_id for item in completed.results] == ["TBL-1", "TBL-2"]
    assert all(
        item.candidate_type == TableCandidateType.UNCERTAIN
        and item.review_required
        and item.confidence == 0.0
        for item in completed.results
    )


def test_out_of_pack_table_evidence_becomes_explicit_unresolved() -> None:
    table = SourceTable(
        table_id="TBL-1",
        document_id="DOC",
        extraction_method="native",
        source_checksum="a" * 64,
    )
    response = TableSemanticClassificationBatch(
        results=[
            TableSemanticClassification(
                table_id="TBL-1",
                candidate_type=TableCandidateType.LAYOUT_NOISE,
                purposes=["unrelated"],
                confidence=0.9,
                reason="Provider suggestion.",
                evidence_ids=["EVD-OUT-OF-PACK"],
            )
        ]
    )
    normalized = _quarantine_invalid_table_semantics([table], response)
    result = normalized.results[0]
    assert result.candidate_type == TableCandidateType.UNCERTAIN
    assert result.review_required is True
    assert result.confidence == 0.0


@pytest.mark.parametrize(
    "collision_kind",
    ["duplicate_id", "id_payload_collision", "semantic_duplicate"],
)
def test_context_pack_identity_collisions_are_corrupt(
    tmp_path: Path,
    collision_kind: str,
) -> None:
    settings, manifest, document_id = _workspace(
        tmp_path,
        "# Experimental\n\nWPU-A was synthesized.",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
    )
    result = Stage2PipelineService(settings).run(
        manifest_path=manifest,
        document_id=document_id,
        mode="mock-local",
        stop_after="classification",
    )
    path = result.artifact_paths["candidate_context_packs"]
    rows = _jsonl(path)
    duplicate = dict(rows[0])
    if collision_kind == "semantic_duplicate":
        duplicate["context_pack_id"] = "CTX-" + "F" * 20
    elif collision_kind == "id_payload_collision":
        duplicate["token_estimate"] = int(duplicate["token_estimate"]) + 1
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(duplicate) + "\n")

    validation = validate_stage2_artifact_set(result.output_dir)

    assert validation["valid"] is False
    assert validation["status"] == "corrupt"


def test_provider_provenance_names_deepseek_and_omits_secrets(
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
        deepseek_routing_cache_dir=tmp_path / "cache",
        deepseek_routing_usage_path=tmp_path / "usage.csv",
    )
    provider = _CountingProvider()
    executor = RoutedExecutor(
        provider=provider,
        policy=load_routing_policy(settings),
        settings=settings,
    )
    result = executor.execute(
        context=TaskContext(
            task_type=TaskType.LITERATURE_CHUNK_CLASSIFICATION,
            document_id="DOC",
            input_token_estimate=10,
        ),
        messages=[{"role": "user", "content": "bounded chunk"}],
        response_model=ChunkClassificationBatch,
        prompt_version="provenance-v1",
        schema_version="literature-stage2-v1.1",
        bypass_cache=True,
    )
    serialized = json.dumps([item.model_dump(mode="json") for item in result.provider_provenance])

    assert result.provider_provenance[0].provider == "deepseek"
    assert result.provider_provenance[0].billable is True
    assert "Authorization" not in serialized
    assert "api_key" not in serialized
