"""Validated dependency manifest for release-candidate artifacts."""

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import yaml
from openpyxl import load_workbook

from backend.core.config import Settings
from backend.domain.audit_schemas import (
    ArtifactManifest,
    ArtifactManifestEntry,
)
from backend.domain.literature_v2 import V2ArtifactValidationReport
from backend.services.literature.ai_final_review import validate_ai_final_artifact_set
from backend.services.literature.artifacts import validate_v2_artifact_directory
from backend.services.literature.review_roundtrip import validate_stage4b_artifact_set
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set
from backend.services.literature.stage3a_pipeline import validate_stage3a_artifact_set
from backend.services.literature.stage3b_pipeline import validate_stage3b_artifact_set
from backend.services.literature.stage3c_pipeline import validate_stage3c_artifact_set
from backend.services.literature.stage4a_pipeline import validate_stage4a_artifact_set


@dataclass(frozen=True)
class ArtifactSpec:
    artifact_id: str
    artifact_family: str
    artifact_type: str
    path: Path
    status: str
    depends_on: tuple[str, ...] = ()
    source_files: tuple[Path, ...] = ()
    supersedes: tuple[Path, ...] = ()
    document_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class NativeMetadata:
    schema_version: str = "unknown"
    routing_policy_version: str = "unknown"
    document_ids: tuple[str, ...] = ()
    metadata_source: str = "unavailable"
    metadata_verified: bool = False
    artifact_semantics_valid: bool = True
    is_aggregate: bool = False


class ArtifactManifestService:
    """Register, resolve, and validate the current artifact graph."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()

    @property
    def manifest_path(self) -> Path:
        return self.settings.evaluation_path(self.settings.artifact_manifest_name)

    def build(self) -> ArtifactManifest:
        registered_at = datetime.now(UTC).isoformat()
        entries = [self._entry(spec, registered_at) for spec in self._specs()]
        return ArtifactManifest(
            generated_at=registered_at,
            current_schema_version=(self.settings.current_extraction_schema_version),
            current_routing_policy_version=(self.settings.current_routing_policy_version),
            artifacts=entries,
        )

    def write(self) -> Path:
        manifest = self.build()
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            manifest.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return self.manifest_path

    def write_scoped(
        self,
        specs: tuple[ArtifactSpec, ...],
        path: Path,
    ) -> Path:
        """Write an isolated manifest using the canonical entry builder."""

        registered_at = datetime.now(UTC).isoformat()
        manifest = ArtifactManifest(
            generated_at=registered_at,
            current_schema_version=(self.settings.current_extraction_schema_version),
            current_routing_policy_version=(self.settings.current_routing_policy_version),
            artifacts=[self._entry(spec, registered_at) for spec in specs],
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f"{path.suffix}.tmp")
        temporary.write_text(
            manifest.model_dump_json(indent=2),
            encoding="utf-8",
        )
        temporary.replace(path)
        return path

    def load(self) -> ArtifactManifest:
        if not self.manifest_path.exists():
            self.write()
        try:
            return ArtifactManifest.model_validate_json(
                self.manifest_path.read_text(encoding="utf-8")
            )
        except ValueError:
            self.write()
            return ArtifactManifest.model_validate_json(
                self.manifest_path.read_text(encoding="utf-8")
            )

    def list_artifacts(self) -> list[ArtifactManifestEntry]:
        return self.load().artifacts

    def resolve(self, artifact_type: str) -> ArtifactManifestEntry:
        matches = [
            item
            for item in self.load().artifacts
            if item.artifact_type == artifact_type and item.status == "current"
        ]
        if len(matches) != 1:
            raise LookupError(
                f"Expected one current {artifact_type!r} artifact; found {len(matches)}."
            )
        return matches[0]

    def resolve_path(self, artifact_type: str) -> Path:
        entry = self.resolve(artifact_type)
        path = Path(entry.path)
        return path if path.is_absolute() else self.settings.project_root / path

    def validate(
        self,
        manifest: ArtifactManifest | None = None,
    ) -> list[dict[str, Any]]:
        manifest = manifest or self.load()
        rows: list[dict[str, Any]] = []
        by_id = {item.artifact_id: item for item in manifest.artifacts}
        for item in manifest.artifacts:
            path = self._absolute(item.path)
            exists = path.is_file()
            checksum_valid = bool(exists and self._checksum(path) == item.checksum)
            detected = self._read_native_metadata(
                path,
                item.artifact_type,
            )
            scope_matches = not detected.document_ids or set(item.document_ids) == set(
                detected.document_ids
            )
            rows.extend(
                (
                    self._validation_row(
                        "file_exists",
                        item.artifact_id,
                        exists and item.file_exists,
                        item.path,
                    ),
                    self._validation_row(
                        "checksum_valid",
                        item.artifact_id,
                        checksum_valid and item.checksum_valid,
                        item.checksum,
                    ),
                    self._validation_row(
                        "source_files_exist",
                        item.artifact_id,
                        all(self._absolute(source).is_file() for source in item.source_files),
                        ",".join(item.source_files),
                    ),
                    self._validation_row(
                        "dependencies_exist",
                        item.artifact_id,
                        all(dependency in by_id for dependency in item.depends_on_artifact_ids),
                        ",".join(item.depends_on_artifact_ids),
                    ),
                    self._validation_row(
                        "schema_compatible",
                        item.artifact_id,
                        item.native_schema_version == "unknown"
                        or manifest.current_schema_version in item.compatible_schema_versions,
                        ",".join(item.compatible_schema_versions),
                    ),
                    self._validation_row(
                        "routing_policy_compatible",
                        item.artifact_id,
                        item.native_routing_policy_version == "unknown"
                        or manifest.current_routing_policy_version
                        in item.compatible_routing_policy_versions,
                        ",".join(item.compatible_routing_policy_versions),
                    ),
                    self._validation_row(
                        "native_schema_matches_content",
                        item.artifact_id,
                        item.native_schema_version == detected.schema_version,
                        (
                            f"manifest={item.native_schema_version};"
                            f"content={detected.schema_version}"
                        ),
                    ),
                    self._validation_row(
                        "native_routing_policy_matches_content",
                        item.artifact_id,
                        item.native_routing_policy_version == detected.routing_policy_version,
                        (
                            f"manifest={item.native_routing_policy_version};"
                            f"content={detected.routing_policy_version}"
                        ),
                    ),
                    self._validation_row(
                        "artifact_document_scope_matches_content",
                        item.artifact_id,
                        scope_matches,
                        (
                            f"manifest={','.join(item.document_ids)};"
                            f"content={','.join(detected.document_ids)}"
                        ),
                    ),
                    self._validation_row(
                        "document_scope_matches_content",
                        item.artifact_id,
                        scope_matches,
                        (
                            f"manifest={','.join(item.document_ids)};"
                            f"content={','.join(detected.document_ids)}"
                        ),
                    ),
                    self._validation_row(
                        "artifact_type_matches_content",
                        item.artifact_id,
                        detected.artifact_semantics_valid,
                        item.artifact_type,
                    ),
                    self._validation_row(
                        "aggregate_artifact_not_marked_as_single_raw_log",
                        item.artifact_id,
                        not (detected.is_aggregate and item.artifact_type == "deepseek_raw_log"),
                        item.artifact_type,
                    ),
                    self._validation_row(
                        "historical_metadata_not_overwritten",
                        item.artifact_id,
                        (
                            item.native_schema_version == detected.schema_version
                            and item.native_routing_policy_version
                            == detected.routing_policy_version
                        ),
                        item.metadata_source,
                    ),
                )
            )
        family_counts: dict[str, int] = {}
        for item in manifest.artifacts:
            if item.status == "current":
                family_counts[item.artifact_family] = family_counts.get(item.artifact_family, 0) + 1
        rows.append(
            self._validation_row(
                "current_unique",
                None,
                all(count <= 1 for count in family_counts.values()),
                str(family_counts),
            )
        )
        rows.append(
            self._validation_row(
                "dependency_graph_acyclic",
                None,
                not self._has_dependency_cycle(manifest.artifacts),
                f"nodes={len(manifest.artifacts)}",
            )
        )
        v2_reports = self._validate_v2_children()
        rows.extend(
            self._validation_row(
                "v2_child_artifact_status",
                (
                    f"corpus-v2.{report.document_id}"
                    if report.document_id
                    else f"corpus-v2.{Path(report.artifact_path).name}"
                ),
                report.passed,
                (f"status={report.status.value};issues={' | '.join(report.issues) or 'none'}"),
            )
            for report in v2_reports
        )
        rows.append(
            self._validation_row(
                "v2_child_artifacts_all_acceptable",
                None,
                all(report.passed for report in v2_reports),
                f"children={len(v2_reports)}",
            )
        )
        stage2_reports = self._validate_stage2_children()
        rows.extend(
            self._validation_row(
                "v2_stage2_artifact_status",
                path.as_posix(),
                bool(report["valid"]),
                "issues=" + " | ".join(str(item) for item in report["issues"]),
            )
            for path, report in stage2_reports
        )
        rows.append(
            self._validation_row(
                "v2_stage2_children_all_acceptable",
                None,
                all(bool(report["valid"]) for _, report in stage2_reports),
                f"children={len(stage2_reports)}",
            )
        )
        stage3a_reports = self._validate_stage3a_children()
        rows.extend(
            self._validation_row(
                "v2_stage3a_artifact_status",
                path.as_posix(),
                bool(report["valid"]),
                "issues=" + " | ".join(str(item) for item in report["issues"]),
            )
            for path, report in stage3a_reports
        )
        rows.append(
            self._validation_row(
                "v2_stage3a_children_all_acceptable",
                None,
                all(bool(report["valid"]) for _, report in stage3a_reports),
                f"children={len(stage3a_reports)}",
            )
        )
        stage3b_reports = self._validate_stage3b_children()
        rows.extend(
            self._validation_row(
                "v2_stage3b_artifact_status",
                path.as_posix(),
                bool(report["valid"]),
                "issues=" + " | ".join(str(item) for item in report["issues"]),
            )
            for path, report in stage3b_reports
        )
        rows.append(
            self._validation_row(
                "v2_stage3b_children_all_acceptable",
                None,
                all(bool(report["valid"]) for _, report in stage3b_reports),
                f"children={len(stage3b_reports)}",
            )
        )
        stage3c_reports = self._validate_stage3c_children()
        rows.extend(
            self._validation_row(
                "v2_stage3c_artifact_status",
                path.as_posix(),
                bool(report["valid"]),
                "issues=" + " | ".join(str(item) for item in report["issues"]),
            )
            for path, report in stage3c_reports
        )
        rows.append(
            self._validation_row(
                "v2_stage3c_children_all_acceptable",
                None,
                all(bool(report["valid"]) for _, report in stage3c_reports),
                f"children={len(stage3c_reports)}",
            )
        )
        stage4a_reports = self._validate_stage4a_children()
        rows.extend(
            self._validation_row(
                "v2_stage4a_artifact_status",
                path.as_posix(),
                bool(report["valid"]),
                "issues=" + " | ".join(str(item) for item in report["issues"]),
            )
            for path, report in stage4a_reports
        )
        rows.append(
            self._validation_row(
                "v2_stage4a_children_all_acceptable",
                None,
                all(bool(report["valid"]) for _, report in stage4a_reports),
                f"children={len(stage4a_reports)}",
            )
        )
        stage4b_reports = self._validate_stage4b_children()
        rows.extend(
            self._validation_row(
                "v2_stage4b_artifact_status",
                path.as_posix(),
                bool(report["valid"]),
                "issues=" + " | ".join(str(item) for item in report["issues"]),
            )
            for path, report in stage4b_reports
        )
        rows.append(
            self._validation_row(
                "v2_stage4b_children_all_acceptable",
                None,
                all(bool(report["valid"]) for _, report in stage4b_reports),
                f"children={len(stage4b_reports)}",
            )
        )
        release_reports = self._validate_literature_releases()
        rows.extend(
            self._validation_row(
                "literature_release_artifact_status",
                path.as_posix(),
                bool(report["valid"]),
                "issues=" + " | ".join(str(item) for item in report["issues"]),
            )
            for path, report in release_reports
        )
        rows.append(
            self._validation_row(
                "literature_releases_all_acceptable",
                None,
                all(bool(report["valid"]) for _, report in release_reports),
                f"releases={len(release_reports)}",
            )
        )
        rows.append(self._attestation_validation_row())
        return rows

    def _validate_v2_children(self) -> list[V2ArtifactValidationReport]:
        root = self.settings.literature_v2_parsed_root
        if not root.is_dir():
            return []
        excluded_hashes: list[str] = []
        try:
            payload = yaml.safe_load(self.settings.literature_v2_config.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                gold = payload.get("gold_compatibility")
                if isinstance(gold, dict):
                    configured = gold.get("excluded_source_hashes")
                    if isinstance(configured, list):
                        excluded_hashes = [str(item) for item in configured]
        except (OSError, yaml.YAMLError):
            excluded_hashes = []
        return [
            validate_v2_artifact_directory(
                child,
                excluded_gold_hashes=excluded_hashes,
            )
            for child in sorted(root.iterdir())
            if child.is_dir()
        ]

    def _validate_stage2_children(self) -> list[tuple[Path, dict[str, Any]]]:
        root = self.settings.literature_v2_stage2_root
        if not root.is_dir():
            return []
        return [
            (document_dir, validate_stage2_artifact_set(document_dir))
            for provider_dir in sorted(root.iterdir())
            if provider_dir.is_dir()
            for document_dir in sorted(provider_dir.iterdir())
            if document_dir.is_dir()
            and document_dir.name != "cache"
            and (document_dir / "stage2_report.json").is_file()
        ]

    def _validate_stage3a_children(self) -> list[tuple[Path, dict[str, Any]]]:
        root = self.settings.literature_v2_stage3a_root
        if not root.is_dir():
            return []
        return [
            (document_dir, validate_stage3a_artifact_set(document_dir))
            for provider_dir in sorted(root.iterdir())
            if provider_dir.is_dir()
            for document_dir in sorted(provider_dir.iterdir())
            if document_dir.is_dir()
            and document_dir.name != "cache"
            and (document_dir / "stage3a_report.json").is_file()
        ]

    def _validate_stage3b_children(self) -> list[tuple[Path, dict[str, Any]]]:
        root = self.settings.literature_v2_stage3b_root
        if not root.is_dir():
            return []
        return [
            (document_dir, validate_stage3b_artifact_set(document_dir))
            for provider_dir in sorted(root.iterdir())
            if provider_dir.is_dir()
            for document_dir in sorted(provider_dir.iterdir())
            if document_dir.is_dir()
            and document_dir.name != "cache"
            and (document_dir / "stage3b_report.json").is_file()
        ]

    def _validate_stage3c_children(self) -> list[tuple[Path, dict[str, Any]]]:
        root = self.settings.literature_v2_stage3c_root
        if not root.is_dir():
            return []
        reports: list[tuple[Path, dict[str, Any]]] = []
        for provider_dir in sorted(root.iterdir()):
            if not provider_dir.is_dir():
                continue
            for document_dir in sorted(provider_dir.iterdir()):
                if not document_dir.is_dir() or document_dir.name == "cache":
                    continue
                active_dir = self._active_revision_dir(
                    document_dir,
                    pointer_name="stage3c_active_revision.json",
                    required_report="stage3c_report.json",
                )
                if active_dir is not None:
                    reports.append((active_dir, validate_stage3c_artifact_set(active_dir)))
        return reports

    def _validate_stage4a_children(self) -> list[tuple[Path, dict[str, Any]]]:
        root = self.settings.literature_v2_stage4a_root
        if not root.is_dir():
            return []
        reports: list[tuple[Path, dict[str, Any]]] = []
        for provider_dir in sorted(root.iterdir()):
            if not provider_dir.is_dir():
                continue
            for document_dir in sorted(provider_dir.iterdir()):
                if not document_dir.is_dir() or document_dir.name == "cache":
                    continue
                active_dir = self._active_revision_dir(
                    document_dir,
                    pointer_name="stage4a_active_revision.json",
                    required_report="stage4a_report.json",
                )
                if active_dir is not None:
                    reports.append((active_dir, validate_stage4a_artifact_set(active_dir)))
        return reports

    def _validate_stage4b_children(self) -> list[tuple[Path, dict[str, Any]]]:
        root = self.settings.literature_v2_stage4b_root
        if not root.is_dir():
            return []
        reports: list[tuple[Path, dict[str, Any]]] = []
        for provider_dir in sorted(root.iterdir()):
            if not provider_dir.is_dir():
                continue
            for document_dir in sorted(provider_dir.iterdir()):
                if not document_dir.is_dir() or document_dir.name == "cache":
                    continue
                active_dir = self._active_revision_dir(
                    document_dir,
                    pointer_name="stage4b_active_revision.json",
                    required_report=(
                        "ai_final_review_report.json"
                        if self._active_pointer_has_authority(
                            document_dir,
                            pointer_name="stage4b_active_revision.json",
                            authority="ai_final_delegated",
                        )
                        else "review_report.json"
                    ),
                )
                if active_dir is not None:
                    validation = (
                        validate_ai_final_artifact_set(active_dir)
                        if (active_dir / "ai_final_review_report.json").is_file()
                        else validate_stage4b_artifact_set(active_dir)
                    )
                    reports.append((active_dir, validation))
        return reports

    @staticmethod
    def _active_pointer_has_authority(
        document_dir: Path,
        *,
        pointer_name: str,
        authority: str,
    ) -> bool:
        path = document_dir / pointer_name
        if not path.is_file():
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return bool(payload.get("review_authority") == authority)
        except (OSError, ValueError, TypeError):
            return False

    def _validate_literature_releases(self) -> list[tuple[Path, dict[str, Any]]]:
        root = self.settings.literature_release_root
        if not root.is_dir():
            return []
        reports: list[tuple[Path, dict[str, Any]]] = []
        for path in sorted(root.glob("*/*/release_manifest.json")):
            issues: list[str] = []
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                package_path = Path(str(payload["reviewed_artifact_path"]))
                if not package_path.is_absolute():
                    package_path = self.settings.project_root / package_path
                if not package_path.is_file():
                    issues.append("reviewed_artifact_missing")
                elif self._checksum(package_path) != payload.get("package_sha256"):
                    issues.append("reviewed_artifact_hash_mismatch")
                if payload.get("version") != "literature-release-v1":
                    issues.append("release_version_mismatch")
                if int(payload.get("formal_measurement_orphan", -1)) != 0:
                    issues.append("formal_measurement_orphan_nonzero")
            except (KeyError, OSError, ValueError, TypeError) as exc:
                issues.append(str(exc))
            reports.append(
                (
                    path.parent,
                    {
                        "valid": not issues,
                        "status": "valid" if not issues else "corrupt",
                        "issues": issues,
                    },
                )
            )
        return reports

    @staticmethod
    def _active_revision_dir(
        document_dir: Path,
        *,
        pointer_name: str,
        required_report: str,
    ) -> Path | None:
        """Resolve an append-only active revision pointer without escaping its document."""

        pointer_path = document_dir / pointer_name
        if not pointer_path.is_file():
            return document_dir if (document_dir / required_report).is_file() else None
        try:
            pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
            relative_path = Path(str(pointer["relative_path"]))
            if relative_path.is_absolute():
                return None
            target = (document_dir / relative_path).resolve()
            if not target.is_relative_to(document_dir.resolve()):
                return None
            if not (target / required_report).is_file():
                return None
            return target
        except (KeyError, OSError, ValueError, TypeError):
            return None

    def _specs(self) -> tuple[ArtifactSpec, ...]:
        document_ids = self.settings.pilot_document_ids
        final_specs = tuple(
            ArtifactSpec(
                artifact_id=f"source.final_package.{document_id}",
                artifact_family=f"final_package/{document_id}",
                artifact_type="final_package_v311",
                path=(self.settings.unified_interim_dir / document_id / "final_package_v311.json"),
                status="source",
                document_ids=(document_id,),
            )
            for document_id in document_ids
        )
        gold_paths = sorted(self.settings.gold_dir.glob("*.json"))
        gold_specs = tuple(
            ArtifactSpec(
                artifact_id=f"source.gold.{path.stem}",
                artifact_family=f"gold/{path.stem}",
                artifact_type="gold_assertions",
                path=path,
                status="source",
                document_ids=self._json_document_ids(path),
            )
            for path in gold_paths
        )
        raw_paths = sorted(self.settings.unified_interim_dir.glob("*/audit_v311/*.raw.json"))
        real_route_log = self.settings.evaluation_path("deepseek_real_route_validation.json")
        raw_specs = tuple(
            ArtifactSpec(
                artifact_id=f"source.deepseek_raw.{index}",
                artifact_family=f"deepseek_raw/{index}",
                artifact_type="deepseek_raw_log",
                path=path,
                status="source",
                source_files=(
                    self.settings.evaluation_path(self.settings.deepseek_v311_usage_name),
                ),
                document_ids=self._raw_log_document_ids(path),
            )
            for index, path in enumerate(raw_paths, start=1)
        )
        aggregate_route_spec = ArtifactSpec(
            artifact_id="source.deepseek_route_validation_aggregate",
            artifact_family="deepseek_route_validation_aggregate",
            artifact_type="deepseek_route_validation_aggregate",
            path=real_route_log,
            status="source",
            document_ids=self._json_document_ids(real_route_log),
        )
        final_ids = tuple(item.artifact_id for item in final_specs)
        gold_ids = tuple(item.artifact_id for item in gold_specs)
        raw_ids = (
            *tuple(item.artifact_id for item in raw_specs),
            aggregate_route_spec.artifact_id,
        )
        routing_id = "source.routing_policy"
        baseline_id = "source.baseline_report"
        extraction_id = "current.extraction_review"
        usage_id = "current.llm_usage"
        report_id = "current.evaluation_report_json"
        review_id = "current.human_review_template"
        routing_policy = ArtifactSpec(
            artifact_id=routing_id,
            artifact_family="routing_policy",
            artifact_type="routing_policy_yaml",
            path=self.settings.deepseek_routing_config,
            status="source",
        )
        baseline = ArtifactSpec(
            artifact_id=baseline_id,
            artifact_family="baseline_report",
            artifact_type="baseline_report",
            path=self.settings.evaluation_path(self.settings.pilot_baseline_report_name),
            status="source",
            document_ids=document_ids,
        )
        extraction_review = ArtifactSpec(
            artifact_id=extraction_id,
            artifact_family="extraction_review",
            artifact_type="extraction_review",
            path=self.settings.review_path(self.settings.pilot_extraction_workbook_name),
            status="current",
            depends_on=final_ids,
            source_files=tuple(
                self.settings.unified_interim_dir / document_id / "final_package_v311.json"
                for document_id in document_ids
            ),
            document_ids=document_ids,
        )
        usage = ArtifactSpec(
            artifact_id=usage_id,
            artifact_family="llm_usage",
            artifact_type="llm_usage",
            path=self.settings.evaluation_path(self.settings.deepseek_v311_usage_name),
            status="current",
            depends_on=raw_ids,
            source_files=(*tuple(raw_paths), real_route_log),
            document_ids=document_ids,
        )
        report_json_path = self.settings.evaluation_path(
            f"{self.settings.pilot_report_stem}_report.json"
        )
        review_template_path = self.settings.review_path(self.settings.pilot_review_template_name)
        ai_review_id = "local.ai_review_workbook"
        ai_candidate_id = "local.ai_reviewed_extraction_candidate"
        ai_metadata_id = "local.ai_review_metadata"
        ai_report_id = "local.ai_review_validation_report"
        ai_followup_report_id = "local.ai_review_followup_report"
        ai_review_path = self.settings.review_path(self.settings.ai_review_workbook_name)
        ai_candidate_path = self.settings.review_path(self.settings.ai_review_candidate_name)
        specs = (
            *final_specs,
            *gold_specs,
            *raw_specs,
            aggregate_route_spec,
            routing_policy,
            baseline,
            extraction_review,
            ArtifactSpec(
                artifact_id=review_id,
                artifact_family="human_review_template",
                artifact_type="human_review_template",
                path=review_template_path,
                status="current",
                depends_on=(extraction_id,),
                source_files=(extraction_review.path,),
                supersedes=(self.settings.review_path("pilot_human_review_improved.xlsx"),),
                document_ids=document_ids,
            ),
            ArtifactSpec(
                artifact_id=ai_review_id,
                artifact_family="ai_review_workbook",
                artifact_type="ai_review_workbook",
                path=ai_review_path,
                status="local_private",
                depends_on=(extraction_id,),
                source_files=(
                    extraction_review.path,
                    review_template_path,
                ),
                document_ids=document_ids,
            ),
            ArtifactSpec(
                artifact_id=ai_candidate_id,
                artifact_family="ai_reviewed_extraction_candidate",
                artifact_type="ai_reviewed_extraction_candidate",
                path=ai_candidate_path,
                status="local_private",
                depends_on=(extraction_id, ai_review_id),
                source_files=(
                    extraction_review.path,
                    ai_review_path,
                ),
                document_ids=document_ids,
            ),
            ArtifactSpec(
                artifact_id=ai_metadata_id,
                artifact_family="ai_review_metadata",
                artifact_type="ai_review_metadata",
                path=self.settings.review_path(self.settings.ai_review_metadata_name),
                status="local_private",
                depends_on=(ai_review_id, ai_candidate_id),
                source_files=(ai_review_path, ai_candidate_path),
                document_ids=document_ids,
            ),
            ArtifactSpec(
                artifact_id=ai_report_id,
                artifact_family="ai_review_validation_report",
                artifact_type="ai_review_validation_report",
                path=self.settings.evaluation_path(self.settings.ai_review_validation_report_name),
                status="local_private",
                depends_on=(ai_candidate_id, ai_metadata_id),
                source_files=(ai_candidate_path,),
                document_ids=document_ids,
            ),
            ArtifactSpec(
                artifact_id=ai_followup_report_id,
                artifact_family="ai_review_followup_report",
                artifact_type="ai_review_followup_report",
                path=self.settings.evaluation_path(self.settings.ai_review_followup_report_name),
                status="local_private",
                depends_on=(ai_report_id,),
                source_files=(ai_review_path, ai_candidate_path),
                document_ids=document_ids,
            ),
            ArtifactSpec(
                artifact_id="local.ai_review_attestation",
                artifact_family="ai_review_attestation",
                artifact_type="ai_review_attestation",
                path=self.settings.evaluation_path(self.settings.ai_review_attestation_name),
                status="local_private",
                depends_on=(ai_report_id, ai_followup_report_id),
                source_files=(
                    self.settings.evaluation_path(self.settings.ai_review_validation_report_name),
                    self.settings.evaluation_path(self.settings.ai_review_followup_report_name),
                ),
                document_ids=document_ids,
            ),
            usage,
            ArtifactSpec(
                artifact_id=report_id,
                artifact_family="evaluation_report_json",
                artifact_type="evaluation_report_json",
                path=report_json_path,
                status="current",
                depends_on=(
                    extraction_id,
                    usage_id,
                    routing_id,
                    baseline_id,
                    *gold_ids,
                ),
                source_files=(
                    extraction_review.path,
                    usage.path,
                    routing_policy.path,
                    baseline.path,
                    *tuple(item.path for item in gold_specs),
                ),
                document_ids=document_ids,
            ),
            ArtifactSpec(
                artifact_id="current.evaluation_report_markdown",
                artifact_family="evaluation_report_markdown",
                artifact_type="evaluation_report_markdown",
                path=self.settings.evaluation_path(f"{self.settings.pilot_report_stem}_report.md"),
                status="current",
                depends_on=(report_id,),
                source_files=(report_json_path,),
                document_ids=document_ids,
            ),
            ArtifactSpec(
                artifact_id="current.evaluation_diff",
                artifact_family="evaluation_diff",
                artifact_type="evaluation_diff",
                path=self.settings.evaluation_path(f"{self.settings.pilot_report_stem}_diff.csv"),
                status="current",
                depends_on=(report_id, baseline_id),
                source_files=(report_json_path, baseline.path),
                document_ids=document_ids,
            ),
            ArtifactSpec(
                artifact_id="current.llm_usage_report",
                artifact_family="llm_usage_report",
                artifact_type="llm_usage_report",
                path=self.settings.evaluation_path(self.settings.deepseek_v311_usage_report_name),
                status="current",
                depends_on=(usage_id,),
                source_files=(usage.path,),
                document_ids=document_ids,
            ),
            *self._validation_specs(
                routing_id=routing_id,
                extraction_id=extraction_id,
                review_id=review_id,
                baseline_id=baseline_id,
                report_id=report_id,
                document_ids=document_ids,
            ),
        )
        return specs

    def _validation_specs(
        self,
        *,
        routing_id: str,
        extraction_id: str,
        review_id: str,
        baseline_id: str,
        report_id: str,
        document_ids: tuple[str, ...],
    ) -> tuple[ArtifactSpec, ...]:
        route_csv = self.settings.evaluation_path(
            f"{self.settings.deepseek_route_validation_stem}.csv"
        )
        architecture_sources = (
            self.settings.project_root / "README.md",
            self.settings.project_root / "docs/PROJECT_SPEC.md",
            self.settings.project_root / "docs/ARCHITECTURE.md",
        )
        return (
            ArtifactSpec(
                artifact_id="current.route_validation_csv",
                artifact_family="route_validation_csv",
                artifact_type="deepseek_route_validation_csv",
                path=route_csv,
                status="current",
                depends_on=(routing_id,),
                source_files=(self.settings.deepseek_routing_config,),
                document_ids=document_ids,
            ),
            ArtifactSpec(
                artifact_id="current.route_validation_markdown",
                artifact_family="route_validation_markdown",
                artifact_type="deepseek_route_validation_markdown",
                path=self.settings.evaluation_path(
                    f"{self.settings.deepseek_route_validation_stem}.md"
                ),
                status="current",
                depends_on=("current.route_validation_csv",),
                source_files=(route_csv,),
                document_ids=document_ids,
            ),
            ArtifactSpec(
                artifact_id="current.report_scope_validation",
                artifact_family="report_scope_validation",
                artifact_type="report_scope_validation",
                path=self.settings.evaluation_path(self.settings.report_scope_validation_name),
                status="current",
                depends_on=(report_id,),
                source_files=(
                    self.settings.evaluation_path(f"{self.settings.pilot_report_stem}_report.json"),
                ),
                document_ids=document_ids,
            ),
            ArtifactSpec(
                artifact_id="current.diff_baseline_validation",
                artifact_family="diff_baseline_validation",
                artifact_type="diff_baseline_validation",
                path=self.settings.evaluation_path(self.settings.diff_baseline_validation_name),
                status="current",
                depends_on=(baseline_id,),
                source_files=(
                    self.settings.evaluation_path(self.settings.pilot_baseline_report_name),
                ),
                document_ids=document_ids,
            ),
            ArtifactSpec(
                artifact_id="current.review_workbook_validation",
                artifact_family="review_workbook_validation",
                artifact_type="review_workbook_validation",
                path=self.settings.evaluation_path(self.settings.review_workbook_validation_name),
                status="current",
                depends_on=(review_id,),
                source_files=(self.settings.review_path(self.settings.pilot_review_template_name),),
                document_ids=document_ids,
            ),
            ArtifactSpec(
                artifact_id="current.architecture_dependency_map",
                artifact_family="architecture_dependency_map",
                artifact_type="architecture_dependency_map",
                path=self.settings.evaluation_path("architecture_dependency_map.md"),
                status="current",
                depends_on=(routing_id,),
                source_files=architecture_sources,
                document_ids=document_ids,
            ),
            ArtifactSpec(
                artifact_id="current.project_alignment_report",
                artifact_family="project_alignment_report",
                artifact_type="project_alignment_report",
                path=self.settings.evaluation_path("project_alignment_report.md"),
                status="current",
                depends_on=("current.architecture_dependency_map",),
                source_files=(
                    self.settings.evaluation_path("architecture_dependency_map.md"),
                    self.settings.project_root / "backend/services/artifact_manifest.py",
                ),
                document_ids=document_ids,
            ),
            ArtifactSpec(
                artifact_id="current.cli_validation_report",
                artifact_family="cli_validation_report",
                artifact_type="cli_validation_report",
                path=self.settings.evaluation_path("cli_validation_report.md"),
                status="current",
                depends_on=("current.project_alignment_report",),
                source_files=(
                    self.settings.project_root / "backend/cli.py",
                    self.settings.project_root / "Makefile",
                ),
                document_ids=document_ids,
            ),
        )

    def _entry(
        self,
        spec: ArtifactSpec,
        registered_at: str,
    ) -> ArtifactManifestEntry:
        exists = spec.path.is_file()
        checksum = self._checksum(spec.path) if exists else ""
        native = self._read_native_metadata(
            spec.path,
            spec.artifact_type,
        )
        compatible_schema_versions = self._compatible_versions(
            native.schema_version,
            self.settings.current_extraction_schema_version,
        )
        compatible_routing_versions = self._compatible_versions(
            native.routing_policy_version,
            self.settings.current_routing_policy_version,
        )
        artifact_created_at = (
            datetime.fromtimestamp(
                spec.path.stat().st_mtime,
                tz=UTC,
            ).isoformat()
            if exists
            else None
        )
        return ArtifactManifestEntry(
            artifact_id=spec.artifact_id,
            artifact_family=spec.artifact_family,
            artifact_type=spec.artifact_type,
            path=self._relative(spec.path),
            schema_version=native.schema_version,
            routing_policy_version=native.routing_policy_version,
            native_schema_version=native.schema_version,
            native_routing_policy_version=native.routing_policy_version,
            compatible_schema_versions=compatible_schema_versions,
            compatible_routing_policy_versions=(compatible_routing_versions),
            metadata_source=native.metadata_source,
            metadata_verified=native.metadata_verified,
            registered_at=registered_at,
            artifact_created_at=artifact_created_at,
            depends_on_artifact_ids=list(spec.depends_on),
            source_files=[self._relative(source) for source in spec.source_files],
            document_ids=list(spec.document_ids),
            status=spec.status,
            supersedes=[self._relative(old) for old in spec.supersedes if old.exists()],
            checksum=checksum,
            file_exists=exists,
            checksum_valid=exists,
        )

    def _read_native_metadata(
        self,
        path: Path,
        artifact_type: str,
    ) -> NativeMetadata:
        if not path.is_file():
            return NativeMetadata()
        suffix = path.suffix.casefold()
        if suffix == ".json":
            return self._json_metadata(path, artifact_type)
        if suffix == ".csv":
            return self._csv_metadata(path, artifact_type)
        if suffix in {".xlsx", ".xlsm"}:
            return self._excel_metadata(path)
        if suffix in {".yaml", ".yml"}:
            return self._yaml_metadata(path)
        if suffix == ".md":
            return self._markdown_metadata(path, artifact_type)
        return NativeMetadata()

    def _json_metadata(
        self,
        path: Path,
        artifact_type: str,
    ) -> NativeMetadata:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return NativeMetadata(
                artifact_semantics_valid=False,
                metadata_source="content:json:unreadable",
            )
        if not isinstance(payload, dict):
            return NativeMetadata(
                artifact_semantics_valid=False,
                metadata_source="content:json",
            )
        schema = self._version_value(payload.get("schema_version"))
        routing = self._version_value(payload.get("routing_policy_version"))
        document_ids = self._document_ids_from_payload(payload)
        semantics_valid = True
        is_aggregate = isinstance(payload.get("calls"), list)
        metadata_source = "content:json"
        if artifact_type == "deepseek_raw_log":
            semantics_valid = (
                "audit_verdict" in payload and "raw_content" in payload and not is_aggregate
            )
            sidecar = self._usage_sidecar_metadata(path)
            if sidecar is not None:
                routing = sidecar.routing_policy_version
                document_ids = sidecar.document_ids
                metadata_source = "content:json+sidecar:deepseek_v3_1_1_usage.csv"
        elif artifact_type == "deepseek_route_validation_aggregate":
            semantics_valid = is_aggregate
        elif artifact_type == "final_package_v311":
            semantics_valid = bool(payload.get("package_id")) and isinstance(
                payload.get("document"), dict
            )
        elif artifact_type == "gold_assertions":
            semantics_valid = bool(payload.get("document_id")) and schema != "unknown"
        elif artifact_type in {
            "baseline_report",
            "evaluation_report_json",
        }:
            semantics_valid = isinstance(payload.get("documents"), dict)
        return NativeMetadata(
            schema_version=schema,
            routing_policy_version=routing,
            document_ids=document_ids,
            metadata_source=metadata_source,
            metadata_verified=(schema != "unknown" or routing != "unknown"),
            artifact_semantics_valid=semantics_valid,
            is_aggregate=is_aggregate,
        )

    def _csv_metadata(
        self,
        path: Path,
        artifact_type: str,
    ) -> NativeMetadata:
        try:
            with path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
        except (OSError, csv.Error):
            return NativeMetadata(
                artifact_semantics_valid=False,
                metadata_source="content:csv:unreadable",
            )
        schema = self._single_value(rows, "schema_version")
        routing = self._single_value(rows, "routing_policy_version")
        document_ids = tuple(
            sorted({str(row["document_id"]) for row in rows if row.get("document_id")})
        )
        metadata_source = "content:csv"
        sidecar = self._sidecar_for_type(path, artifact_type)
        if sidecar is not None:
            if schema == "unknown":
                schema = sidecar.schema_version
            if routing == "unknown":
                routing = sidecar.routing_policy_version
            if not document_ids:
                document_ids = sidecar.document_ids
            metadata_source = f"{metadata_source}+{sidecar.metadata_source}"
        return NativeMetadata(
            schema_version=schema,
            routing_policy_version=routing,
            document_ids=document_ids,
            metadata_source=metadata_source,
            metadata_verified=(schema != "unknown" or routing != "unknown"),
        )

    def _excel_metadata(self, path: Path) -> NativeMetadata:
        try:
            workbook = load_workbook(path, read_only=True, data_only=True)
        except (OSError, ValueError, BadZipFile):
            return NativeMetadata(
                artifact_semantics_valid=False,
                metadata_source="content:excel:unreadable",
            )
        values: dict[str, Any] = {}
        if "Metadata" in workbook.sheetnames:
            for row in workbook["Metadata"].iter_rows(values_only=True):
                if len(row) >= 2 and row[0]:
                    values[str(row[0])] = row[1]
        document_ids: set[str] = set()
        for sheet_name in ("Documents", "Document_Review"):
            if sheet_name not in workbook.sheetnames:
                continue
            rows = workbook[sheet_name].iter_rows(values_only=True)
            headers = next(rows, ())
            if "document_id" not in headers:
                continue
            index = headers.index("document_id")
            document_ids.update(str(row[index]) for row in rows if len(row) > index and row[index])
        schema = self._version_value(values.get("schema_version"))
        routing = self._version_value(values.get("routing_policy_version"))
        return NativeMetadata(
            schema_version=schema,
            routing_policy_version=routing,
            document_ids=tuple(sorted(document_ids)),
            metadata_source=(
                "content:excel:Metadata+Document" if values else "content:excel:Document"
            ),
            metadata_verified=(schema != "unknown" or routing != "unknown"),
        )

    def _yaml_metadata(self, path: Path) -> NativeMetadata:
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            return NativeMetadata(
                artifact_semantics_valid=False,
                metadata_source="content:yaml:unreadable",
            )
        routing = self._version_value(payload.get("version") if isinstance(payload, dict) else None)
        return NativeMetadata(
            routing_policy_version=routing,
            metadata_source="content:yaml",
            metadata_verified=routing != "unknown",
            artifact_semantics_valid=isinstance(payload, dict),
        )

    def _markdown_metadata(
        self,
        path: Path,
        artifact_type: str,
    ) -> NativeMetadata:
        sidecar = self._sidecar_for_type(path, artifact_type)
        if sidecar is not None:
            return NativeMetadata(
                schema_version=sidecar.schema_version,
                routing_policy_version=sidecar.routing_policy_version,
                document_ids=sidecar.document_ids,
                metadata_source=sidecar.metadata_source,
                metadata_verified=sidecar.metadata_verified,
            )
        return NativeMetadata(metadata_source="content:markdown")

    def _sidecar_for_type(
        self,
        path: Path,
        artifact_type: str,
    ) -> NativeMetadata | None:
        sidecar: Path | None = None
        if artifact_type == "evaluation_report_markdown":
            sidecar = path.with_suffix(".json")
        elif artifact_type == "llm_usage_report":
            sidecar = self.settings.evaluation_path(self.settings.deepseek_v311_usage_name)
        elif artifact_type == "deepseek_route_validation_markdown":
            sidecar = path.with_suffix(".csv")
        elif artifact_type in {
            "evaluation_diff",
            "report_scope_validation",
        }:
            sidecar = self.settings.evaluation_path(
                f"{self.settings.pilot_report_stem}_report.json"
            )
        if sidecar is None or not sidecar.is_file():
            return None
        metadata = self._read_native_metadata(
            sidecar,
            ("evaluation_report_json" if sidecar.suffix == ".json" else "sidecar"),
        )
        return NativeMetadata(
            schema_version=metadata.schema_version,
            routing_policy_version=metadata.routing_policy_version,
            document_ids=metadata.document_ids,
            metadata_source=f"sidecar:{self._relative(sidecar)}",
            metadata_verified=metadata.metadata_verified,
        )

    def _usage_sidecar_metadata(
        self,
        raw_path: Path,
    ) -> NativeMetadata | None:
        usage_path = self.settings.evaluation_path(self.settings.deepseek_v311_usage_name)
        if not usage_path.is_file():
            return None
        request_id = raw_path.name.removesuffix(".raw.json")
        with usage_path.open(encoding="utf-8", newline="") as handle:
            row = next(
                (item for item in csv.DictReader(handle) if item.get("request_id") == request_id),
                None,
            )
        if row is None:
            return None
        return NativeMetadata(
            routing_policy_version=self._version_value(row.get("routing_policy_version")),
            document_ids=((str(row["document_id"]),) if row.get("document_id") else ()),
            metadata_source=f"sidecar:{self._relative(usage_path)}",
            metadata_verified=True,
        )

    def _document_ids_from_payload(
        self,
        payload: dict[str, Any],
    ) -> tuple[str, ...]:
        document_ids: set[str] = set()
        if payload.get("document_id"):
            document_ids.add(str(payload["document_id"]))
        document = payload.get("document")
        if isinstance(document, dict) and document.get("document_id"):
            document_ids.add(str(document["document_id"]))
        documents = payload.get("documents")
        if isinstance(documents, dict):
            document_ids.update(str(key) for key in documents)
        calls = payload.get("calls")
        if isinstance(calls, list):
            document_ids.update(
                str(item["document_id"])
                for item in calls
                if isinstance(item, dict) and item.get("document_id")
            )
        return tuple(sorted(document_ids))

    def _json_document_ids(self, path: Path) -> tuple[str, ...]:
        if not path.is_file():
            return ()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ()
        return self._document_ids_from_payload(payload) if isinstance(payload, dict) else ()

    def _raw_log_document_ids(self, path: Path) -> tuple[str, ...]:
        metadata = self._usage_sidecar_metadata(path)
        if metadata is not None:
            return metadata.document_ids
        for document_id in self.settings.pilot_document_ids:
            if document_id in path.parts:
                return (document_id,)
        return ()

    def _single_value(
        self,
        rows: list[dict[str, str]],
        field: str,
    ) -> str:
        values = {
            str(row[field]).strip() for row in rows if row.get(field) and str(row[field]).strip()
        }
        return next(iter(values)) if len(values) == 1 else "unknown"

    def _version_value(self, value: Any) -> str:
        return str(value).strip() if value else "unknown"

    def _compatible_versions(
        self,
        native: str,
        current: str,
    ) -> list[str]:
        if native == "unknown":
            return []
        return list(dict.fromkeys((native, current)))

    def _attestation_validation_row(self) -> dict[str, Any]:
        path = self.settings.evaluation_path("release_attestation.json")
        passed = False
        details = "attestation_missing"
        if path.is_file() and self.manifest_path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                expected = self._checksum(self.manifest_path)
                actual = str(payload.get("manifest_checksum") or "")
                passed = actual == expected
                details = f"expected={expected};actual={actual}"
            except (OSError, ValueError):
                details = "attestation_unreadable"
        return self._validation_row(
            "release_attestation_manifest_checksum_matches",
            None,
            passed,
            details,
        )

    def _has_dependency_cycle(
        self,
        entries: list[ArtifactManifestEntry],
    ) -> bool:
        graph = {item.artifact_id: item.depends_on_artifact_ids for item in entries}
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node: str) -> bool:
            if node in visiting:
                return True
            if node in visited:
                return False
            visiting.add(node)
            for dependency in graph.get(node, []):
                if visit(dependency):
                    return True
            visiting.remove(node)
            visited.add(node)
            return False

        return any(visit(node) for node in graph)

    def _validation_row(
        self,
        check_code: str,
        artifact_id: str | None,
        passed: bool,
        details: str,
    ) -> dict[str, Any]:
        return {
            "check_code": check_code,
            "artifact_id": artifact_id,
            "passed": passed,
            "details": details,
        }

    def _absolute(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.settings.project_root / path

    def _relative(self, path: Path) -> str:
        resolved = path.resolve()
        try:
            return str(resolved.relative_to(self.settings.project_root))
        except ValueError:
            return str(resolved)

    def _checksum(self, path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()
