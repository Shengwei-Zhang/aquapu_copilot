"""Environment-backed application configuration."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class PathResolver:
    """Resolve project artifacts independently of the process working directory."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.expanduser().resolve()

    def resolve(self, value: Path) -> Path:
        value = value.expanduser()
        return value.resolve() if value.is_absolute() else (self.project_root / value).resolve()

    def portable(self, value: str | Path) -> str:
        """Store project-owned paths without binding state to one checkout location."""

        path = Path(value).expanduser()
        resolved = path.resolve() if path.is_absolute() else self.resolve(path)
        try:
            return resolved.relative_to(self.project_root).as_posix()
        except ValueError:
            return resolved.as_posix()

    def restore(self, value: str | Path) -> Path:
        """Resolve a persisted path, including records from a moved checkout."""

        path = Path(value).expanduser()
        if not path.is_absolute():
            return self.resolve(path)
        if path.exists():
            return path.resolve()
        # Older job records stored absolute paths.  Once a checkout is moved,
        # rebase project-owned data paths onto the current project root.
        if "data" in path.parts:
            data_index = path.parts.index("data")
            candidate = self.resolve(Path(*path.parts[data_index:]))
            if candidate.exists():
                return candidate
        return path.resolve()

    def resolve_database_url(self, database_url: str) -> str:
        """Anchor relative SQLite URLs to the project instead of process cwd."""

        parsed = make_url(database_url)
        if parsed.get_backend_name() != "sqlite" or parsed.database in {
            None,
            "",
            ":memory:",
        }:
            return database_url
        database_path = Path(parsed.database).expanduser()
        if database_path.is_absolute():
            return database_url
        resolved = self.resolve(database_path)
        return parsed.set(database=resolved.as_posix()).render_as_string(hide_password=False)


class Settings(BaseSettings):
    """Validated settings loaded from environment variables or a local .env file."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    project_root: Path = PROJECT_ROOT
    data_dir: Path = Path("data")
    review_output_dir: Path = Path("data/review")
    evaluation_output_dir: Path = Path("data/evaluation")
    gold_dir: Path = Path("evaluation/gold")
    current_routing_policy_version: str = "ds-routing-v1.4"
    current_extraction_schema_version: str = "unified-literature-pilot-finalization-v3.1.1"
    human_review_required_document_count: int = Field(default=2, ge=1)
    human_review_p0_expected_min: int = Field(default=42, ge=1)
    human_review_p0_expected_max: int = Field(default=50, ge=1)
    pilot_document_ids_csv: str = "LIT-BF8CB545F1A3,LIT-BCAE462C8926"
    pilot_extraction_workbook_name: str = "unified_extraction_review_v3_1_1.xlsx"
    pilot_review_template_name: str = "pilot_human_review_template.xlsx"
    pilot_review_in_progress_name: str = "pilot_human_review_in_progress.xlsx"
    pilot_review_approved_name: str = "pilot_human_review_approved.xlsx"
    pilot_baseline_report_name: str = "unified_extraction_v3_1_report.json"
    pilot_report_stem: str = "unified_extraction_v3_1_1"
    deepseek_v311_usage_name: str = "deepseek_v3_1_1_usage.csv"
    deepseek_v311_usage_report_name: str = "deepseek_v3_1_1_usage_report.md"
    deepseek_route_validation_stem: str = "deepseek_route_validation_v1_3"
    routing_policy_summary_name: str = "routing_policy_v1_3.md"
    report_scope_validation_name: str = "report_scope_validation.csv"
    diff_baseline_validation_name: str = "diff_baseline_validation.csv"
    review_workbook_validation_name: str = "review_workbook_validation.csv"
    artifact_manifest_name: str = "artifact_manifest.json"
    ai_review_workbook_name: str = "ai_review/pilot_human_review_gpt56_reviewed.xlsx"
    ai_review_candidate_name: str = "ai_review/unified_extraction_review_v3_1_1_ai_reviewed.xlsx"
    ai_review_metadata_name: str = "ai_review/ai_review_metadata.json"
    ai_review_validation_report_name: str = "ai_review_validation_report.md"
    ai_review_followup_report_name: str = "ai_review_followup_report.md"
    ai_review_attestation_name: str = "ai_review_attestation.json"
    heterogeneous_batch_manifest: Path = Path("data/evaluation/heterogeneous_pilot_batch_1.csv")
    heterogeneous_interim_root: Path = Path("data/interim/heterogeneous_batch_1")
    heterogeneous_review_root: Path = Path("data/review/heterogeneous_batch_1")
    heterogeneous_evaluation_root: Path = Path("data/evaluation/heterogeneous_batch_1")
    literature_v2_config: Path = Path("config/literature_extraction_v2.yaml")
    literature_v2_corpus_root: Path = Path("data/real_data/literature")
    literature_v2_manifest_path: Path = Path(
        "data/real_data/literature/01_manifest/corpus_manifest.csv"
    )
    literature_v2_parsed_root: Path = Path("data/real_data/literature/02_parsed/documents")
    literature_v2_stage2_root: Path = Path("data/real_data/literature/03_stage2/documents")
    literature_v2_stage3a_root: Path = Path("data/real_data/literature/04_stage3a/documents")
    literature_v2_stage3b_root: Path = Path("data/real_data/literature/05_stage3b/documents")
    literature_v2_stage3c_root: Path = Path("data/real_data/literature/07_stage3c/documents")
    literature_v2_stage4a_root: Path = Path("data/real_data/literature/08_stage4a/documents")
    literature_v2_stage4a2_root: Path = Path("data/real_data/literature/09_stage4a2/documents")
    literature_v2_stage4b_root: Path = Path("data/real_data/literature/10_stage4b1/documents")
    literature_release_root: Path = Path("data/real_data/literature/13_releases")
    literature_job_root: Path = Path("data/real_data/literature/12_jobs")
    literature_upload_root: Path = Path("data/real_data/literature/12_uploads")
    literature_max_upload_size_mb: int = Field(default=250, ge=1, le=2048)
    literature_v2_reports_root: Path = Path("data/real_data/literature/06_reports")
    literature_v2_dry_run_reports_root: Path = Path("data/real_data/literature/06_reports/dry_run")

    app_env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    public_demo: bool = False
    api_access_token: str | None = Field(
        default=None,
        validation_alias=AliasChoices("AQUAPU_API_TOKEN", "API_ACCESS_TOKEN"),
        repr=False,
    )
    single_process_mode: bool = False
    bootstrap_demo_data: bool = False
    internal_api_host: str = "127.0.0.1"
    internal_api_port: int = 8765

    database_url: str = "sqlite:///./data/aquapu.db"
    chroma_persist_dir: Path = Path("./data/chroma")
    model_artifact_dir: Path = Path("./data/models")
    report_artifact_dir: Path = Path("./data/reports")
    upload_dir: Path = Path("./data/uploads")
    max_upload_size_mb: int = 10
    mass_balance_warning_min_pct: float = 98.0
    mass_balance_warning_max_pct: float = 102.0

    llm_provider: Literal["mock", "openai", "azure_openai", "deepseek"] = "mock"
    llm_model: str | None = None
    embedding_model: str | None = None
    embedding_provider: Literal["mock", "local"] = "mock"

    openai_api_key: str | None = Field(default=None, repr=False)
    openai_base_url: str | None = None
    deepseek_api_key: str | None = Field(default=None, repr=False)
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_flash_model: str = "deepseek-v4-flash"
    deepseek_pro_model: str = "deepseek-v4-pro"
    deepseek_routing_config: Path = Path("config/deepseek_routing.yaml")
    deepseek_routing_policy_version: str = "ds-routing-v1.4"
    deepseek_connect_timeout_seconds: float = 20.0
    deepseek_flash_read_timeout_seconds: float = 120.0
    deepseek_pro_read_timeout_seconds: float = 240.0
    deepseek_pro_max_read_timeout_seconds: float = 300.0
    deepseek_flash_max_concurrency: int = Field(default=4, ge=1, le=8)
    deepseek_pro_max_concurrency: int = Field(default=3, ge=1, le=8)
    deepseek_allow_model_fallback: bool = False
    deepseek_enable_real_api_tests: bool = False
    aquapu_allow_real_api: bool = False
    deepseek_log_token_usage: bool = True
    deepseek_routing_cache_dir: Path = Path("./data/cache/deepseek_routing")
    deepseek_routing_usage_path: Path = Path("./data/evaluation/deepseek_routing_usage.csv")
    deepseek_routing_report_json_path: Path = Path("./data/evaluation/deepseek_routing_report.json")
    deepseek_routing_report_markdown_path: Path = Path(
        "./data/evaluation/deepseek_routing_report.md"
    )
    deepseek_extraction_model: str | None = None
    deepseek_complex_model: str | None = None
    deepseek_timeout_seconds: float = 60.0
    deepseek_max_retries: int = 2
    deepseek_max_concurrency: int = Field(default=3, ge=1, le=8)
    deepseek_backoff_seconds: float = 0.5
    deepseek_repair_retries: int = 1
    llm_cache_dir: Path = Path("./data/cache/llm")
    llm_usage_report_path: Path = Path("./data/evaluation/llm_usage_report.csv")
    literature_interim_dir: Path = Path("./data/interim")
    metadata_review_dir: Path = Path("./data/review/metadata")
    experiment_review_dir: Path = Path("./data/review/experiments")
    unified_interim_dir: Path = Path("./data/interim/unified")
    unified_review_dir: Path = Path("./data/review/unified")
    unified_cache_dir: Path = Path("./data/cache/unified")
    unified_usage_report_path: Path = Path("./data/evaluation/unified_llm_usage_report.csv")
    local_ocr_command: str | None = None

    azure_openai_api_key: str | None = Field(default=None, repr=False)
    azure_openai_endpoint: str | None = None
    azure_openai_api_version: str | None = None
    azure_openai_deployment: str | None = None
    azure_openai_embedding_deployment: str | None = None

    frontend_api_base_url: str = "http://localhost:8000"

    @model_validator(mode="after")
    def resolve_project_paths(self) -> "Settings":
        if self.deepseek_routing_policy_version != self.current_routing_policy_version:
            raise ValueError("DeepSeek and current routing policy versions must match.")
        resolver = PathResolver(self.project_root)
        self.project_root = resolver.project_root
        self.database_url = resolver.resolve_database_url(self.database_url)
        for field_name in (
            "data_dir",
            "review_output_dir",
            "evaluation_output_dir",
            "gold_dir",
            "chroma_persist_dir",
            "model_artifact_dir",
            "report_artifact_dir",
            "upload_dir",
            "deepseek_routing_config",
            "deepseek_routing_cache_dir",
            "deepseek_routing_usage_path",
            "deepseek_routing_report_json_path",
            "deepseek_routing_report_markdown_path",
            "heterogeneous_batch_manifest",
            "heterogeneous_interim_root",
            "heterogeneous_review_root",
            "heterogeneous_evaluation_root",
            "literature_v2_config",
            "literature_v2_corpus_root",
            "literature_v2_manifest_path",
            "literature_v2_parsed_root",
            "literature_v2_stage2_root",
            "literature_v2_stage3a_root",
            "literature_v2_stage3b_root",
            "literature_v2_stage3c_root",
            "literature_v2_stage4a_root",
            "literature_v2_stage4a2_root",
            "literature_v2_stage4b_root",
            "literature_release_root",
            "literature_job_root",
            "literature_upload_root",
            "literature_v2_reports_root",
            "literature_v2_dry_run_reports_root",
            "llm_cache_dir",
            "llm_usage_report_path",
            "literature_interim_dir",
            "metadata_review_dir",
            "experiment_review_dir",
            "unified_interim_dir",
            "unified_review_dir",
            "unified_cache_dir",
            "unified_usage_report_path",
        ):
            setattr(self, field_name, resolver.resolve(getattr(self, field_name)))
        return self

    def portable_path(self, value: str | Path) -> str:
        """Return a relocatable representation for a project-owned path."""

        return PathResolver(self.project_root).portable(value)

    def restore_path(self, value: str | Path) -> Path:
        """Resolve a relocatable or legacy persisted path for this checkout."""

        return PathResolver(self.project_root).restore(value)

    @property
    def pilot_document_ids(self) -> tuple[str, ...]:
        return tuple(
            value.strip() for value in self.pilot_document_ids_csv.split(",") if value.strip()
        )

    def review_path(self, filename: str) -> Path:
        return self.review_output_dir / filename

    def evaluation_path(self, filename: str) -> Path:
        return self.evaluation_output_dir / filename


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide immutable configuration view."""

    return Settings()
