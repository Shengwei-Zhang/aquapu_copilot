"""Schemas for property analytics and baseline modeling."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

PropertyTarget = Literal["dry_peel_n_15mm", "wet_peel_n_15mm", "viscosity_mpas"]
ModelScope = Literal["pre_experiment", "post_characterization"]


class DescriptiveStatistics(BaseModel):
    """Descriptive values for a selected target."""

    count: int = Field(ge=0)
    mean: float | None
    standard_deviation: float | None
    median: float | None
    minimum: float | None
    maximum: float | None
    q1: float | None
    q3: float | None


class GroupComparison(BaseModel):
    """Target summary for one categorical group."""

    group: str
    count: int = Field(ge=0)
    mean: float | None
    median: float | None
    standard_deviation: float | None


class CorrelationResult(BaseModel):
    """Spearman association with pairwise-complete sample count."""

    feature: str
    coefficient: float
    sample_count: int = Field(ge=2)


class PropertyAnalyticsResponse(BaseModel):
    """Missingness, statistics, groups, and correlations for one target."""

    target: PropertyTarget
    total_experiments: int = Field(ge=0)
    available_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    coverage_pct: float = Field(ge=0, le=100)
    statistics: DescriptiveStatistics
    grouped_by: str
    grouped_comparisons: list[GroupComparison]
    correlations: list[CorrelationResult]
    synthetic_data_warning: str


class TrainModelRequest(BaseModel):
    """Baseline model training configuration."""

    target: PropertyTarget
    model_scope: ModelScope = "pre_experiment"
    random_seed: int = 42


class ModelMetric(BaseModel):
    """Held-out and cross-validation metrics for one algorithm."""

    algorithm: str
    mae: float
    rmse: float
    r2: float | None
    cv_mae_mean: float
    cv_mae_std: float


class PredictionPoint(BaseModel):
    """One held-out prediction used by diagnostic plots."""

    experiment_id: str
    actual: float
    predicted: float
    residual: float


class FeatureImportance(BaseModel):
    """Transformed feature contribution or tree importance."""

    feature: str
    importance: float = Field(ge=0)


class NumericTrainingRange(BaseModel):
    """Observed training range used for future OOD checks."""

    feature: str
    minimum: float
    maximum: float


class ModelCard(BaseModel):
    """Persisted, reproducible model metadata and diagnostics."""

    model_id: str
    target: PropertyTarget
    model_scope: ModelScope
    selected_algorithm: str
    created_at: datetime
    sample_count: int = Field(ge=0)
    feature_names: list[str]
    categorical_features: list[str]
    numeric_features: list[str]
    numeric_training_ranges: list[NumericTrainingRange]
    missing_value_strategy: str
    metrics: list[ModelMetric]
    baseline_outperformed: bool
    reliability_warning: str
    predictions: list[PredictionPoint]
    feature_importance: list[FeatureImportance]
    artifact_path: str
    data_version: str
    synthetic_data_warning: str


class ModelSummary(BaseModel):
    """Compact persisted model inventory row."""

    model_id: str
    target: str
    model_scope: str
    selected_algorithm: str
    created_at: datetime
    sample_count: int
    baseline_outperformed: bool


class ModelListResponse(BaseModel):
    """Persisted model inventory."""

    total: int = Field(ge=0)
    items: list[ModelSummary]
