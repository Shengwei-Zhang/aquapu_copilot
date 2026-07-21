"""Reproducible exploratory baseline modeling for material properties."""

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.domain.modeling import (
    FeatureImportance,
    ModelCard,
    ModelMetric,
    NumericTrainingRange,
    PredictionPoint,
    TrainModelRequest,
)
from backend.domain.schemas import ExperimentDetail
from backend.services.property_analytics import SYNTHETIC_WARNING
from backend.services.property_features import data_version, extract_model_records

MIN_TRAINING_ROWS = 20


def _preprocessor(categorical: list[str], numeric: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="most_frequent",
                                keep_empty_features=True,
                            ),
                        ),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="median", keep_empty_features=True),
                        ),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
        ],
        verbose_feature_names_out=True,
    )


def _algorithms(random_seed: int) -> dict[str, Any]:
    return {
        "median_baseline": DummyRegressor(strategy="median"),
        "elastic_net": ElasticNet(
            alpha=0.1,
            l1_ratio=0.5,
            max_iter=10_000,
            random_state=random_seed,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=120,
            min_samples_leaf=3,
            random_state=random_seed,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=120,
            min_samples_leaf=3,
            random_state=random_seed,
            n_jobs=-1,
        ),
    }


def _metric(
    algorithm: str,
    actual: Any,
    predicted: Any,
    cv_mae: np.ndarray[Any, Any],
) -> ModelMetric:
    r2 = float(r2_score(actual, predicted)) if len(actual) >= 2 else None
    return ModelMetric(
        algorithm=algorithm,
        mae=float(mean_absolute_error(actual, predicted)),
        rmse=math.sqrt(float(mean_squared_error(actual, predicted))),
        r2=r2 if r2 is None or math.isfinite(r2) else None,
        cv_mae_mean=float(np.mean(cv_mae)),
        cv_mae_std=float(np.std(cv_mae)),
    )


def _feature_importance(pipeline: Pipeline) -> list[FeatureImportance]:
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["estimator"]
    names = [str(name) for name in preprocessor.get_feature_names_out()]
    raw = getattr(estimator, "feature_importances_", None)
    if raw is None:
        raw = np.abs(getattr(estimator, "coef_", np.zeros(len(names))))
    values = np.asarray(raw, dtype=float).reshape(-1)
    results = [
        FeatureImportance(
            feature=name.replace("categorical__", "").replace("numeric__", ""),
            importance=max(0.0, float(value)),
        )
        for name, value in zip(names, values, strict=False)
    ]
    results.sort(key=lambda item: item.importance, reverse=True)
    return results[:25]


def train_property_model(
    details: list[ExperimentDetail],
    request: TrainModelRequest,
    artifact_dir: Path,
) -> tuple[ModelCard, Pipeline]:
    """Compare baseline models, persist the best advanced model, and build a card."""

    records, categorical, numeric = extract_model_records(
        details,
        request.target,
        request.model_scope,
    )
    if len(records) < MIN_TRAINING_ROWS:
        msg = (
            f"At least {MIN_TRAINING_ROWS} complete target rows are required; found {len(records)}."
        )
        raise ValueError(msg)
    features = [*categorical, *numeric]
    if request.target in features:
        msg = f"Target leakage detected for {request.target}."
        raise RuntimeError(msg)

    x = pd.DataFrame([{feature: record.get(feature) for feature in features} for record in records])
    y = pd.Series([float(record[request.target]) for record in records])
    experiment_ids = [str(record["experiment_id"]) for record in records]
    indices = list(range(len(records)))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=request.random_seed,
    )
    x_train = x.iloc[train_indices]
    x_test = x.iloc[test_indices]
    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]
    cv = KFold(
        n_splits=min(5, len(train_indices)),
        shuffle=True,
        random_state=request.random_seed,
    )

    metrics: list[ModelMetric] = []
    held_out_predictions: dict[str, np.ndarray[Any, Any]] = {}
    for algorithm, estimator in _algorithms(request.random_seed).items():
        pipeline = Pipeline(
            [
                ("preprocessor", _preprocessor(categorical, numeric)),
                ("estimator", estimator),
            ]
        )
        pipeline.fit(x_train, y_train)
        predicted = np.asarray(pipeline.predict(x_test), dtype=float)
        cv_mae = -cross_val_score(
            pipeline,
            x_train,
            y_train,
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
        )
        metrics.append(_metric(algorithm, y_test, predicted, cv_mae))
        held_out_predictions[algorithm] = predicted

    advanced_metrics = [metric for metric in metrics if metric.algorithm != "median_baseline"]
    selected_metric = min(advanced_metrics, key=lambda metric: metric.cv_mae_mean)
    baseline_metric = next(metric for metric in metrics if metric.algorithm == "median_baseline")
    baseline_outperformed = selected_metric.cv_mae_mean < baseline_metric.cv_mae_mean
    reliability_warning = (
        "The selected model did not outperform the median baseline in "
        "cross-validation; do not rely on its predictions."
        if not baseline_outperformed
        else "Exploratory model only; validate prospectively before any R&D decision."
    )

    selected_pipeline = Pipeline(
        [
            ("preprocessor", _preprocessor(categorical, numeric)),
            (
                "estimator",
                _algorithms(request.random_seed)[selected_metric.algorithm],
            ),
        ]
    )
    selected_pipeline.fit(x, y)
    predicted = held_out_predictions[selected_metric.algorithm]
    prediction_points = [
        PredictionPoint(
            experiment_id=experiment_ids[index],
            actual=float(y.iloc[index]),
            predicted=float(predicted[position]),
            residual=float(y.iloc[index] - predicted[position]),
        )
        for position, index in enumerate(test_indices)
    ]
    ranges = []
    for feature in numeric:
        values = [
            float(record[feature])
            for record in records
            if isinstance(record.get(feature), int | float)
            and math.isfinite(float(record[feature]))
        ]
        if values:
            ranges.append(
                NumericTrainingRange(
                    feature=feature,
                    minimum=min(values),
                    maximum=max(values),
                )
            )

    created_at = datetime.now(UTC)
    version = data_version(records, request.target)
    model_id = f"{request.target}-{request.model_scope}-{created_at.strftime('%Y%m%dT%H%M%S%fZ')}"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / f"{model_id}.joblib"
    card = ModelCard(
        model_id=model_id,
        target=request.target,
        model_scope=request.model_scope,
        selected_algorithm=selected_metric.algorithm,
        created_at=created_at,
        sample_count=len(records),
        feature_names=features,
        categorical_features=categorical,
        numeric_features=numeric,
        numeric_training_ranges=ranges,
        missing_value_strategy=(
            "Median imputation for numeric features; most-frequent imputation and "
            "one-hot encoding for categorical features."
        ),
        metrics=metrics,
        baseline_outperformed=baseline_outperformed,
        reliability_warning=reliability_warning,
        predictions=prediction_points,
        feature_importance=_feature_importance(selected_pipeline),
        artifact_path=str(artifact_path),
        data_version=version,
        synthetic_data_warning=SYNTHETIC_WARNING,
    )
    joblib.dump(
        {
            "pipeline": selected_pipeline,
            "model_card": card.model_dump(mode="json"),
        },
        artifact_path,
    )
    artifact_path.with_suffix(".json").write_text(
        card.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return card, selected_pipeline
