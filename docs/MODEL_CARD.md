# Exploratory Property Model Card

## Intended use

Models provide exploratory ranking for synthetic WPU experiments. Supported
targets are dry peel, wet peel, and viscosity. They are not validated property
predictors.

## Pipeline

- Leakage-aware pre-experiment or post-characterization feature scope.
- Median numeric imputation.
- Most-frequent categorical imputation and one-hot encoding.
- Comparison against a median baseline.
- ElasticNet, random forest, and extremely randomized tree candidates.
- Deterministic held-out evaluation and five-fold cross-validation.

Each trained model writes a JSON model card and joblib artifact under
`data/models/`. The card records the selected algorithm, MAE, RMSE, R²,
cross-validation mean and standard deviation, sample count, feature names,
training ranges, data version, diagnostics, and feature importance.

## Recommendation use

Only pre-experiment models rank generated candidates. Uncertainty is estimated
from ensemble spread when available, otherwise from cross-validation MAE. OOD
scores use standardized distance to historical experiments. Neither value is a
calibrated probability.

## Limitations

- Small synthetic training sample.
- Simplified descriptors and no molecular representation.
- Correlation is not causation.
- Random splits may overestimate generalization to new chemistry.
- Predictions outside historical support are unreliable.
- A model that does not beat the median baseline is explicitly flagged.

Prospective laboratory validation and qualified scientific review are required.

## Real-data promotion gate

No model may be presented as a real material-property predictor until the
licensed dataset manifest is complete, units and test methods are reconciled,
chemistry or formulation families are grouped across train/test splits, leakage
checks pass, and held-out performance is reported against the median baseline.
Replacing synthetic rows does not by itself satisfy scientific validation.
