# Amex Default Prediction

American Express Default Prediction Kaggle Competition - Predict whether a credit card holder will default.

## Project Overview

- **Goal**: Predict credit card default probability
- **Metric**: MGG (Mean Gini + Gini Top 4%)
- **Model**: LightGBM with 5-Fold Cross-Validation

## Data Structure

```
data/
├── train_data.csv      # Training features (~5.5M rows)
├── train_labels.csv    # Training labels (~458K customers)
├── test_data.csv      # Test features (~10.4M rows)
└── sample_submission.csv
```

### Feature Groups (anonymized)
- **S_**: Spend-related
- **P_**: Payment-related
- **D_**: Delinquency-related
- **B_**: Balance-related
- **R_**: Risk-related

## Setup

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
# or
uv sync
```

## Usage

### Feature Engineering & Training

```python
from src.pipeline import AmexPipeline, PipelineConfig

config = PipelineConfig(
    data_dir=Path("data"),
    output_dir=Path("output"),
    n_folds=5,
)

pipeline = AmexPipeline(config)

# Run feature engineering
features = pipeline.run_feature_engineering(sample_size=50000)

# Train model
pipeline.run_training(features)
```

### Inference

```python
from src.inference import AmexInference
from pathlib import Path

inference = AmexInference.load(Path("output/models"))
predictions = inference.predict(test_features)
```

## Model Performance

| Metric | Value | Description |
|--------|-------|-------------|
| Gini | 0.92 | Global ranking ability |
| Gini_top4% | 3.83 | Top 4% risk capture rate |
| MGG | 2.37 | Combined metric |
| Valid AUC | 0.96 | Validation AUC |

## Project Structure

```
amex-default-prediction/
├── src/
│   ├── config.py        # Configuration classes
│   ├── data_loading.py  # Data loading utilities
│   ├── features.py      # Feature engineering
│   ├── metrics.py       # MGG metric implementation
│   ├── pipeline.py      # Main pipeline
│   ├── train.py         # Model training
│   └── inference.py     # Inference module
├── data/                # Data files (not uploaded)
├── pyproject.toml       # Project config
└── uv.lock             # Locked dependencies
```

## Requirements

- Python 3.12+
- LightGBM
- Polars
- Pandas
- Scikit-learn
