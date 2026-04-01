# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is the **Amex Default Prediction** Kaggle competition repository. The goal is to predict whether a credit card holder will default.

## Data Structure

Located in `data/`:
- `train_data.csv` (~5.5M rows, ~16GB) - Training features with customer_ID and S_2 (statement date)
- `train_labels.csv` (~458K rows) - Training labels (customer_ID, target: 0/1)
- `test_data.csv` (~10.4M rows, ~34GB) - Test features for prediction
- `sample_submission.csv` (~924K rows) - Submission format (customer_ID, prediction)

### Feature Groups (anonymized)
- **S_** features - Spend-related
- **P_** features - Payment-related
- **D_** features - Delinquency-related
- **B_** features - Balance-related
- **R_** features - Risk-related

### Data Characteristics
- Each customer can have multiple statements (time series)
- Statement date in `S_2` column (YYYY-MM-DD format)
- Many columns contain missing values
- Features are already aggregated/normalized (float values 0-2+ range)

## Development Guidelines

### Environment
- Python with pandas for data loading (memory-intensive, consider chunking)
- For large file processing, use `chunksize` parameter or polars for memory efficiency

### Modeling Approach
- Binary classification problem (default: yes/no)
- Evaluation metric: MGG (Mean Gini + Gini top 4%)
- Feature engineering opportunities: time-based aggregations per customer

### Data Loading Example
```python
import pandas as pd

# Load labels
labels = pd.read_csv('data/train_labels.csv')

# Load train data in chunks due to size
train = pd.read_csv('data/train_data.csv', chunksize=1000000)
for chunk in train:
    process(chunk)
```

## TODO
- Initialize project structure with source code
- Add modeling pipeline
- Add evaluation metrics
