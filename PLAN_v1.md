# Amex Default Prediction - ML Pipeline 方案 (v1)

> 状态: **待执行**
> 创建时间: 2026-04-01

## 核心发现

| 项目 | 值 |
|------|-----|
| 客户数 | 458,913 |
| 每客户语句数 | 13条/月 |
| 特征数 | 190列 |
| 默认率 | 26% (class 1), 74% (class 0) |
| 高缺失列 | 30列 (>50%缺失) |
| 评估指标 | MGG (Mean Gini + Gini Top 4%) |

## 架构

```
Polars LazyFrame (内存优化) → 时间序列聚合 → LightGBM → Kaggle 提交
```

## 项目结构

```
src/
├── __init__.py
├── config.py          # AmexDataConfig, TrainingConfig
├── data_loading.py    # AmexDataLoader (Polars LazyFrame)
├── features.py        # AmexFeatureEngineer
├── metrics.py         # gini(), gini_top_4_percent(), mgg()
├── train.py           # AmexModelTrainer (LightGBM)
├── inference.py       # AmexInference
└── pipeline.py       # AmexPipeline (主管道)
```

## Phase 1: 项目初始化 + 数据加载

- 添加 `.gitignore`
- `src/config.py` - 配置数据类
- `src/data_loading.py` - AmexDataLoader
  - Polars LazyFrame 懒加载
  - 分批处理客户 (batch_size=50000)
  - Parquet 缓存转换

## Phase 2: 特征工程

`src/features.py` - AmexFeatureEngineer

### 聚合策略

| 特征前缀 | 类型 | 聚合方式 |
|---------|------|---------|
| S_ | Spend | mean, std, max, last |
| P_ | Payment | mean, last, trend |
| D_ | Delinquency | mean, max, last, count |
| B_ | Balance | mean, last, min |
| R_ | Risk | mean, max, last |

### 高缺失列处理
- 添加 `_is_null` 二元指标
- 使用 `last` 聚合（忽略 NaN）
- 不使用 mean/std（会传播缺失）

## Phase 3: MGG 指标

`src/metrics.py`

```python
def gini(actual, predicted) -> float
def gini_top_4_percent(actual, predicted) -> float
def mgg(actual, predicted) -> float
class MGGMetric  # LightGBM callback
```

## Phase 4: LightGBM 训练

`src/train.py` - AmexModelTrainer

### 应对类别不均衡
1. **scale_pos_weight** = n_neg / n_pos ≈ 2.86
2. **Stratified K-Fold** - 确保每折类别比例一致

### 参数
```python
n_estimators: 1000
learning_rate: 0.05
max_depth: 7
num_leaves: 64
early_stopping: 100
n_folds: 5
```

## Phase 5: 推理 + Pipeline

- `src/inference.py` - AmexInference
  - 加载多折模型
  - 批量推理
  - 生成 submission.csv

- `src/pipeline.py` - 串联所有模块

## 依赖

```
polars>=1.39.3
lightgbm
scikit-learn
numpy
```

## 验证方式

1. 5-Fold CV 中计算 MGG
2. 对比训练/验证集 MGG 差异
3. 检查特征重要性 (top 50)
