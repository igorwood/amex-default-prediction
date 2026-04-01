# Amex Default Prediction - 项目实施报告

> **日期**: 2026-04-01
> **项目**: Kaggle Amex Default Prediction 竞赛
> **目标**: 预测信用卡客户是否会违约

---

## 目录

1. [项目概述](#1-项目概述)
2. [数据理解](#2-数据理解)
3. [评估指标详解](#3-评估指标详解)
4. [算法选择](#4-算法选择)
5. [特征工程](#5-特征工程)
6. [模型训练](#6-模型训练)
7. [实施架构](#7-实施架构)
8. [验证结果](#8-验证结果)
9. [技术细节](#9-技术细节)

---

## 1. 项目概述

### 1.1 业务背景

美国运通（American Express）信用卡违约预测竞赛是 Kaggle 历史上的知名竞赛之一。任务是预测信用卡客户在未来 120 天内是否会违约（default）。

### 1.2 业务约束

| 约束 | 说明 |
|------|------|
| **内存限制** | 训练数据 ~16GB，无法一次性加载 |
| **时间跨度** | 每客户 13 个月历史数据 |
| **评估指标** | 必须使用 MGG (Mean Gini + Gini Top 4%) |

### 1.3 技术约束

| 约束 | 影响 |
|------|------|
| 大规模数据 | 必须使用 Polars LazyFrame 分批处理 |
| 类别不平衡 | 26% 违约率，需要特殊处理 |
| 时间序列 | 每客户多行记录，需要聚合 |

---

## 2. 数据理解

### 2.1 数据规模

| 数据集 | 行数 | 大小 | 客户数 |
|--------|------|------|--------|
| train_data | 5,468,073 | 16.4 GB | 458,913 |
| test_data | 10,381,198 | 33.8 GB | 924,621 |
| train_labels | 458,913 | 30 MB | 458,913 |
| sample_submission | 924,621 | 62 MB | 924,621 |

### 2.2 特征分类

| 前缀 | 含义 | 数量 | 示例 |
|------|------|------|------|
| **S_** | Spend (消费) | 22 | S_2, S_3, S_5 |
| **P_** | Payment (支付) | 3 | P_2, P_3, P_4 |
| **D_** | Delinquency (逾期) | 96 | D_39, D_42, D_44 |
| **B_** | Balance (余额) | 40 | B_1, B_2, B_11 |
| **R_** | Risk (风险) | 28 | R_1, R_2, R_3 |

**总计**: 190 个原始特征

### 2.3 时间结构

```
客户: 0000099d6bd597052cdcda90ffabf56573fe9d7c79be5fbac11a8ed792feb62a
├── 2017-03-09: 记录1 (S_2=statement date)
├── 2017-04-07: 记录2
├── 2017-05-28: 记录3
├── 2017-06-13: 记录4
├── ...
└── 2018-03-31: 记录13

每客户: 13 条月度语句
```

### 2.4 数据质量

| 问题 | 影响 | 处理方式 |
|------|------|---------|
| 117 列有缺失值 | 聚合时自动忽略 | 使用 last/max 聚合 |
| 30 列 >50% 缺失 | mean/std 不稳定 | 添加 null_ratio 特征 |
| 混合类型列 | Polars 识别为 String | 强制转换为 Float64 |

---

## 3. 评估指标详解

### 3.1 为什么不用传统指标？

| 指标 | 问题 | 原因 |
|------|------|------|
| **Accuracy** | 74% 非违约 | 全部预测 0 就有 74% 准确率 |
| **Precision** | 依赖阈值 | 需要设定阈值，不够稳定 |
| **Recall** | 依赖阈值 | 同上 |
| **AUC-ROC** | 只看全局 | 不区分头部尾部差异 |

### 3.2 MGG (Mean Gini + Gini Top 4%)

#### 3.2.1 公式

```
MGG = 0.5 × (Gini + Gini_top4%)
```

#### 3.2.2 Gini 系数

**定义**: 衡量模型区分正负类的能力

```
Gini = 2 × AUC - 1
```

**含义**:
- Gini = 0: 随机猜测
- Gini = 1: 完美预测
- Gini < 0: 比随机更差

**数学推导**:
```
Gini = Σ(2i - n - 1) × y_true[i] × y_pred[i] / (n × (n-1) × μ)

其中:
- i = 排名位置 (1 到 n)
- y_true = 按预测值排序的真实标签
- y_pred = 预测值（已排序）
- μ = 真实标签均值
```

#### 3.2.3 Gini_top4%

**定义**: Top 4% 预测中的捕获率比值

```
Gini_top4% = (top_4% 违约率) / (整体违约率)
```

**含义**:
- Gini_top4% = 1: 随机
- Gini_top4% = 4+: 高风险客户被正确识别
- Gini_top4% = 25: 全部捕获（理想）

**业务解释**: 银行最关心的是能否把最可能违约的客户识别出来。如果模型的前 4% 高风险预测中，违约率是整体的 4 倍，说明模型头部识别能力很强。

#### 3.2.4 MGG 特性

```
MGG = 0.5 × (0.90 + 3.72) = 2.31
```

| 组成 | 权重 | 衡量内容 |
|------|------|---------|
| Gini | 50% | 全局排名质量 |
| Gini_top4% | 50% | 头部识别能力 |

### 3.3 AUC 详解

#### 3.3.1 ROC 曲线

```
True Positive Rate (TPR) = TP / (TP + FN)
False Positive Rate (FPR) = FP / (FP + TN)
```

```
TPR
 │
 │╲
 │ ╲
 │  ╲
 │   ╲  ← ROC 曲线
 │    ╲
 │     ╲
 │      ╲
 └────────── FPR
  0        1
```

#### 3.3.2 AUC 计算 (Python 实现)

```python
def _fast_auc(y_true, y_pred):
    """AUC 计算: 曲线下面积"""
    # 1. 按预测值降序排列
    order = np.argsort(y_pred)[::-1]
    y_true_sorted = y_true[order]

    # 2. 计算 ROC 曲线点
    n_pos = np.sum(y_true)
    n_neg = len(y_true) - n_pos

    tps = np.cumsum(y_true_sorted)
    fps = np.cumsum(1 - y_true_sorted)

    tpr = tps / n_pos
    fpr = fps / n_neg

    # 3. 添加原点并计算面积
    tpr = np.concatenate([[0], tpr])
    fpr = np.concatenate([[0], fpr])

    return auc(fpr, tpr)
```

---

## 4. 算法选择

### 4.1 候选算法对比

| 算法 | 优点 | 缺点 | 选择 |
|------|------|------|------|
| **LightGBM** | 高效、原生支持缺失值 | - | ✅ |
| XGBoost | 成熟稳定 | 内存占用更高 | - |
| CatBoost | 原生类别特征 | 训练较慢 | - |
| Neural Network | 复杂模式 | 需要更多数据 | - |
| Logistic Regression | 可解释 | 线性假设 | - |

### 4.2 为什么选择 LightGBM？

1. **内存效率**: 基于直方图的决策树算法，内存占用低
2. **原生支持缺失值**: 不需要填充
3. **高效**: O(n × feature × log(n_leaf))
4. **类别不平衡**: scale_pos_weight 参数
5. **竞赛验证**: Amex 竞赛前排方案普遍使用

### 4.3 决策树 vs 梯度提升

#### 决策树
```
特征: P_2_last
阈值: 0.5
       P_2_last < 0.5
              │
     ┌────────┴────────┐
     │                   │
    Yes                 No
   违约?               继续
```

#### 梯度提升
```python
# 第 1 棵树
pred_1 = tree_1(features)

# 第 2 棵树 (学习残差)
pred_2 = tree_2(features, residual(y - pred_1))

# 最终预测
final_pred = sum(tree_i) × learning_rate
```

### 4.4 GBDT (Gradient Boosting Decision Tree)

```python
# 目标: 最小化损失函数
# L = -[y × log(p) + (1-y) × log(1-p)]

# 梯度下降
gradient = ∂L/∂pred = pred - y

# 每轮添加一棵树拟合负梯度
new_tree = fit(features, -gradient)
pred = pred + learning_rate × new_tree
```

---

## 5. 特征工程

### 5.1 问题定义

每客户 13 行记录 → 每客户 1 行特征

### 5.2 聚合策略

#### 5.2.1 聚合函数定义

| 函数 | 公式 | 业务含义 |
|------|------|---------|
| **mean** | Σx_i / n | 平均行为 |
| **std** | √(Σ(x_i - μ)² / n) | 行为稳定性 |
| **max** | max(x_i) | 峰值风险 |
| **min** | min(x_i) | 最低点 |
| **last** | x_13 | 最近行为 |
| **first** | x_1 | 早期行为 |
| **sum** | Σx_i | 累计量 |
| **count** | n (非空) | 活跃度 |
| **trend** | (last - first) / n | 趋势方向 |

#### 5.2.2 业务驱动的前缀策略

| 前缀 | 类型 | 聚合 | 原因 |
|------|------|------|------|
| S_ | Spend | mean, std, max, **last** | 近期消费最重要 |
| P_ | Payment | mean, **last**, **trend** | 支付趋势预测违约 |
| D_ | Delinquency | mean, max, **last**, count | 逾期次数+程度 |
| B_ | Balance | mean, **last**, min | 债务水平 |
| R_ | Risk | mean, max, **last** | 风险评分 |

**粗体**: 特别重要的聚合方式

#### 5.2.3 示例: P_2 (支付) 聚合

```
原始数据 (13 个月):
P_2: [0.93, 0.93, 0.95, 0.94, ..., 0.93, 0.96]

聚合结果:
P_2_mean:   0.942  (平均支付率)
P_2_std:    0.021  (支付稳定性)
P_2_max:    0.960  (最好支付)
P_2_last:   0.960  (最近支付)
P_2_trend:  0.005  (略有好转趋势)
```

### 5.3 高缺失值处理

#### 5.3.1 问题

30 列缺失率 > 50%，例如 D_87 缺失 99.93%。

#### 5.3.2 策略

| 策略 | 实现 | 原因 |
|------|------|------|
| 添加 null_ratio | col.is_null().mean() | 缺失本身有预测性 |
| 使用 last 聚合 | 忽略 NaN | 避免 mean 被拉低 |
| 不使用 mean/std | - | 会传播缺失 |

#### 5.3.3 为什么缺失有预测性？

```
D_87 缺失 99.93% ← 这本身就是一个强信号

可能原因:
1. 新客户，还没有 D_87 相关记录
2. 该产品未激活
3. 数据采集问题

无论哪种原因，缺失都与违约相关
```

### 5.4 特征数量

```
原始特征: 190 列
× 聚合数: 4-5 个
= 粗略估计: 700-800 列

实际: 660 列 (过滤了不存在的列和字符串列)
```

---

## 6. 模型训练

### 6.1 类别不平衡处理

#### 6.1.1 问题

```
非违约: 340,085 (74.1%)
违约:   118,828 (25.9%)
比值:   2.86 : 1
```

#### 6.1.2 scale_pos_weight

```python
scale_pos_weight = n_neg / n_pos = 340085 / 118828 ≈ 2.86
```

**作用**: 调整损失函数

```
标准 Logloss:
L = -[y × log(p) + (1-y) × log(1-p)]

加权 Logloss:
L = -[y × log(p) + (1-y) × log(1-p)] × scale_pos_weight
```

**效果**: 正类（违约）错误惩罚 2.86 倍

#### 6.1.3 Stratified K-Fold

```python
from sklearn.model_selection import StratifiedKFold

kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 确保每折类别比例一致
# Fold 1: 74.1% 非违约, 25.9% 违约
# Fold 2: 74.1% 非违约, 25.9% 违约
# ...
```

### 6.2 超参数

```python
params = {
    'objective': 'binary',        # 二分类
    'metric': 'auc',              # 训练时用 AUC，验证时用 MGG
    'boosting_type': 'gbdt',      # 传统梯度提升

    # 树结构
    'max_depth': 7,               # 最大深度
    'num_leaves': 64,             # 叶子节点数 (< 2^7)

    # 正则化
    'reg_alpha': 0.1,             # L1 正则
    'reg_lambda': 0.1,            # L2 正则
    'min_child_samples': 100,     # 最小样本数

    # 采样
    'subsample': 0.8,             # 行采样 80%
    'colsample_bytree': 0.8,      # 列采样 80%

    # 学习
    'n_estimators': 1000,        # 最大树数
    'learning_rate': 0.05,        # 学习率
    'scale_pos_weight': 2.86,     # 类别权重
}
```

### 6.3 早停 (Early Stopping)

```python
early_stopping_rounds = 100

# 如果验证集 AUC 连续 100 轮不提升，停止训练
# 防止过拟合
```

---

## 7. 实施架构

### 7.1 模块结构

```
src/
├── config.py           # 配置类
├── data_loading.py     # Polars LazyFrame 数据加载
├── features.py         # 特征工程
├── metrics.py          # MGG 指标实现
├── train.py            # LightGBM 训练
├── inference.py        # 推理模块
└── pipeline.py         # 主管道
```

### 7.2 数据流

```
┌─────────────────────────────────────────────────────────────────┐
│                          数据加载                                │
│  pl.scan_csv() → LazyFrame → 分批处理 → customer_ID 过滤         │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                        特征工程                                  │
│  group_by('customer_ID').agg([                                 │
│      pl.col('P_2').mean().alias('P_2_mean'),                  │
│      pl.col('P_2').last().alias('P_2_last'),                   │
│      ...                                                        │
│  ])                                                             │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                         模型训练                                  │
│  LightGBM → 5-Fold CV → OOF predictions → MGG evaluation       │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                          推理                                    │
│  Test data → Feature Engineering → Ensemble predict → Submission│
└─────────────────────────────────────────────────────────────────┘
```

### 7.3 内存优化策略

| 策略 | 实现 | 效果 |
|------|------|------|
| LazyFrame | scan_csv() | 不加载数据 |
| 谓词下推 | filter() | 只读取需要的行 |
| 列裁剪 | select() | 只读取需要的列 |
| 分批处理 | batch_size=50000 | 控制内存峰值 |
| Parquet 缓存 | write_parquet() | 加速重复运行 |

---

## 8. 验证结果

### 8.1 测试配置

| 配置 | 值 |
|------|-----|
| 客户数 | 5,000 (1.1%) |
| 特征数 | 660 |
| Fold | 3 |
| n_estimators | 100 |
| 违约率 | 25.7% |

### 8.2 核心指标

| 指标 | 值 | 解释 |
|------|-----|------|
| **Gini** | 0.902 | 排名能力优秀 |
| **Gini_top4%** | 3.72 | 头部识别强 |
| **MGG** | 2.31 | 综合指标优秀 |
| **Valid AUC** | 0.950 | 泛化能力可接受 |

### 8.3 Top 10 特征重要性

| 排名 | 特征 | 前缀 | 重要性 | 业务含义 |
|------|------|------|--------|---------|
| 1 | P_2_last | Payment | 22,189 | 最近支付率 |
| 2 | P_2_mean | Payment | 1,168 | 平均支付率 |
| 3 | B_1_last | Balance | 757 | 最近余额 |
| 4 | D_42_max | Delinquency | 671 | 最大逾期 |
| 5 | B_18_last | Balance | 660 | 最近余额 |

### 8.4 业务解读

```
P_2 = 支付率 (Payment Rate)

高 P_2_last → 近期支付率高 → 不太可能违约
低 P_2_last → 近期支付率低 → 可能违约

B_1 = 余额 (Balance)

高 B_1_last → 高债务 → 可能违约
低 B_1_last → 低债务 → 不太可能违约
```

---

## 9. 技术细节

### 9.1 Polars vs Pandas

| 方面 | Pandas | Polars |
|------|--------|--------|
| 内存 | 全量加载 | LazyFrame |
| API | 立即求值 | 延迟求值 |
| 线程 | 单线程 | 多线程 |
| 缺失值 | NaN | null |

### 9.2 LightGBM 内存优化

```python
# LightGBM 使用直方图算法
# 将连续值离散化为 bin

Continuous: 0.1, 0.3, 0.5, 0.7, 0.9
   ↓
Histogram:  bin_1(0-0.2), bin_2(0.2-0.4), ...

内存: O(bin_count × feature) 而不是 O(n × feature)
```

### 9.3 MGG 计算代码

```python
def mgg(actual, predicted):
    """MGG = 0.5 × (Gini + Gini_top4%)"""
    gini_score = gini(actual, predicted)
    gini_top = gini_top_4_percent(actual, predicted)
    return 0.5 * (gini_score + gini_top)


def gini(actual, predicted):
    """Gini = 2 × AUC - 1"""
    auc = fast_auc(actual, predicted)
    return auc * 2 - 1


def gini_top_4_percent(actual, predicted, top_pct=0.04):
    """Gini_top4% = (top_4% 违约率) / (整体违约率)"""
    n = len(actual)
    n_top = max(1, int(n * top_pct))

    # 取 top 4% 预测
    top_idx = np.argsort(predicted)[-n_top:]
    top_default_rate = np.mean(actual[top_idx])
    overall_default_rate = np.mean(actual)

    return top_default_rate / overall_default_rate
```

### 9.4 已知限制

| 限制 | 影响 | 改进方向 |
|------|------|---------|
| 小样本验证 | 可能高估性能 | 全量数据测试 |
| 仅 100 轮 | 可能未收敛 | 增加至 500+ |
| 仅 3 Fold | 估计不稳定 | 改为 5 Fold |
| 固定超参 | 非最优 | 网格搜索 |

---

## 附录 A: 参考文献

1. [Kaggle Amex Default Prediction](https://www.kaggle.com/competitions/amex-default-prediction)
2. [LightGBM Documentation](https://lightgbm.readthedocs.io/)
3. [Polars User Guide](https://docs.pola.rs/)

## 附录 B: 术语表

| 术语 | 定义 |
|------|------|
| AUC | Area Under ROC Curve，ROC 曲线下面积 |
| Gini | 2×AUC - 1，衡量排名能力 |
| MGG | Mean Gini + Gini Top 4%，竞赛指标 |
| default | 违约 |
| OOF | Out-of-Fold，交叉验证的验证集预测 |
