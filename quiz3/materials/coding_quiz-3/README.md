# Coding Quiz 3 — MDS5020 Data Mining

## English

In Coding Quiz 3, we completed the following tasks:

### Q1 — Build a Naive Bayes Classifier from Scratch
Implemented a Gaussian Naive Bayes classifier manually without using sklearn's built-in NB model. Computed class priors and likelihoods from training data, performed prediction on the golf dataset, and evaluated training accuracy.

### Q2 — Ensemble Learning with Voting Classifiers
Built and tuned three base classifiers on the diabetes dataset:
- **Decision Tree**: best `max_depth` selected via GridSearchCV from `[1, 5, 15, 20, 25]`
- **Random Forest**: best `n_estimators` selected via GridSearchCV from `[50, 100, 200]`
- **Gaussian NB**: default parameters

Constructed both a **soft voting** and a **hard voting** ensemble classifier using the three tuned base models. Compared test-set accuracy across all five models.

### Q3 — Fixing Data Leakage in a Pipeline
Identified and corrected three data leakage flaws in a provided SVM pipeline (RBF kernel + PCA + SMOTE):
1. `StandardScaler` was fitted on the full dataset before the train-test split
2. `PCA` was fitted on the full dataset before the train-test split
3. `SMOTE` resampled the full dataset before splitting, causing synthetic samples to leak into the test set

Fixed by wrapping all preprocessing steps inside an `imblearn.pipeline.Pipeline` and performing the train-test split first. Reported the leak-free 5-fold CV F1 score and test F1 score.

### Q4 — Impact of Scaling Strategies on KNN
Evaluated KNN model performance on the bank marketing dataset under four feature engineering settings:
- **With pdays + StandardScaler**
- **With pdays + Normalizer**
- **Without pdays + StandardScaler**
- **Without pdays + Normalizer**

Used `make_column_transformer` with `make_column_selector` to build preprocessing pipelines, and `GridSearchCV` (5-fold, AUC-ROC) to select the optimal K from `[100, 200, 300, 400, 500, 600]`.

---

## 中文

在 Coding Quiz 3 中，我们完成了以下任务：

### Q1 — 手动实现朴素贝叶斯分类器
不使用 sklearn 内置 NB 模型，从零手动实现高斯朴素贝叶斯分类器。在高尔夫数据集上计算类先验概率和似然概率，进行预测，并评估训练准确率。

### Q2 — 集成学习：投票分类器
在糖尿病数据集上构建并调优三个基础分类器：
- **决策树**：通过 GridSearchCV 从 `[1, 5, 15, 20, 25]` 中选取最优 `max_depth`
- **随机森林**：通过 GridSearchCV 从 `[50, 100, 200]` 中选取最优 `n_estimators`
- **高斯 NB**：使用默认参数

基于三个调优后的基础模型，构建**软投票**和**硬投票**集成分类器，并在测试集上比较所有五个模型的准确率。

### Q3 — 修复 Pipeline 中的数据泄漏
识别并修复提供代码中 SVM Pipeline（RBF 核 + PCA + SMOTE）的三处数据泄漏缺陷：
1. `StandardScaler` 在数据集分割前对全量数据进行了 fit
2. `PCA` 在数据集分割前对全量数据进行了 fit
3. `SMOTE` 在分割前对全量数据进行了重采样，导致合成样本泄漏进测试集

修复方案：先执行训练集/测试集分割，再将所有预处理步骤封装在 `imblearn.pipeline.Pipeline` 中。最终报告无泄漏的 5 折 CV F1 分数和测试集 F1 分数。

### Q4 — 缩放策略对 KNN 的影响
在银行营销数据集上，评估四种特征工程设置下 KNN 模型的性能：
- **包含 pdays + StandardScaler**
- **包含 pdays + Normalizer**
- **不含 pdays + StandardScaler**
- **不含 pdays + Normalizer**

使用 `make_column_transformer` 与 `make_column_selector` 构建预处理 Pipeline，通过 `GridSearchCV`（5 折，AUC-ROC 评分）从 `[100, 200, 300, 400, 500, 600]` 中选取最优 K 值。

---

## File Structure / 文件结构

```
coding_quiz-3/
├── data/                          # Datasets / 数据集
│   ├── diabetes_data.csv          # For Q1, Q2
│   ├── golf.csv                   # For Q1
│   └── bank_marketing_train.csv   # For Q4
├── Q1-build_naive_bayes.py        # Naive Bayes from scratch / 手动实现朴素贝叶斯
├── Q2-ensemble_learning.py        # Voting classifiers / 投票集成分类器
├── Q3-fix_pipeline_leakage.py     # Fix data leakage / 修复数据泄漏
├── Q4-impact_of_scaling.py        # Scaling impact on KNN / 缩放策略对 KNN 的影响
├── answer book-hw3.xlsx           # Answer sheet / 答题表
└── README.md
```

## Results Summary / 结果摘要

| Question | Key Result |
|----------|-----------|
| Q1 | Training Accuracy = 0.7143 |
| Q2 | Best model: Soft Voting (Test Acc = 0.7403) |
| Q3 | Leak-free CV F1 = 0.5283, Test F1 = 0.5060 |
| Q4 | Best setting: With pdays + StandardScaler (AUC = 0.7907) |

