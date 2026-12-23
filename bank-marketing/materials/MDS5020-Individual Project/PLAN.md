# MDS5020 Individual Project — 执行计划（交给执行模型照做）

> 目标：Subtask 1 最大化测试集 AUC；Subtask 2 在 ≤1,200 人约束下最大化测试集利润；
> 同时让 **5 折 CV 报告值尽量贴近测试集真实值**（占 20% 分数）→ 一切以"无泄漏、无选择偏差、可复现"为最高原则。

---

## 0. 已核实的数据事实（规划依据）

| 项 | 结果 | 对计划的影响 |
|---|---|---|
| 训练集 | 26,246 × 20，无缺失，无重复行 | — |
| 测试集 | 8,000 × 19，**`campaign` 有 3 个 NaN**（因此是 float） | 所有 pipeline 必须带缺失值填充（中位数），树模型可原生处理 |
| 正类比例 | y=yes **11.9%** | 不平衡但不极端；**不做重采样/class_weight**（会破坏概率校准，Subtask 2 依赖校准） |
| `pdays` | 96% 为 999（从未联系过） | 拆成 `prev_contacted` 标志 + `pdays`（999→NaN） |
| `default` | `yes` 仅 3 行，测试集没有 | 把 `yes` 并入 `unknown`（无状态替换，无泄漏） |
| `month` / `contact` | 强信号（mar/sep/oct/dec 订阅率 40%+；cellular 15.9% vs telephone 5.3%） | 保留为类别特征 |
| 无 `duration` | 原始数据集中的泄漏字段已被去掉 | 合理 AUC 预期 **0.78–0.82**；若 >0.85 必须排查泄漏 |
| 环境 | Python 3.14.2，sklearn 1.9.1，pandas 3.0.6；lightgbm/xgboost/catboost 未安装但有 cp314 wheel | 第 1 步安装并锁定版本 |

---

## 1. 可复现性约定（全局，必须遵守）

- `SEED = 5020`，写在 `src/config.py`，所有随机源（numpy、模型 `random_state`、CV 切分、搜索）都从它派生。
- **两套固定折**（都用 `StratifiedKFold(n_splits=5, shuffle=True)`）：
  - `TUNE_FOLDS`：`random_state=SEED+1`，只用于超参搜索；
  - `REPORT_FOLDS`：`random_state=SEED`，只用于**最终报告的 CV 数字**和模型比较。
  - 两套折的索引都存成 `results/folds_tune.npy`、`results/folds_report.npy`，后续所有脚本都读这两个文件，不再重新切分。
- 线程固定：`N_JOBS = 4`（写进 config）。LightGBM 加 `deterministic=True, force_row_wise=True`；XGBoost 用 `tree_method="hist"` 和 `random_state`；CatBoost 设 `random_seed` 和 `thread_count=N_JOBS`。
- 超参搜索用 `sklearn.model_selection.RandomizedSearchCV(n_iter=固定值, random_state=SEED, scoring="roc_auc", cv=TUNE_FOLDS, refit=False)`，不引入 Optuna（少一个依赖，所有模型接口一致）。
- `requirements.txt` 锁定精确版本（`pip freeze` 中相关包）。
- 每个脚本把结果写到 `results/`（CSV + OOF 预测 `.npy`），**重跑同一脚本结果必须逐位相同**；执行者需实际重跑一次 `03_screen.py` 验证。

---

## 2. 项目结构

```
src/
  config.py        # 路径、SEED、N_JOBS、成本收益常量（COST=20, BENEFIT=80, CAP_RATE=0.15, TEST_CAP=1200）
  features.py      # load_train/load_test + 无状态特征工程（见 §3）
  pipelines.py     # 每个模型的 Pipeline 构造器 + 搜索空间（见 §4）
  evaluate.py      # cv_evaluate(pipe, folds) -> 每折 AUC/PR-AUC/Brier/LogLoss/利润 + OOF 概率
  profit.py        # 利润矩阵、目标选择规则、按 8000 缩放（见 §6）
  00_make_folds.py
  01_eda.py              # 简要 EDA 图表 → results/eda/
  02_adversarial.py      # 训练/测试分布一致性检查
  03_screen.py           # 所有模型默认/轻调参数筛选
  04_tune.py             # 对入围模型随机搜索
  05_final_cv.py         # 最终候选：REPORT_FOLDS 评估 + 嵌套 CV 校验 + Subtask 2 策略
  06_predict.py          # 全量重训 → 生成两个提交文件 + 格式断言
results/                 # 所有中间结果
submission/              # bank_marketing_test_scores.csv, bank_marketing_test_targets.csv, REPORT.md
requirements.txt
```

---

## 3. 特征工程（`features.py`，只做逐行、无状态的变换 → 可在切分前做而不泄漏）

1. `default`: `'yes' → 'unknown'`。
2. `prev_contacted = (pdays != 999).astype(int)`；`pdays`: 999 → `NaN`。
3. `campaign` 保持数值（NaN 留给 pipeline 内填充）。
4. 类别列：`job, marital, education, default, housing, loan, contact, month, day_of_week, poutcome`。
5. 数值列：`age, campaign, pdays, previous, emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed, prev_contacted`。
6. 目标 `y`: `yes→1, no→0`。

**所有有状态的步骤（填充、缩放、编码、分箱、校准）必须放在 sklearn Pipeline / ColumnTransformer 里，在每折训练部分 fit。** 禁止 target encoding（除非在折内实现，本计划不使用）。

可选 FE（只在 §5 最佳 GBDT 上做 A/B 测试，按 §5 的规则决定是否保留）：`log1p(campaign)`、`campaign` 截断到 99 分位、`euribor3m` 与 `nr.employed` 的差值或比值。默认**不加**。

### 按模型族的预处理

| 族 | 数值 | 类别 |
|---|---|---|
| LR / SVM / KNN | 中位数填充 → StandardScaler；`pdays` 的 NaN 用 0 填（配合 `prev_contacted` 标志） | OneHotEncoder(handle_unknown="ignore") |
| Naive Bayes | 中位数填充 → KBinsDiscretizer(quantile, encode="ordinal") | OrdinalEncoder → CategoricalNB 统一处理 |
| DT / RF | 中位数填充（pdays NaN → -1） | OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1) |
| LightGBM / XGBoost | 保留 NaN（原生处理） | OrdinalEncoder → 作为 categorical（LGBM `categorical_feature`；XGB `enable_categorical=True` 需 pandas category dtype） |
| CatBoost | 保留 NaN | 原始字符串列直接传 `cat_features` |

---

## 4. 候选模型：全部尝试，但分级投入

我同意 **图中允许的模型全部试一遍**——这既是报告里"模型选择"部分的证据，成本也低。但调参预算按"有希望程度"分配，避免在 KNN/NB 上浪费时间，也减少多重比较带来的乐观偏差。

### 第一层：基线族（只做小网格，主要用于报告对比）

| 模型 | 搜索空间 | n_iter |
|---|---|---|
| GaussianNB → 用 **CategoricalNB**（数值分箱） | `n_bins ∈ {5,10,20}`, `alpha ∈ {0.1, 0.5, 1, 3}` | 全网格 12 |
| KNN | `n_neighbors ∈ {25,50,100,200,400}`, `weights ∈ {uniform, distance}`, `p ∈ {1,2}` | 全网格 20 |
| Decision Tree | `max_depth ∈ {3..12}`, `min_samples_leaf ∈ logU[10,500]`, `criterion ∈ {gini, entropy}`, `ccp_alpha ∈ {0,1e-4,5e-4,1e-3}` | 30 |
| SVM（RBF，`SVC`，AUC 用 `decision_function`） | `C ∈ {0.1, 1, 10}`, `gamma ∈ {"scale", 0.01, 0.1}`，`cache_size=2000` | 全网格 9（较慢，可后台跑） |

### 第二层：主力候选（认真调）

| 模型 | 搜索空间 | n_iter |
|---|---|---|
| Logistic Regression | `C ∈ logU[1e-3, 1e2]`, `penalty ∈ {l1, l2}`, `solver="saga"`, `max_iter=5000` | 30 |
| Random Forest | `n_estimators=500` 固定, `max_features ∈ {sqrt, 0.3, 0.5}`, `min_samples_leaf ∈ {1,5,10,20,50}`, `max_depth ∈ {None, 8, 12, 16}` | 30 |
| LightGBM | `learning_rate ∈ logU[0.01,0.1]`, `n_estimators ∈ [200,2000]`, `num_leaves ∈ [8,64]`, `min_child_samples ∈ [20,300]`, `subsample ∈ [0.6,1]`(+`subsample_freq=1`), `colsample_bytree ∈ [0.5,1]`, `reg_lambda ∈ logU[1e-3,10]` | 60 |
| XGBoost | `learning_rate ∈ logU[0.01,0.1]`, `n_estimators ∈ [200,2000]`, `max_depth ∈ [3,8]`, `min_child_weight ∈ logU[1,50]`, `subsample ∈ [0.6,1]`, `colsample_bytree ∈ [0.5,1]`, `gamma ∈ [0,5]`, `reg_lambda ∈ logU[1e-3,10]` | 60 |
| CatBoost | `iterations ∈ [300,2000]`, `learning_rate ∈ logU[0.01,0.1]`, `depth ∈ [4,8]`, `l2_leaf_reg ∈ logU[1,30]`, `random_strength ∈ [0,2]`, `bagging_temperature ∈ [0,1]`, `verbose=0` | 40 |

**关键规则：**
- **不使用 early stopping**：它会用验证折选迭代数，使 CV AUC 偏乐观，而且全量重训时没有验证集可用。`n_estimators` 当作普通超参来搜。
- **不使用 `class_weight` / `scale_pos_weight` / SMOTE**：AUC 几乎不变，却会破坏概率校准，导致 Subtask 2 的 0.25 阈值失效。

---

## 5. 流程与"前期指标"的确定

### Step 0 — 环境与切分
`pip install lightgbm xgboost catboost` → 写 `requirements.txt` → `00_make_folds.py` 生成两套折。

### Step 1 — EDA（`01_eda.py`，简短，供报告用）
类别分布、各类别订阅率、数值特征分布、宏观指标之间的相关性。输出到 `results/eda/`。

### Step 2 — 对抗验证（`02_adversarial.py`）
把训练集和测试集拼起来，标签为"是否测试集"，用默认 LightGBM 做 5 折 AUC。
- **AUC ≤ 0.55**：测试集可视为同分布随机抽样 → 分层随机 5 折的 CV 是测试表现的无偏代理，按计划继续。
- **AUC > 0.6**：停下来报告（可能是时间切分），需要讨论改用分组/时间 CV。

### Step 3 — 筛选（`03_screen.py`）
所有 9 个模型先用**默认参数**（第一层用网格中值）在 `REPORT_FOLDS` 上评估，产出一张表 `results/screen.csv`。

### Step 4 — 调参（`04_tune.py`）
按 §4 在 `TUNE_FOLDS` 上随机搜索，保存每个模型的最佳参数到 `results/best_params.json`，并记录搜索耗时。

### Step 5 — 统一评估与选择（`05_final_cv.py`）
每个模型用最佳参数在 **`REPORT_FOLDS`** 上重新评估（与调参用的折不同 → 削弱"在同一批折上既调参又报告"的乐观偏差）。

**每个模型每折记录的指标：**

| 指标 | 用途 |
|---|---|
| **ROC-AUC**（mean ± std） | Subtask 1 的主选择指标 |
| PR-AUC | 不平衡下的补充参考 |
| Brier score、LogLoss、校准曲线（10 个分箱） | 判断概率能否直接用 0.25 阈值 |
| **Subtask 2 利润**（每折缩放到 8000，见 §6） | Subtask 2 的主选择指标 |
| 每折选中人数、选中人群的 precision、top-15% 的 lift | 报告解释用 |
| 训练耗时 | 平局时的次要依据 |

**选择规则（事先定死，防止"挑数字"）：**
1. Subtask 1：选 mean AUC 最高的模型 M*。若另一个模型与 M* 的**逐折配对差**均值 < 该差值的标准差（即无显著差异），选更简单/更快的那个。
2. Subtask 2：在所有模型里按 mean CV profit 选，规则同上。允许与 Subtask 1 选不同模型（题目明确允许）。
3. 可选 FE（§3）：只在 M* 上做 A/B；mean AUC 提升 ≥ 0.002 **且** 5 折中 ≥ 4 折提升才保留。

### Step 6 — 嵌套 CV 校验最终报告值（仍在 `05_final_cv.py` 中）
只对最终选定的 1–2 个模型：外层 `REPORT_FOLDS`；内层在每个外层训练部分上做 3 折随机搜索（同样的搜索空间，`n_iter` 减半），然后在外层验证折上评估。
- 若嵌套 CV 的 AUC 与 Step 5 的差 ≤ 0.003 → 报告 Step 5 的数值。
- 若差 > 0.003 → **报告嵌套 CV 的数值**（这才是对"选模型+调参"整个流程的诚实估计）。
- 利润同理。

### Step 7 — 预测与提交（`06_predict.py`）
用选定参数在**全部 26,246 行**上重训（参数完全不变）→ 预测测试集 → 生成两个文件 → 断言检查（§7）。

---

## 6. Subtask 2：利润矩阵与目标选择规则

**成本收益矩阵（每个客户）：**

|  | 实际 yes | 实际 no |
|---|---|---|
| 联系 | 80 − 20 = **+60** | **−20** |
| 不联系 | 0 | 0 |

期望利润 `E[profit | p] = 80p − 20 > 0 ⇔ p > 0.25`。

**选择规则（事先固定，不在 CV 上调阈值 → 估计无偏）：**
```
K   = floor(0.15 * n)                      # 每折 n≈5249 → K=787；测试集 n=8000 → K=1200
cand = 按 p 降序排序后 p > 0.25 的客户
target = cand 中前 min(K, len(cand)) 个
```
**CV 利润计算：** 每个验证折 `profit_fold = 60·TP − 20·FP`，`scaled = profit_fold / n_fold × 8000`，报告 5 折 `scaled` 的均值（以及标准差）。

**校准变体（只对 Subtask 2 的候选模型做）：**
- A：原始概率；
- B：`CalibratedClassifierCV(method="isotonic", cv=5)` 包在模型外，作为 pipeline 的一部分在训练折内拟合。

两者都在 `REPORT_FOLDS` 上算利润，选高的那个（只是两选一，选择偏差可忽略）。

**敏感性分析（仅用于报告，不用于选择）：** 在 OOF 概率上画"阈值 t ∈ [0.10, 0.50] → 利润"曲线，以及"top-k% → 利润"曲线，说明 0.25 理论最优与经验曲线是否一致、15% 上限是否起约束作用。若经验最优阈值明显偏离 0.25（例如利润差 > 3%），说明校准有问题，回到变体 B。

---

## 7. 提交文件与断言检查

- `submission/bank_marketing_test_scores.csv`：8000 行，单列浮点，**无表头、无索引**，与示例格式一致（示例文件第一行就是数值）。
- `submission/bank_marketing_test_targets.csv`：8000 行，单列 0/1，无表头。
- `06_predict.py` 中的断言：
  - `len == 8000`，scores 无 NaN、取值在 [0,1]；
  - targets 只含 {0,1}，**`sum ≤ 1200`**；
  - targets 为 1 的行恰好是 scores 排名最高的那几行，且对应概率都 > 0.25；
  - 用 `pd.read_csv(..., header=None)` 读回示例文件和我们的文件，确认 shape 相同。
- `submission/REPORT.md`：两个 CV 数字（mean ± std、是否来自嵌套 CV）、选中的模型和参数、所有模型的对比表、利润矩阵、测试集选中人数、可复现说明（`python src/00_make_folds.py && ... && python src/06_predict.py`）。

---

## 8. 健全性检查清单（执行者必须逐项确认）

- [ ] 重跑 `03_screen.py` 两次，结果逐位一致。
- [ ] 最佳 AUC 落在 0.78–0.82；若超出该范围，先排查泄漏再继续。
- [ ] 对抗验证 AUC ≤ 0.55。
- [ ] 所有有状态的预处理都在 Pipeline 内部。
- [ ] 测试集中 `campaign` 的 3 个 NaN 被正确处理（预测不出现 NaN）。
- [ ] targets 总数 ≤ 1200；报告中写明实际选中人数。
- [ ] 报告的 CV 数字来自 `REPORT_FOLDS`（或嵌套 CV），而不是调参折上的 `best_score_`。

---

## 9. 待你确认的决策（执行前定下来）

1. ~~跨族融合~~ **已定：不融合。** Subtask 1 和 Subtask 2 各自只用一个单一模型（可以是不同的模型），不做任何跨模型的概率平均或 stacking。
2. **已定：`SEED = 5020`，`N_JOBS = 4`。**
3. **已定：按 §4 的 `n_iter` 执行（GBDT 60 次，CatBoost 40 次）**，预计总耗时 1–2 小时。SVM 和嵌套 CV 用 `run_in_background` 在后台跑。

所有决策已定，执行者从 §5 Step 0 开始按顺序执行；遇到 §5 Step 2 或 §8 中的异常就停下来汇报，不要自行改计划。
