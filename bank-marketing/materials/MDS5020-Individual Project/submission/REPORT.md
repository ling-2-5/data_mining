# MDS5020 Individual Project — Result Report

## 1. Reported numbers (5-fold CV on `bank_marketing_train.csv`)

| | Value | Notes |
|---|---|---|
| **Subtask 1 — mean ROC-AUC** | **0.8035** (fold std 0.0157) | Random Forest, `REPORT_FOLDS` (seed 5020) |
| Nested-CV check | 0.8024 (std 0.0148) | difference 0.001 ≤ 0.003 → Step-5 number reported |
| **Subtask 2 — avg total expected profit / 8,000 clients** | **$20,172** (fold std $1,396) | Random Forest, raw probabilities, top-15% cap, p > 0.25 |
| Nested-CV check | $20,075 (std $1,399) | difference 0.5% ≤ 3% → Step-5 number reported |

Test-set outputs: `bank_marketing_test_scores.csv` (8,000 scores, no header) and
`bank_marketing_test_targets.csv` (8,000 × 0/1, no header; **1,146 clients targeted ≤ 1,200**).

## 2. Cost-benefit matrix

| | Subscribes (y=yes) | Does not subscribe |
|---|---|---|
| Target | 80 − 20 = **+$60** | **−$20** |
| Do not target | $0 | $0 |

Expected profit of targeting a client with probability p is `80p − 20`, positive iff **p > 0.25**.
Targeting rule: sort by predicted probability, take the top `floor(15% × n)` (1,200 for n = 8,000)
**and** keep only clients with p > 0.25. The rule is fixed in advance (no threshold tuned on CV),
so the CV profit is an unbiased estimate. On the test set only 1,146 clients have p > 0.25, so the
budget is not exhausted (consistent with the "need not exhaust the budget" note).

## 3. Process

1. **Data checks**: 26,246 × 20, no missing values, 11.9% positives; test has 3 missing `campaign`
   values (imputed inside the pipeline). `pdays == 999` (96%) → flag `prev_contacted` + `pdays`=NaN;
   `default == yes` (3 rows) merged into `unknown`. No `duration` column → no leakage feature.
2. **Adversarial validation**: train-vs-test AUC = 0.504 → test is an i.i.d. sample; random stratified
   CV is a valid proxy.
3. **Two fixed fold sets** (seed 5020): `TUNE_FOLDS` (hyper-parameter search only) and
   `REPORT_FOLDS` (all reported numbers). All stateful preprocessing is inside the sklearn Pipeline.
4. **Models**: all nine allowed models were screened (default params), tuned (grid for NB/KNN/SVM,
   random search otherwise; LightGBM/XGBoost 60 iters, CatBoost 40, RF/DT/LR 30), then re-evaluated
   on the *other* fold set. No early stopping, no class weights / resampling (keeps probabilities calibrated).
5. **Selection rule (fixed beforehand)**: the leader by mean CV metric; any model whose paired
   fold-wise deficit is smaller than the std of the deficit is "not significantly worse", and the
   simplest of those is chosen.
6. **Nested CV** (inner 3-fold random search with half the iterations on each outer-training part)
   to check that hyper-parameter tuning does not inflate the estimate. It re-tunes the selected
   model family only; the choice among model families is not nested. That choice is among
   statistically tied models, so its optimism is expected to be small.
7. **Final fit** on all 26,246 rows with the selected parameters; predictions written and asserted
   (row counts, no NaN, 0/1 only, sum ≤ 1,200, selected clients are the top by probability with p > 0.25).

## 4. Model comparison (tuned, REPORT_FOLDS)

| Model | AUC mean ± std | Profit /8000 | Brier |
|---|---|---|---|
| XGBoost | 0.8045 ± 0.0171 | 20,026 | 0.0806 |
| **Random Forest (selected)** | **0.8035 ± 0.0157** | **20,172** | 0.0804 |
| LightGBM | 0.8030 ± 0.0166 | 19,904 | 0.0804 |
| CatBoost | 0.8024 ± 0.0142 | 19,953 | 0.0808 |
| Logistic Regression | 0.7939 ± 0.0154 | 17,984 | 0.0822 |
| Decision Tree | 0.7896 ± 0.0200 | 19,361 | 0.0820 |
| KNN | 0.7882 ± 0.0148 | 16,417 | 0.0836 |
| Naive Bayes | 0.7838 ± 0.0128 | 17,173 | 0.1419 |
| SVM (RBF) | 0.7161 ± 0.0098 | n/a (no probabilities) | n/a |

XGBoost has the highest mean AUC, but the paired fold-wise deficits of Random Forest
(0.0011 ± 0.0032) and CatBoost (0.0021 ± 0.0043) are smaller than their std, so both are
"not significantly worse". LightGBM is *not* in the tie set (deficit 0.0016 ± 0.0015, worse on
5/5 folds). Among the tied models the rule picks the simplest: **Random Forest** for both subtasks
(`max_depth=8, min_samples_leaf=20, max_features=0.5, n_estimators=500`). For Subtask 2 the
tie set contains seven candidates (all tree ensembles, raw and isotonic), and Random Forest raw is
again the simplest.
Isotonic calibration gave no significant profit gain (e.g. RF: 20,209 vs 20,172), so raw
probabilities are used. The calibration table shows predictions match observed rates
(top decile: predicted 0.524 vs observed 0.527). Sensitivity analysis (report only, not used for
selection): the empirically best threshold is 0.225 ($20,379), and plain top-15% without a
threshold gives $20,221. Both are within 1% of the fixed rule's $20,172, far below the fold std
of $1,396.

## 5. Expected test-set uncertainty

The test set has 8,000 rows versus ~5,249 per validation fold, so the fold std shrinks by about
√(5249/8000) ≈ 0.81:
* AUC: expected about **0.80 ± 0.013**.
* Profit: expected about **$20,200 ± $1,100**. The model's own expected profit on the test
  targets, Σ(80p − 20) over the 1,146 selected clients, is **$19,275**, consistent with the CV
  estimate.

## 6. Deviations from the original plan (all minor)

* Logistic regression uses `liblinear` instead of `saga` (identical AUC, 25× faster).
* CatBoost uses `one_hot_max_size=16` (default CTR encoding was ~20× slower; single-fold AUC
  0.8004 vs 0.8045, within noise).
* The optional feature-engineering A/B test was not run: the selected model is not a GBDT
  (the test was defined for GBDT pipelines only).
* Test-time prediction is single-threaded so the output file is byte-identical across reruns.

## 7. Reproduce

Verified: rerunning `03_screen.py` gives bit-identical fold metrics, and rerunning
`06_predict.py` gives byte-identical submission files.

```
pip install -r requirements.txt
cd src
python 00_make_folds.py && python 01_eda.py && python 02_adversarial.py
python 03_screen.py
python 04_tune.py nb knn dt lr svm rf lgbm xgb cat
python 05_final_cv.py && python 05b_nested_cv.py && python 06_predict.py
```
Seed 5020, 4 threads; outputs are in `results/` and `submission/`.
