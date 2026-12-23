"""Adversarial validation: can a model tell train rows from test rows?

AUC close to 0.5 => test is an i.i.d. sample of the same distribution, so random
stratified CV on train is an unbiased proxy for test performance.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from config import SEED, N_JOBS, RESULTS
from features import load_train, load_test, to_category

Xtr, _ = load_train()
Xte = load_test()
Xall = pd.concat([Xtr, Xte], ignore_index=True)
lab = np.r_[np.zeros(len(Xtr)), np.ones(len(Xte))].astype(int)
Xc = to_category(Xall)

skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
oof = np.zeros(len(lab))
aucs = []
imp = np.zeros(Xc.shape[1])
for tr, va in skf.split(Xc, lab):
    m = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, n_jobs=N_JOBS,
                       random_state=SEED, deterministic=True, force_row_wise=True, verbose=-1)
    m.fit(Xc.iloc[tr], lab[tr])
    oof[va] = m.predict_proba(Xc.iloc[va])[:, 1]
    aucs.append(roc_auc_score(lab[va], oof[va]))
    imp += m.booster_.feature_importance("gain")
print("adversarial AUC per fold:", np.round(aucs, 4), "mean", round(float(np.mean(aucs)), 4))
top = pd.Series(imp / imp.sum(), index=Xc.columns).sort_values(ascending=False).head(5)
print(top.round(3).to_string())

# simple marginal comparison as a sanity check
print("\nnumeric means  train vs test")
for c in ["age", "campaign", "euribor3m", "nr.employed", "prev_contacted"]:
    print(f"  {c:16s} {Xtr[c].mean():10.3f} {Xte[c].mean():10.3f}")
pd.DataFrame({"fold": range(5), "auc": aucs}).to_csv(RESULTS / "adversarial.csv", index=False)
