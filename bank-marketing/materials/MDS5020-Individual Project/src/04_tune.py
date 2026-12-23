"""Hyper-parameter search on TUNE_FOLDS only.

usage: python 04_tune.py model [model ...]
Writes results/tune/<model>_cv_results.csv and results/tune/<model>_best.json
(best_score_ here is a *tuning* score; the reported CV numbers come from 05_final_cv.py).
"""
import json
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from config import RESULTS, SEED, N_FOLDS
from evaluate import load_folds
from features import load_train
from pipelines import BUILDERS, SPACES

out = RESULTS / "tune"
out.mkdir(exist_ok=True, parents=True)
X, y = load_train()
fid = load_folds("tune")
splits = [(np.where(fid != k)[0], np.where(fid == k)[0]) for k in range(N_FOLDS)]


def py(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


for name in sys.argv[1:]:
    cfg = SPACES[name]
    pipe = BUILDERS[name]()
    common = dict(scoring="roc_auc", cv=splits, refit=False, n_jobs=cfg["search_n_jobs"],
                  error_score="raise")
    if cfg["kind"] == "grid":
        search = GridSearchCV(pipe, cfg["space"], **common)
    else:
        search = RandomizedSearchCV(pipe, cfg["space"], n_iter=cfg["n_iter"], random_state=SEED, **common)
    t0 = time.time()
    search.fit(X, y)
    secs = time.time() - t0
    res = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    res.to_csv(out / f"{name}_cv_results.csv", index=False)
    best = {k: py(v) for k, v in search.best_params_.items()}
    (out / f"{name}_best.json").write_text(json.dumps(
        dict(params=best, tune_auc=float(search.best_score_), seconds=secs), indent=2), encoding="utf-8")
    print(f"{name:5s} tune AUC {search.best_score_:.4f}  ({secs/60:.1f} min)  {best}", flush=True)
