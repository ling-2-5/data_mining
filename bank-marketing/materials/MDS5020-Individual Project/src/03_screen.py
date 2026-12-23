"""Screen all candidate models with default parameters on REPORT_FOLDS.

usage: python 03_screen.py [model ...]   (default: all models)
Writes results/screen/<model>_folds.csv and results/screen.csv (merged summary).
"""
import sys
import pandas as pd
from config import RESULTS
from evaluate import cv_evaluate, load_folds, summarize
from features import load_train
from pipelines import BUILDERS

out = RESULTS / "screen"
out.mkdir(exist_ok=True, parents=True)
X, y = load_train()
folds = load_folds("report")
names = sys.argv[1:] or list(BUILDERS)

for name in names:
    df, oof = cv_evaluate(BUILDERS[name](), X, y, folds)
    df.to_csv(out / f"{name}_folds.csv", index=False)
    s = summarize(df)
    print(f"{name:5s} AUC {s['auc_mean']:.4f}±{s['auc_std']:.4f}  profit@8000 {s['profit_8000_mean']:.0f}  "
          f"fit {s['fit_seconds_mean']:.1f}s", flush=True)

rows = []
for name in BUILDERS:
    f = out / f"{name}_folds.csv"
    if f.exists():
        rows.append({"model": name, **summarize(pd.read_csv(f))})
pd.DataFrame(rows).sort_values("auc_mean", ascending=False).to_csv(RESULTS / "screen.csv", index=False)
