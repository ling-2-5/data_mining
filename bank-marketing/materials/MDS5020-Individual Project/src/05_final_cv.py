"""Final evaluation of tuned models on REPORT_FOLDS, model selection, profit strategy.

Selection rules (fixed in PLAN.md before looking at results):
  * rank by mean CV metric; any model whose paired fold-wise deficit vs the leader is
    smaller than the std of that deficit is "not significantly worse"; among those pick
    the simplest (SIMPLICITY order).
  * Subtask 2: candidates are (model, raw | isotonic-calibrated); same rule on profit.
  * Optional FE is kept only if mean AUC improves >= 0.002 and >= 4/5 folds improve.
Outputs: results/final/*, results/final_summary.csv, results/selection.json,
         results/profit_sensitivity.csv/png, results/calibration_table.csv
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV
from config import RESULTS, N_FOLDS, TEST_N
from evaluate import cv_evaluate, load_folds, summarize
from features import load_train
from pipelines import BUILDERS, build_tuned, with_fe
from profit import select_targets, total_profit, cap_k

SIMPLICITY = ["nb", "dt", "lr", "knn", "svm", "rf", "lgbm", "xgb", "cat"]
GBDT = ("lgbm", "xgb", "cat")
out = RESULTS / "final"
out.mkdir(exist_ok=True, parents=True)

X, y = load_train()
folds = load_folds("report")


def key_str(k):
    return "|".join(str(p) for p in k)


def fname(k):
    return "__".join(str(p) for p in k)


def evaluate_candidate(model, variant="raw", fe=False):
    k = (model, variant, "fe" if fe else "base")
    pipe = build_tuned(model, fe=fe)
    if variant == "iso":
        pipe = CalibratedClassifierCV(pipe, method="isotonic", cv=5)
    df, oof = cv_evaluate(pipe, X, y, folds)
    df.to_csv(out / f"{fname(k)}_folds.csv", index=False)
    np.save(out / f"{fname(k)}_oof.npy", oof)
    return k, df, oof


def pick(results, metric):
    """results: {key: per-fold DataFrame}. Returns the chosen key."""
    ranked = sorted(results, key=lambda k: -results[k][metric].mean())
    lead = ranked[0]
    tie = [lead]
    for k in ranked[1:]:
        d = results[lead][metric].to_numpy() - results[k][metric].to_numpy()
        if d.mean() < d.std(ddof=1):
            tie.append(k)
    return min(tie, key=lambda k: (SIMPLICITY.index(k[0]), k[1] != "raw", k[2] != "base")), tie


# ---------------------------------------------------------------- 1. all models, tuned
res, oofs = {}, {}
for m in SIMPLICITY:
    k, df, oof = evaluate_candidate(m)
    res[k], oofs[k] = df, oof
    s = summarize(df)
    print(f"{m:5s} AUC {s['auc_mean']:.4f}±{s['auc_std']:.4f} profit {s['profit_8000_mean']:.0f}", flush=True)

s1_key, s1_tie = pick(res, "auc")
print("Subtask 1 leader tie set:", [key_str(k) for k in s1_tie], "->", key_str(s1_key))

# ---------------------------------------------------------------- 2. optional FE A/B
fe_adopted = False
fe_note = "FE not tested (best model is not a GBDT)"
if s1_key[0] in GBDT:
    k_fe, df_fe, oof_fe = evaluate_candidate(s1_key[0], "raw", fe=True)
    d = df_fe["auc"].to_numpy() - res[s1_key]["auc"].to_numpy()
    fe_adopted = bool(d.mean() >= 0.002 and (d > 0).sum() >= 4)
    fe_note = f"FE delta AUC {d.mean():+.4f}, folds improved {(d > 0).sum()}/5 -> {'ADOPTED' if fe_adopted else 'rejected'}"
    print(fe_note)
    res[k_fe], oofs[k_fe] = df_fe, oof_fe
    if fe_adopted:
        s1_key = k_fe

# ---------------------------------------------------------------- 3. Subtask 2 candidates
prob_models = [k for k in res if k[0] != "svm"]
top3 = sorted(prob_models, key=lambda k: -res[k]["profit_8000"].mean())[:3]
for k in sorted(set(top3 + [s1_key])):
    k_iso, df_iso, oof_iso = evaluate_candidate(k[0], "iso", fe=(k[2] == "fe"))
    res[k_iso], oofs[k_iso] = df_iso, oof_iso
    print(f"{key_str(k_iso)}: profit {df_iso.profit_8000.mean():.0f} (raw {res[k].profit_8000.mean():.0f})", flush=True)

cands2 = {k: v for k, v in res.items() if k[0] != "svm"}
s2_key, s2_tie = pick(cands2, "profit_8000")
print("Subtask 2 tie set:", [key_str(k) for k in s2_tie], "->", key_str(s2_key))

# ---------------------------------------------------------------- 4. summary table
rows = []
for k, df in res.items():
    rows.append({"candidate": key_str(k), **summarize(df)})
pd.DataFrame(rows).sort_values("auc_mean", ascending=False).to_csv(RESULTS / "final_summary.csv", index=False)

sel = {
    "subtask1": {"model": s1_key[0], "variant": "raw", "fe": s1_key[2] == "fe",
                 "cv_auc_mean": float(res[s1_key].auc.mean()), "cv_auc_std": float(res[s1_key].auc.std(ddof=1)),
                 "tie_set": [key_str(k) for k in s1_tie]},
    "subtask2": {"model": s2_key[0], "variant": s2_key[1], "fe": s2_key[2] == "fe",
                 "cv_profit_mean": float(res[s2_key].profit_8000.mean()),
                 "cv_profit_std": float(res[s2_key].profit_8000.std(ddof=1)),
                 "cv_n_selected_mean": float(res[s2_key].n_selected.mean()),
                 "tie_set": [key_str(k) for k in s2_tie]},
    "fe_note": fe_note,
}
(RESULTS / "selection.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")

# ---------------------------------------------------------------- 5. sensitivity (report only)
oof = oofs[s2_key]
fold_idx = [np.where(folds == k)[0] for k in range(N_FOLDS)]
rows = []
for t in np.round(np.arange(0.10, 0.5001, 0.025), 3):
    pr = [total_profit(y[i], select_targets(oof[i], threshold=t)) / len(i) * TEST_N for i in fold_idx]
    rows.append(dict(kind="threshold(cap15%)", x=t, profit_8000=np.mean(pr)))
for kpct in [2, 4, 6, 8, 10, 12, 15, 20, 25, 30]:
    pr = []
    for i in fold_idx:
        top = np.argsort(-oof[i], kind="stable")[: int(len(i) * kpct / 100)]
        mask = np.zeros(len(i), bool)
        mask[top] = True
        pr.append(total_profit(y[i], mask) / len(i) * TEST_N)
    rows.append(dict(kind="top-k% (no threshold)", x=kpct, profit_8000=np.mean(pr)))
sens = pd.DataFrame(rows)
sens.to_csv(RESULTS / "profit_sensitivity.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, kind in zip(ax, sens.kind.unique()):
    d = sens[sens.kind == kind]
    a.plot(d.x, d.profit_8000, marker="o")
    a.set_title(f"{key_str(s2_key)}: {kind}")
    a.set_ylabel("mean CV profit scaled to 8000 clients ($)")
    a.grid(alpha=.3)
ax[0].axvline(0.25, color="r", ls="--", lw=1)
fig.tight_layout()
fig.savefig(RESULTS / "profit_sensitivity.png", dpi=110)

cal = pd.DataFrame({"p": oof, "y": y})
cal["bin"] = pd.qcut(cal.p, 10, duplicates="drop")
cal.groupby("bin", observed=True).agg(mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size")) \
    .to_csv(RESULTS / "calibration_table.csv")

best_t = sens[sens.kind.str.startswith("threshold")].sort_values("profit_8000").iloc[-1]
print("empirical best threshold:", best_t.x, "profit", round(best_t.profit_8000), "| rule(0.25):",
      round(float(sens[(sens.kind.str.startswith('threshold')) & (sens.x == 0.25)].profit_8000.iloc[0])))
print(json.dumps(sel, indent=2))
