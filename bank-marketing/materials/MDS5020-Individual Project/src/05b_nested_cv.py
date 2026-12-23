"""Nested CV for the finally selected configuration(s).

Outer: REPORT_FOLDS. Inner: 3-fold random search (n_iter halved) on each outer-training part,
so the whole "tune + select hyper-parameters" procedure is evaluated on unseen data.
Rule (PLAN.md): report nested numbers if AUC differs from Step-5 CV by > 0.003, or profit
differs by > 3% of the Step-5 value; otherwise report the Step-5 numbers.
"""
import json
import time
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from config import RESULTS, SEED, N_FOLDS
from evaluate import load_folds, get_scores
from features import load_train
from pipelines import BUILDERS, SPACES, with_fe
from profit import scaled_profit

X, y = load_train()
folds = load_folds("report")
sel = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
configs = {}
for task in ("subtask1", "subtask2"):
    c = sel[task]
    configs[(c["model"], c["variant"], c["fe"])] = None
print("nested CV configs:", list(configs), flush=True)

for (model, variant, fe) in configs:
    cfg = SPACES[model]
    aucs, profits, chosen = [], [], []
    t0 = time.time()
    for k in range(N_FOLDS):
        tr, va = np.where(folds != k)[0], np.where(folds == k)[0]
        pipe = BUILDERS[model]()
        if fe:
            pipe = with_fe(pipe)
        inner_cv = StratifiedKFold(3, shuffle=True, random_state=SEED + 2)
        common = dict(scoring="roc_auc", cv=inner_cv, refit=True, n_jobs=cfg["search_n_jobs"])
        if cfg["kind"] == "grid":
            search = GridSearchCV(pipe, cfg["space"], **common)
        else:
            search = RandomizedSearchCV(pipe, cfg["space"], n_iter=max(1, cfg["n_iter"] // 2),
                                        random_state=SEED, **common)
        search.fit(X.iloc[tr], y[tr])
        est = search.best_estimator_
        if variant == "iso":
            est = CalibratedClassifierCV(clone(est), method="isotonic", cv=5).fit(X.iloc[tr], y[tr])
        s, _ = get_scores(est, X.iloc[va])
        aucs.append(roc_auc_score(y[va], s))
        profits.append(scaled_profit(y[va], s))
        chosen.append({k2: (float(v) if isinstance(v, (float, np.floating)) else
                            int(v) if isinstance(v, (int, np.integer)) else v)
                       for k2, v in search.best_params_.items()})
        print(f"  {model}|{variant} fold {k}: AUC {aucs[-1]:.4f} profit {profits[-1]:.0f} "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)
    configs[(model, variant, fe)] = dict(auc=aucs, profit=profits, params=chosen, minutes=(time.time() - t0) / 60)

nested = {f"{m}|{v}|{'fe' if fe else 'base'}": r for (m, v, fe), r in configs.items()}
reported = {}
for task, metric_cv, tol in (("subtask1", "cv_auc_mean", None), ("subtask2", "cv_profit_mean", None)):
    c = sel[task]
    r = nested[f"{c['model']}|{c['variant']}|{'fe' if c['fe'] else 'base'}"]
    if task == "subtask1":
        n_mean, cv_mean = float(np.mean(r["auc"])), c["cv_auc_mean"]
        use_nested = abs(n_mean - cv_mean) > 0.003
        reported[task] = dict(reported=n_mean if use_nested else cv_mean, source="nested" if use_nested else "step5",
                              step5=cv_mean, nested=n_mean, nested_std=float(np.std(r["auc"], ddof=1)))
    else:
        n_mean, cv_mean = float(np.mean(r["profit"])), c["cv_profit_mean"]
        use_nested = abs(n_mean - cv_mean) > 0.03 * abs(cv_mean)
        reported[task] = dict(reported=n_mean if use_nested else cv_mean, source="nested" if use_nested else "step5",
                              step5=cv_mean, nested=n_mean, nested_std=float(np.std(r["profit"], ddof=1)))
(RESULTS / "nested.json").write_text(json.dumps(nested, indent=2), encoding="utf-8")
(RESULTS / "reported_numbers.json").write_text(json.dumps(reported, indent=2), encoding="utf-8")
print(json.dumps(reported, indent=2))
