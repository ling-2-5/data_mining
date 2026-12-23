import time
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from config import RESULTS, N_FOLDS
from profit import select_targets, total_profit, scaled_profit, cap_k


def load_folds(name: str) -> np.ndarray:
    return np.load(RESULTS / f"folds_{name}.npy")


def get_scores(est, X):
    """Return (scores, is_probability)."""
    if hasattr(est, "predict_proba"):
        return est.predict_proba(X)[:, 1], True
    return est.decision_function(X), False


def cv_evaluate(pipe, X, y, fold_id, with_profit=True):
    """Fit a fresh clone of `pipe` on each training part; evaluate on held-out fold.

    Returns (per-fold DataFrame, OOF score array).
    """
    y = np.asarray(y)
    oof = np.zeros(len(y))
    rows = []
    for k in range(N_FOLDS):
        tr, va = fold_id != k, fold_id == k
        est = clone(pipe)
        t0 = time.time()
        est.fit(X[tr], y[tr])
        fit_s = time.time() - t0
        s, is_prob = get_scores(est, X[va])
        oof[va] = s
        yv = y[va]
        row = dict(fold=k, auc=roc_auc_score(yv, s), pr_auc=average_precision_score(yv, s),
                   fit_seconds=fit_s)
        if is_prob:
            row["brier"] = brier_score_loss(yv, s)
            row["logloss"] = log_loss(yv, np.clip(s, 1e-6, 1 - 1e-6))
            mask = select_targets(s)
            row["profit_8000"] = scaled_profit(yv, s)
            row["n_selected"] = int(mask.sum())
            row["precision_sel"] = float(yv[mask].mean()) if mask.any() else np.nan
            topk = np.argsort(-s, kind="stable")[:cap_k(len(yv))]
            row["lift_top15"] = float(yv[topk].mean() / yv.mean())
        else:
            for c in ["brier", "logloss", "profit_8000", "n_selected", "precision_sel", "lift_top15"]:
                row[c] = np.nan
        rows.append(row)
    return pd.DataFrame(rows), oof


def summarize(df: pd.DataFrame) -> dict:
    out = {}
    for c in df.columns:
        if c == "fold":
            continue
        out[f"{c}_mean"] = df[c].mean()
        if c in ("auc", "profit_8000"):
            out[f"{c}_std"] = df[c].std(ddof=1)
    return out
