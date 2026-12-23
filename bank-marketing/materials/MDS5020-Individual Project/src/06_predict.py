"""Refit the selected configurations on ALL training rows and write the two submission files."""
import json
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from config import RESULTS, SUBMISSION, DATA, TEST_N, TEST_CAP
from evaluate import get_scores
from features import load_train, load_test
from pipelines import build_tuned
from profit import select_targets, THRESHOLD

SUBMISSION.mkdir(exist_ok=True, parents=True)
X, y = load_train()
Xt = load_test()
sel = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
assert len(Xt) == TEST_N


def fit_predict(c):
    pipe = build_tuned(c["model"], fe=c["fe"])
    if c["variant"] == "iso":
        pipe = CalibratedClassifierCV(pipe, method="isotonic", cv=5)
    pipe.fit(X, y)
    # single-threaded prediction: multi-threaded averaging in RF sums in a thread-dependent
    # order and changes the last float digit (~2e-16) between runs
    clf = getattr(pipe, "named_steps", {}).get("clf")
    if clf is not None and hasattr(clf, "n_jobs"):
        clf.n_jobs = 1
    s, is_prob = get_scores(pipe, Xt)
    return s, is_prob


c1, c2 = sel["subtask1"], sel["subtask2"]
scores, _ = fit_predict(c1)
if (c2["model"], c2["variant"], c2["fe"]) == (c1["model"], c1["variant"], c1["fe"]):
    probs = scores
else:
    probs, is_prob = fit_predict(c2)
    assert is_prob, "Subtask 2 needs calibrated probabilities"
np.save(RESULTS / "test_scores_s1.npy", scores)
np.save(RESULTS / "test_probs_s2.npy", probs)

mask = select_targets(probs)            # top floor(15%*n)=1200, p > 0.25
targets = mask.astype(int)

pd.Series(scores).to_csv(SUBMISSION / "bank_marketing_test_scores.csv", index=False, header=False)
pd.Series(targets).to_csv(SUBMISSION / "bank_marketing_test_targets.csv", index=False, header=False)

# ------------------------------------------------------------------ assertions
sc = pd.read_csv(SUBMISSION / "bank_marketing_test_scores.csv", header=None)
tg = pd.read_csv(SUBMISSION / "bank_marketing_test_targets.csv", header=None)
ex_sc = pd.read_csv(DATA / "bank_marketing_test_scores(example).csv", header=None)
ex_tg = pd.read_csv(DATA / "bank_marketing_test_targets(example).csv", header=None)
assert sc.shape == ex_sc.shape == (TEST_N, 1), (sc.shape, ex_sc.shape)
assert tg.shape == ex_tg.shape == (TEST_N, 1)
assert sc[0].notna().all() and np.isfinite(sc[0]).all()
assert set(tg[0].unique()) <= {0, 1}
assert int(tg[0].sum()) <= TEST_CAP, "budget violated"
assert np.allclose(sc[0].to_numpy(), scores)
sel_p = probs[targets == 1]
assert (sel_p > THRESHOLD).all()
assert sel_p.min() >= np.sort(probs)[::-1][int(targets.sum()) - 1] - 1e-12   # selected == top-n by probability
if c2["variant"] == "raw" and c2["model"] != "svm":
    assert 0.0 <= scores.min() and scores.max() <= 1.0
print("scores: n=%d  mean=%.4f min=%.4f max=%.4f" % (len(scores), scores.mean(), scores.min(), scores.max()))
print("targets: sum=%d (cap %d)  min selected prob=%.4f  expected profit on test = %.0f"
      % (targets.sum(), TEST_CAP, sel_p.min(), (80 * sel_p - 20).sum()))
print("rank corr between S1 scores and S2 probs: %.4f" % pd.Series(scores).corr(pd.Series(probs), method="spearman"))
print("all submission assertions passed")
