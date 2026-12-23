import sys
import time
import warnings
from features import load_train, load_test
from evaluate import cv_evaluate, load_folds
from pipelines import BUILDERS

X, y = load_train()
f = load_folds("report")
print("test NaN campaign", load_test().campaign.isna().sum())
for name in sys.argv[1:]:
    t = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        df, _ = cv_evaluate(BUILDERS[name](), X, y, f)
    msgs = sorted({str(x.message)[:100] for x in w})[:3]
    print(name, "AUC", round(df.auc.mean(), 4), "profit", round(df.profit_8000.mean(), 0),
          "n_sel", df.n_selected.tolist(), round(time.time() - t, 1), "s", msgs)
