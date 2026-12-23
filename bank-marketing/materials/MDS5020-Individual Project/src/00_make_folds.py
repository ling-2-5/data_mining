import numpy as np
from sklearn.model_selection import StratifiedKFold
from config import *
from features import load_train

X, y = load_train()
for name, seed in [("tune", TUNE_SEED), ("report", REPORT_SEED)]:
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    fold_id = np.zeros(len(y), dtype=int)
    for k, (_, va) in enumerate(skf.split(X, y)):
        fold_id[va] = k
    np.save(RESULTS / f"folds_{name}.npy", fold_id)
    print(name, np.bincount(fold_id), [round(y[fold_id == k].mean(), 4) for k in range(N_FOLDS)])
