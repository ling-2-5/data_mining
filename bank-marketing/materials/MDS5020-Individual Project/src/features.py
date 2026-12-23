import numpy as np
import pandas as pd
from config import TRAIN_CSV, TEST_CSV

CAT_COLS = ["job", "marital", "education", "default", "housing", "loan",
            "contact", "month", "day_of_week", "poutcome"]
NUM_COLS = ["age", "campaign", "pdays", "previous", "emp.var.rate",
            "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed",
            "prev_contacted"]
FEATURES = CAT_COLS + NUM_COLS


def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless, row-wise transforms only (safe to apply before CV split)."""
    df = df.copy()
    df["default"] = df["default"].replace({"yes": "unknown"})
    df["prev_contacted"] = (df["pdays"] != 999).astype(int)
    df["pdays"] = df["pdays"].where(df["pdays"] != 999, np.nan)
    for c in CAT_COLS:
        df[c] = df[c].astype(str)
    return df[FEATURES]


def load_train():
    raw = pd.read_csv(TRAIN_CSV)
    y = (raw["y"] == "yes").astype(int).to_numpy()
    return _engineer(raw.drop(columns="y")), y


def load_test():
    return _engineer(pd.read_csv(TEST_CSV))


def _levels():
    X, _ = load_train()
    return {c: sorted(X[c].unique()) for c in CAT_COLS}


# schema-level category levels (fixed list of observed values; no target info)
CAT_LEVELS = _levels()


def to_category(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in CAT_COLS:
        X[c] = pd.Categorical(X[c], categories=CAT_LEVELS[c])
    return X


def to_object(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in CAT_COLS:
        X[c] = X[c].astype(object)
    return X


def add_fe(X: pd.DataFrame) -> pd.DataFrame:
    """Optional extra features (only used if the A/B test in 05_final_cv.py accepts them)."""
    X = X.copy()
    X["log1p_campaign"] = np.log1p(X["campaign"])
    X["eur_per_emp"] = X["euribor3m"] / X["nr.employed"]
    return X


def to_category_fe(X):
    return to_category(add_fe(X))


def to_object_fe(X):
    return to_object(add_fe(X))
