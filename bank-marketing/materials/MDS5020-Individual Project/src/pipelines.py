"""Pipeline builders and search spaces for every candidate model.

Every stateful preprocessing step lives inside the Pipeline so it is fit on the
training part of each fold only (no leakage).
"""
import warnings
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, KBinsDiscretizer, OneHotEncoder,
                                   OrdinalEncoder, StandardScaler)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
import numpy as np

from config import SEED, N_JOBS
from features import CAT_COLS, NUM_COLS, to_category, to_object

warnings.filterwarnings("ignore", message=".*Feature .* is constant.*")
warnings.filterwarnings("ignore", message=".*Bins whose width are too small.*")
warnings.filterwarnings("ignore", category=FutureWarning)

NUM_MED = [c for c in NUM_COLS if c != "pdays"]   # median-imputed numerics
PDAYS = ["pdays"]                                  # NaN == never contacted before



class CatBoostSK(ClassifierMixin, BaseEstimator):
    """sklearn-clonable wrapper (CatBoostClassifier mutates cat_features, which breaks clone)."""

    def __init__(self, iterations=500, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
                 random_strength=1.0, bagging_temperature=1.0, random_seed=SEED, thread_count=N_JOBS,
                 one_hot_max_size=16):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.random_strength = random_strength
        self.bagging_temperature = bagging_temperature
        self.random_seed = random_seed
        self.thread_count = thread_count
        self.one_hot_max_size = one_hot_max_size   # 16 => one-hot all cats (default CTR is ~20x slower)

    def fit(self, X, y):
        self.model_ = CatBoostClassifier(
            iterations=self.iterations, learning_rate=self.learning_rate, depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg, random_strength=self.random_strength,
            bagging_temperature=self.bagging_temperature, random_seed=self.random_seed,
            thread_count=self.thread_count, one_hot_max_size=self.one_hot_max_size,
            cat_features=list(CAT_COLS), verbose=0,
            allow_writing_files=False)
        self.model_.fit(X, np.asarray(y))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


# ---------------------------------------------------------------- preprocessors
def pre_linear():
    """LR / SVM / KNN: impute -> scale numerics; one-hot categoricals."""
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_MED),
        ("pdays", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0)),
                            ("sc", StandardScaler())]), PDAYS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])


def pre_nb(n_bins=10):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("disc", KBinsDiscretizer(n_bins=n_bins, encode="ordinal",
                                                    strategy="quantile"))]), NUM_MED),
        ("pdays", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=-1)),
                            ("disc", KBinsDiscretizer(n_bins=n_bins, encode="ordinal",
                                                      strategy="quantile"))]), PDAYS),
        ("cat", OrdinalEncoder(), CAT_COLS),
    ])


def pre_tree():
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_MED),
        ("pdays", SimpleImputer(strategy="constant", fill_value=-1), PDAYS),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_COLS),
    ])


def pre_category():
    return FunctionTransformer(to_category)


def pre_object():
    return FunctionTransformer(to_object)


# ------------------------------------------------------------------- builders
def _p(pre, clf):
    return Pipeline([("pre", pre), ("clf", clf)])


def build_nb():
    return _p(pre_nb(10), CategoricalNB(alpha=1.0, min_categories=30))


def build_knn():
    return _p(pre_linear(), KNeighborsClassifier(n_neighbors=100, weights="uniform", p=2, n_jobs=1))


def build_dt():
    return _p(pre_tree(), DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=SEED))


def build_svm():
    return _p(pre_linear(), SVC(C=1.0, kernel="rbf", gamma="scale", cache_size=2000, random_state=SEED))


def build_lr():
    return _p(pre_linear(), LogisticRegression(C=1.0, solver="liblinear", l1_ratio=0.0, max_iter=5000,
                                               random_state=SEED))


def build_rf():
    return _p(pre_tree(), RandomForestClassifier(n_estimators=500, max_features="sqrt",
                                                 min_samples_leaf=5, n_jobs=N_JOBS,
                                                 random_state=SEED))


def build_lgbm():
    return _p(pre_category(), LGBMClassifier(
        learning_rate=0.03, n_estimators=400, num_leaves=15, min_child_samples=50, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=N_JOBS, random_state=SEED,
        deterministic=True, force_row_wise=True, verbose=-1))


def build_xgb():
    return _p(pre_category(), XGBClassifier(
        learning_rate=0.03, n_estimators=400, max_depth=4, min_child_weight=5, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", enable_categorical=True,
        n_jobs=N_JOBS, random_state=SEED, eval_metric="logloss", verbosity=0))


def build_cat():
    return _p(pre_object(), CatBoostSK())


# ------------------------------------------------------------- search spaces
class LogUniformInt:
    """Integer-valued log-uniform distribution (for min_samples_leaf etc.)."""

    def __init__(self, lo, hi):
        self._d = loguniform(lo, hi)

    def rvs(self, size=None, random_state=None):
        v = np.round(self._d.rvs(size=size, random_state=random_state))
        return int(v) if size is None else v.astype(int)


# kind: "grid" (full grid) or "random" (RandomizedSearchCV with n_iter)
SPACES = {
    "nb": dict(kind="grid", search_n_jobs=N_JOBS, space={
        "pre__num__disc__n_bins": [5, 10, 20], "pre__pdays__disc__n_bins": [5, 10, 20],
        "clf__alpha": [0.1, 0.5, 1.0, 3.0]}),
    "knn": dict(kind="grid", search_n_jobs=N_JOBS, space={
        "clf__n_neighbors": [25, 50, 100, 200, 400], "clf__weights": ["uniform", "distance"],
        "clf__p": [1, 2]}),
    "dt": dict(kind="random", n_iter=30, search_n_jobs=N_JOBS, space={
        "clf__max_depth": list(range(3, 13)), "clf__min_samples_leaf": LogUniformInt(10, 500),
        "clf__criterion": ["gini", "entropy"], "clf__ccp_alpha": [0, 1e-4, 5e-4, 1e-3]}),
    "svm": dict(kind="grid", search_n_jobs=N_JOBS, space={
        "clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.1]}),
    "lr": dict(kind="random", n_iter=30, search_n_jobs=N_JOBS, space={
        "clf__C": loguniform(1e-3, 1e2), "clf__l1_ratio": [0.0, 1.0]}),
    "rf": dict(kind="random", n_iter=30, search_n_jobs=1, space={
        "clf__max_features": ["sqrt", 0.3, 0.5], "clf__min_samples_leaf": [1, 5, 10, 20, 50],
        "clf__max_depth": [None, 8, 12, 16]}),
    "lgbm": dict(kind="random", n_iter=60, search_n_jobs=1, space={
        "clf__learning_rate": loguniform(0.01, 0.1), "clf__n_estimators": randint(200, 2001),
        "clf__num_leaves": randint(8, 65), "clf__min_child_samples": randint(20, 301),
        "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.5, 0.5),
        "clf__reg_lambda": loguniform(1e-3, 10)}),
    "xgb": dict(kind="random", n_iter=60, search_n_jobs=1, space={
        "clf__learning_rate": loguniform(0.01, 0.1), "clf__n_estimators": randint(200, 2001),
        "clf__max_depth": randint(3, 9), "clf__min_child_weight": loguniform(1, 50),
        "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.5, 0.5),
        "clf__gamma": uniform(0, 5), "clf__reg_lambda": loguniform(1e-3, 10)}),
    "cat": dict(kind="random", n_iter=40, search_n_jobs=1, space={
        "clf__iterations": randint(300, 2001), "clf__learning_rate": loguniform(0.01, 0.1),
        "clf__depth": randint(4, 9), "clf__l2_leaf_reg": loguniform(1, 30),
        "clf__random_strength": uniform(0, 2), "clf__bagging_temperature": uniform(0, 1)}),
}

BUILDERS = {"nb": build_nb, "knn": build_knn, "dt": build_dt, "svm": build_svm, "lr": build_lr,
            "rf": build_rf, "lgbm": build_lgbm, "xgb": build_xgb, "cat": build_cat}


def with_fe(pipe):
    """Swap the preprocessing step for the variant that adds the optional FE columns
    (only defined for the GBDT pipelines, which use a FunctionTransformer as `pre`)."""
    from features import to_category_fe, to_object_fe
    clf = pipe.named_steps["clf"]
    fn = to_object_fe if isinstance(clf, CatBoostSK) else to_category_fe
    return pipe.set_params(pre=FunctionTransformer(fn))


def build_tuned(name, fe=False):
    import json
    from config import RESULTS
    pipe = BUILDERS[name]()
    best = json.loads((RESULTS / "tune" / f"{name}_best.json").read_text(encoding="utf-8"))
    pipe.set_params(**best["params"])
    return with_fe(pipe) if fe else pipe
