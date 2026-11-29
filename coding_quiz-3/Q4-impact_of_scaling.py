# -*- coding: utf-8 -*-
"""
Created on Sun Nov 22 15:16:24 2026

@author: Neal LONG

You need to investigate how different preprocessing strategies affect KNN model
performance on the bank marketing dataset. Your goal is to systematically evaluate 
KNN models under various conditions and draw meaningful conclusions.

In detail, you find that the numerical feature "pdays" contains a special value 
999 that might disproportionately influence distance calculations in KNN. Then 
you plan to evaluate the following four feature engineering settings: 
- Setting 1 - "With pdays + StandardScaler": Include "pdays" as `df_train_with_pdays`,
        use StandardScaler for numerical features, 
        and OneHotEncoder for categorical features.
- Setting 2 - "With pdays + Normalizer": Include "pdays" as `df_train_with_pdays`,
        use Normalizer for numerical features, 
        and OneHotEncoder for categorical features.
- Setting 3 - "Without pdays + StandardScaler": Exclude "pdays" as `df_train_without_pdays`,
        use StandardScaler for numerical features, 
        and OneHotEncoder for categorical features.
- Setting 4 - "Without pdays + Normalizer": Exclude "pdays" as `df_train_without_pdays`, 
        use Normalizer for numerical features, 
        and OneHotEncoder for categorical features.
            
For each setting, utilize GridSearchCV with 5-fold cross-validation as defined `cv` to determine 
the optimal value of K from the range [100, 200, 300, 400, 500, 600] for the KNN model.
Record and analyze the average AUC-ROC score of the best model for each setting.

Note:
1. Use the provided `df_train_with_pdays`, `df_train_without_pdays`, `y_true` and `cv`.
2. Use `make_column_transformer` and `make_column_selector` to build the preprocessing pipelines.
3. Answer the questions based on your analysis on the results.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, Normalizer, OneHotEncoder
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.pipeline import Pipeline


data_dir = r'./data/bank_marketing_train.csv'

print("\n" + "#" * 30)
print("Load training data:")
df_train_raw = pd.read_csv(data_dir)
print("Raw training data:", df_train_raw.shape)

print("\n" + "#" * 30)
print("Data clean and feature engineering:")
df_train_raw = df_train_raw.replace(to_replace={"unknown": np.nan}).infer_objects()
df_train_raw = df_train_raw.dropna()

# Define df_train_with_pdays and df_train_without_pdays
y_true = df_train_raw.pop('y')
df_train_with_pdays = df_train_raw
df_train_without_pdays = df_train_raw.drop('pdays', axis=1)

print("Shape of df_train_with_pdays is {} and df_train_without_pdays is {}".format(
    df_train_with_pdays.shape, df_train_without_pdays.shape
))

# Define 5-fold stratified cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

# %%
# TODO ++insert your code below++

param_grid = {'knn__n_neighbors': [100, 200, 300, 400, 500, 600]}

settings = {
    'With pdays + StandardScaler':    (df_train_with_pdays,    StandardScaler()),
    'With pdays + Normalizer':        (df_train_with_pdays,    Normalizer()),
    'Without pdays + StandardScaler': (df_train_without_pdays, StandardScaler()),
    'Without pdays + Normalizer':     (df_train_without_pdays, Normalizer()),
}

results = {}

for setting_name, (X, num_scaler) in settings.items():
    print(f"\n{'='*50}")
    print(f"Setting: {setting_name}")

    # Build column transformer: scale numerics, OHE categoricals
    preprocessor = make_column_transformer(
        (num_scaler,
         make_column_selector(dtype_include=np.number)),
        (OneHotEncoder(handle_unknown='ignore'),
         make_column_selector(dtype_include=object)),
    )

    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('knn', KNeighborsClassifier()),
    ])

    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring='roc_auc', n_jobs=-1)
    grid.fit(X, y_true)

    best_k   = grid.best_params_['knn__n_neighbors']
    best_auc = round(grid.best_score_, 4)
    results[setting_name] = {'best_k': best_k, 'best_auc': best_auc}

    print(f"  Best K        : {best_k}")
    print(f"  Best AUC-ROC  : {best_auc}")

print("\n" + "#" * 50)
print("Summary of all settings:")
for name, res in results.items():
    print(f"  {name:<45} K={res['best_k']:>3}  AUC={res['best_auc']}")

best_setting = max(results, key=lambda k: results[k]['best_auc'])
print(f"\nBest overall setting: {best_setting}  (AUC={results[best_setting]['best_auc']})")
