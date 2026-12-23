# -*- coding: utf-8 -*-
"""
Created on Sat April 11 10:36:37 2026

@author: Neal
Review the provided code below to evaluate an RBF-kernel SVM combined with 
PCA (retaining 95% variance) and SMOTE on an imbalanced dataset. Although the 
code runs without syntax errors, it suffers from data leakage, resulting in 
misleading Cross-Validation and Test scores.


Your Tasks:
    1. Identify the data leakage flaws in the code.  
    
    2. Correct the identified flaws while ensuring the pipeline (e.g., in the 
        order of scaling, PCA projection weights, and SMOTE resampling) is 
        unchanged, and the settings (e.g., data, test_size, param_grid) are 
        unchanged as well.
        
    3. Report the corrected results: output the best hyperparameters (C and gamma),
        the leak-free 5-fold CV F1-score, and the final Test F1-score for the pipeline.

Note: 
    1. DO NOT import other packages other than classes or functions from numpy, sklearn and imblearn
"""

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import f1_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

# 1. Generate synthetic imbalanced dataset (90% class 0, 10% class 1)
X, y = make_classification(
    n_samples=2000, n_features=30, n_informative=8, n_redundant=15,
    n_clusters_per_class=2, weights=[0.90, 0.10], flip_y=0.02, random_state=13
)

# 2. Train-Test Split FIRST (before any preprocessing) to prevent data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=13, stratify=y
)

# 3. Build a leak-free Pipeline: Scale → PCA → SMOTE → SVC
#    All preprocessing steps are fitted only on training folds inside CV.
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('pca',    PCA(n_components=0.95, random_state=13)),
    ('smote',  SMOTE(random_state=13)),
    ('svc',    SVC(kernel='rbf', random_state=13)),
])

# 4. Hyperparameter Tuning with GridSearchCV (prefix param names with step name)
param_grid = {
    'svc__C':     [0.1, 1, 10, 100],
    'svc__gamma': [0.001, 0.01, 0.1, 1],
}

grid = GridSearchCV(pipe, param_grid, cv=5, scoring='f1')
grid.fit(X_train, y_train)

best_C     = grid.best_params_['svc__C']
best_gamma = grid.best_params_['svc__gamma']
print("Best Parameters:", {'C': best_C, 'gamma': best_gamma})
print("Best CV F1-Score:", round(grid.best_score_, 4))

# 5. Final Evaluation on Test Set
y_pred = grid.predict(X_test)
print("Test F1-Score:", round(f1_score(y_test, y_pred), 4))
