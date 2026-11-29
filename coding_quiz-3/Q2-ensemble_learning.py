# -*- coding: utf-8 -*-
"""
Created on Sun Nov 22 16:51:34 2026

@author: Neal

1. Build, select, and train 3 base classifiers based on the training data
   (X_train, y_train) as below:
    1.1 dt classifier: the best DecisionTreeClassifier with random_state=0, 
        and with the best value of 'max_depth' in [1, 5, 15, 20, 25], selected 
        by GridSearchCV (cv=5, scoring='accuracy').
    1.2 rf classifier: the best RandomForestClassifier with random_state=0, 
        and with the best value of 'n_estimators' in [50, 100, 200], selected 
        by GridSearchCV (cv=5, scoring='accuracy').
    1.3 nb classifier: GaussianNB(Naive Bayes) with default parameter settings.
    
2. Build 2 ensemble learning models using the 3 tuned base classifiers from 
   Step 1, and train them on the training data (X_train, y_train):
    2.1 soft voting classifier
    2.2 hard voting classifier
    
3. Evaluate and compare the accuracy score of the 3 base classifiers and 
   2 voting classifiers on the hold-out test data (X_test, y_test),
   and answer the quiz questions accordingly.
"""

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.naive_bayes import GaussianNB

# Load the dataset
df = pd.read_csv('./data/diabetes_data.csv')

X = df.drop(columns=['diabetes'])
y = df['diabetes']

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=1
)

# TODO: ++Insert your code below++ to build/optimize the models on (X_train, y_train)
# and evaluate their accuracy score on (X_test, y_test)

# ── Step 1: Tune and train the 3 base classifiers ───────────────────────────

# 1.1 Decision Tree – tune max_depth via GridSearchCV
dt_param_grid = {'max_depth': [1, 5, 15, 20, 25]}
dt_gs = GridSearchCV(DecisionTreeClassifier(random_state=0),
                     dt_param_grid, cv=5, scoring='accuracy')
dt_gs.fit(X_train, y_train)
dt_clf = dt_gs.best_estimator_
print(f"Best DT max_depth : {dt_gs.best_params_['max_depth']}")
print(f"Best DT CV score  : {dt_gs.best_score_:.4f}")

# 1.2 Random Forest – tune n_estimators via GridSearchCV
rf_param_grid = {'n_estimators': [50, 100, 200]}
rf_gs = GridSearchCV(RandomForestClassifier(random_state=0),
                     rf_param_grid, cv=5, scoring='accuracy')
rf_gs.fit(X_train, y_train)
rf_clf = rf_gs.best_estimator_
print(f"\nBest RF n_estimators: {rf_gs.best_params_['n_estimators']}")
print(f"Best RF CV score    : {rf_gs.best_score_:.4f}")

# 1.3 Gaussian Naive Bayes – default parameters
nb_clf = GaussianNB()
nb_clf.fit(X_train, y_train)

# ── Step 2: Build the 2 voting ensemble classifiers ─────────────────────────

estimators = [('dt', dt_clf), ('rf', rf_clf), ('nb', nb_clf)]

# 2.1 Soft voting
soft_vc = VotingClassifier(estimators=estimators, voting='soft')
soft_vc.fit(X_train, y_train)

# 2.2 Hard voting
hard_vc = VotingClassifier(estimators=estimators, voting='hard')
hard_vc.fit(X_train, y_train)

# ── Step 3: Evaluate all 5 models on the hold-out test set ──────────────────

from sklearn.metrics import accuracy_score

models = {
    'Decision Tree (DT)' : dt_clf,
    'Random Forest (RF)' : rf_clf,
    'Gaussian NB'        : nb_clf,
    'Soft Voting'        : soft_vc,
    'Hard Voting'        : hard_vc,
}

print("\n── Test Accuracy ──────────────────────────────")
for name, model in models.items():
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"{name:<25}: {acc:.4f}")
