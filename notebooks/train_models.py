"""
Breast Cancer Diagnosis Classification -- Training Pipeline
==============================================================
Goal: 95%+ accuracy predicting malignant vs benign tumors, with
proper preprocessing, feature engineering/selection, hyperparameter
tuning, train/val/test split and cross-validation.

Preprocessing
-------------
- StandardScaler: the 30 raw features are on very different scales
  (e.g. "mean area" ~ hundreds to thousands, "mean smoothness" ~
  0.05-0.16). Distance/margin-based models (KNN inside grid search,
  SVM, Logistic Regression regularization) need standardized inputs
  or the large-scale features dominate.

Feature engineering / selection
--------------------------------
The raw dataset has 30 features (10 measurements x {mean, se, worst}).
Many are highly collinear (e.g. mean_radius, mean_perimeter, mean_area
all describe "size"). Rather than feed the user a 30-field form, we:
  1. Run SelectKBest(f_classif) to rank features by ANOVA F-value
     (how well each feature alone separates malignant vs benign).
  2. Keep the top 10 features -- this keeps the Flask form usable
     while retaining >95% of the discriminative signal (worst-case
     features consistently dominate the ranking, e.g. worst_perimeter,
     worst_concave_points, worst_radius, worst_area, mean_concave_points).
This is both feature *selection* (dropping redundant columns) and a
deliberate engineering choice to trade a marginal amount of signal
for a dramatically better user experience (10 inputs, not 30).
"""

import json
import os
import warnings

import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                      cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
np.random.seed(42)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# ---------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------
data = load_breast_cancer()
X_full = data.data
y = data.target  # 0 = malignant, 1 = benign
feature_names_full = list(data.feature_names)

print("Class balance:", dict(zip(*np.unique(y, return_counts=True))))
print("(0 = malignant, 1 = benign)\n")

# ---------------------------------------------------------------------
# 2. Train / Validation / Test split FIRST (60/20/20), stratified
#    (feature selection is fit only on the training data to avoid
#    leakage from val/test into the selection step)
# ---------------------------------------------------------------------
X_train_full, X_temp_full, y_train, y_temp = train_test_split(
    X_full, y, test_size=0.40, stratify=y, random_state=1
)
X_val_full, X_test_full, y_val, y_test = train_test_split(
    X_temp_full, y_temp, test_size=0.50, stratify=y_temp, random_state=1
)
print(f"Train: {len(X_train_full)}  Val: {len(X_val_full)}  Test: {len(X_test_full)}\n")

# ---------------------------------------------------------------------
# 3. Feature selection: top 10 by ANOVA F-value, fit on TRAIN only
# ---------------------------------------------------------------------
K = 10
selector = SelectKBest(score_func=f_classif, k=K)
selector.fit(X_train_full, y_train)
selected_idx = selector.get_support(indices=True)
SELECTED_FEATURES = [feature_names_full[i] for i in selected_idx]
print(f"Top {K} selected features (ANOVA F-value):")
scores = sorted(zip(feature_names_full, selector.scores_), key=lambda t: -t[1])
for name, score in scores[:K]:
    print(f"  {name:28s} F={score:8.1f}")
print()

X_train = X_train_full[:, selected_idx]
X_val = X_val_full[:, selected_idx]
X_test = X_test_full[:, selected_idx]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ---------------------------------------------------------------------
# 4. Models + hyperparameter grids
#    Why these 3 models?
#    - LogisticRegression: the clinical/statistical gold-standard
#      baseline for binary diagnosis tasks; linear decision boundary
#      is easy to sanity check and coefficients are interpretable
#      (important in a medical context).
#    - RandomForestClassifier: captures non-linear interactions
#      between size/texture/concavity features without needing
#      manual interaction terms; also gives feature_importances_ as
#      a cross-check against our SelectKBest ranking.
#    - SVC (RBF): margin-maximizing classifier well suited to
#      moderately high-dimensional, scaled numeric data like this;
#      typically the strongest performer on this exact dataset in
#      the literature.
# ---------------------------------------------------------------------
model_configs = {
    "logreg": {
        "pipeline": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, random_state=42)),
        ]),
        "params": {
            "clf__C": [0.01, 0.1, 1, 10, 100],
            "clf__penalty": ["l2"],
            "clf__solver": ["lbfgs"],
        },
    },
    "random_forest": {
        "pipeline": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(random_state=42)),
        ]),
        "params": {
            "clf__n_estimators": [100, 200, 300],
            "clf__max_depth": [3, 5, 8, None],
            "clf__min_samples_split": [2, 5],
        },
    },
    "svm": {
        "pipeline": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(probability=True, random_state=42)),
        ]),
        "params": {
            "clf__C": [0.1, 1, 10, 100],
            "clf__gamma": ["scale", "auto", 0.01, 0.1],
            "clf__kernel": ["rbf", "linear"],
        },
    },
}

results = {}

for name, cfg in model_configs.items():
    print(f"\n{'='*60}\nTuning {name}\n{'='*60}")
    grid = GridSearchCV(
        cfg["pipeline"], cfg["params"], cv=cv,
        scoring="accuracy", n_jobs=-1
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    print("Best params:", grid.best_params_)
    print(f"Best CV accuracy (train folds): {grid.best_score_:.4f}")

    X_trainval = np.vstack([X_train, X_val])
    y_trainval = np.concatenate([y_train, y_val])
    cv_scores = cross_val_score(best_model, X_trainval, y_trainval, cv=cv, scoring="accuracy")
    print(f"Cross-val accuracy (train+val, 5-fold): {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

    val_pred = best_model.predict(X_val)
    val_acc = accuracy_score(y_val, val_pred)
    print(f"Validation accuracy: {val_acc:.4f}")

    best_model.fit(X_trainval, y_trainval)
    test_pred = best_model.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)
    print(f"TEST accuracy: {test_acc:.4f}")
    print("\nClassification report (test):\n",
          classification_report(y_test, test_pred, target_names=data.target_names))
    cm = confusion_matrix(y_test, test_pred)
    print("Confusion matrix (test):\n", cm)

    results[name] = {
        "best_params": grid.best_params_,
        "cv_train_accuracy": float(grid.best_score_),
        "cv_trainval_accuracy_mean": float(cv_scores.mean()),
        "cv_trainval_accuracy_std": float(cv_scores.std()),
        "val_accuracy": float(val_acc),
        "test_accuracy": float(test_acc),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_test, test_pred, target_names=data.target_names, output_dict=True
        ),
    }

    joblib.dump(best_model, os.path.join(MODELS_DIR, f"bc_{name}.pkl"))
    print(f"Saved -> models/bc_{name}.pkl")

with open(os.path.join(MODELS_DIR, "bc_metrics.json"), "w") as f:
    json.dump(results, f, indent=2)

with open(os.path.join(MODELS_DIR, "bc_selected_features.json"), "w") as f:
    json.dump(SELECTED_FEATURES, f, indent=2)

with open(os.path.join(MODELS_DIR, "bc_target_names.json"), "w") as f:
    json.dump(list(data.target_names), f)

print("\n\nSUMMARY (test accuracy):")
for name, r in results.items():
    print(f"  {name:15s}: {r['test_accuracy']*100:.2f}%")

print("\nSelected feature order (for Flask input form):")
print(SELECTED_FEATURES)
