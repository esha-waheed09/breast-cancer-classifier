"""
Breast Cancer Diagnosis Classifier -- Flask Backend
======================================================
Serves 3 trained models (Logistic Regression, Random Forest, SVM).
Input: the 10 features selected via SelectKBest during training
(mean/worst radius, perimeter, area, concavity, concave points).
Returns predicted diagnosis (malignant/benign) + confidence.
"""

import json
import os

import joblib
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

app = Flask(__name__)

MODELS = {
    "logreg": joblib.load(os.path.join(MODELS_DIR, "bc_logreg.pkl")),
    "random_forest": joblib.load(os.path.join(MODELS_DIR, "bc_random_forest.pkl")),
    "svm": joblib.load(os.path.join(MODELS_DIR, "bc_svm.pkl")),
}

with open(os.path.join(MODELS_DIR, "bc_target_names.json")) as f:
    TARGET_NAMES = json.load(f)  # ['malignant', 'benign']

with open(os.path.join(MODELS_DIR, "bc_selected_features.json")) as f:
    SELECTED_FEATURES = json.load(f)  # ordered list of 10 feature names

with open(os.path.join(MODELS_DIR, "bc_metrics.json")) as f:
    METRICS = json.load(f)

MODEL_LABELS = {
    "logreg": "Logistic Regression",
    "random_forest": "Random Forest",
    "svm": "Support Vector Machine (RBF)",
}

# Friendly labels + rough valid ranges (used for basic input sanity checks
# and for auto-generating the form)
FEATURE_META = {
    "mean radius":            {"label": "Mean Radius",            "min": 5,   "max": 30,   "step": 0.1},
    "mean perimeter":         {"label": "Mean Perimeter",         "min": 40,  "max": 200,  "step": 0.5},
    "mean area":              {"label": "Mean Area",              "min": 140, "max": 2600, "step": 1},
    "mean concavity":         {"label": "Mean Concavity",         "min": 0,   "max": 0.5,  "step": 0.001},
    "mean concave points":    {"label": "Mean Concave Points",    "min": 0,   "max": 0.3,  "step": 0.001},
    "worst radius":           {"label": "Worst Radius",           "min": 5,   "max": 40,   "step": 0.1},
    "worst perimeter":        {"label": "Worst Perimeter",        "min": 50,  "max": 260,  "step": 0.5},
    "worst area":             {"label": "Worst Area",             "min": 150, "max": 4300, "step": 1},
    "worst concavity":        {"label": "Worst Concavity",        "min": 0,   "max": 1.3,  "step": 0.001},
    "worst concave points":   {"label": "Worst Concave Points",   "min": 0,   "max": 0.35, "step": 0.001},
}


@app.route("/")
def index():
    return render_template(
        "index.html",
        model_labels=MODEL_LABELS,
        metrics=METRICS,
        features=SELECTED_FEATURES,
        feature_meta=FEATURE_META,
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    model_key = data.get("model", "svm")

    if model_key not in MODELS:
        return jsonify({"error": f"Unknown model '{model_key}'. Choose from {list(MODELS)}"}), 400

    try:
        values = [float(data["features"][f]) for f in SELECTED_FEATURES]
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": f"Missing/invalid value. Expected fields: {SELECTED_FEATURES}"}), 400

    model = MODELS[model_key]
    X = [values]

    pred_idx = int(model.predict(X)[0])
    diagnosis = TARGET_NAMES[pred_idx]

    proba = None
    if hasattr(model, "predict_proba"):
        proba = {
            TARGET_NAMES[i]: round(float(p), 4)
            for i, p in enumerate(model.predict_proba(X)[0])
        }

    return jsonify({
        "diagnosis": diagnosis,
        "model_used": MODEL_LABELS[model_key],
        "probabilities": proba,
        "test_accuracy": METRICS[model_key]["test_accuracy"],
    })


@app.route("/api/metrics")
def metrics():
    return jsonify(METRICS)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)
