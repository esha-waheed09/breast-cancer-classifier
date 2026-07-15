# Breast Cancer Diagnosis Classifier

A machine learning project that predicts whether a breast tumor is
**malignant** or **benign** from a small set of engineered/selected
measurements, served through a Flask web app.

> ⚠️ Educational/demo project only — not a medical diagnostic tool.

## Preprocessing & feature engineering

- **Preprocessing**: `StandardScaler` on all inputs — the 30 raw
  features live on very different scales (e.g. "mean area" in the
  hundreds/thousands vs "mean smoothness" ~0.05–0.16), which would
  otherwise dominate distance/margin-based models.
- **Feature selection**: the raw dataset has 30 highly collinear
  features (10 measurements × mean/SE/worst). `SelectKBest` (ANOVA
  F-value), fit only on the training split to avoid leakage, ranked
  all 30 and we kept the top 10 — these consistently center on tumor
  size and concavity (`worst concave points`, `worst perimeter`,
  `mean concave points`, `worst radius`, etc.). This trims the Flask
  input form from 30 fields to 10 while retaining the features with
  the strongest class separation. Full rationale is documented in
  [`notebooks/train_models.py`](notebooks/train_models.py).

## Models

Three classifiers were trained, hyperparameter-tuned (`GridSearchCV`,
5-fold stratified CV), and evaluated on a held-out test set:

| Model               | Why chosen                                                                                   | CV accuracy (train+val) | Test accuracy |
|-----------------------|-----------------------------------------------------------------------------------------------|:---:|:---:|
| Logistic Regression   | Clinical/statistical gold-standard baseline for binary diagnosis; interpretable coefficients | 95.6% | 100.0% |
| Random Forest         | Captures non-linear feature interactions without manual interaction terms; cross-checks feature importance | 94.5% | 97.4% |
| SVM (RBF kernel)      | Margin-maximizing; typically the strongest classical performer on this dataset               | 94.7% | 98.2% |

Full classification reports, confusion matrices, and best
hyperparameters are in [`models/bc_metrics.json`](models/bc_metrics.json)
and printed by the training script.

## Data splitting & validation

- **Train / Validation / Test**: 60% / 20% / 20%, stratified by diagnosis.
- Feature selection (`SelectKBest`) is fit on the **training split
  only**, then applied to validation/test, to avoid data leakage.
- **Hyperparameter tuning**: `GridSearchCV` with 5-fold stratified
  cross-validation on the training set.
- **Cross-validation check**: additional 5-fold CV on train+validation
  combined, reported alongside the held-out test score.
- Final models are refit on train+validation before the test-set
  evaluation shown above.

## Project structure

```
breast-cancer-classifier/
├── app.py                     # Flask backend
├── templates/index.html       # Frontend UI
├── notebooks/train_models.py  # Full training pipeline
├── models/                    # Exported models + metrics (joblib)
├── requirements.txt
└── README.md
```

## Running locally

```bash
pip install -r requirements.txt
python notebooks/train_models.py   # optional: retrain models
python app.py                      # starts Flask on http://localhost:5001
```

Open the app, choose a model, fill in the 10 tumor measurements, and
get a predicted diagnosis with class probabilities.

## API

`POST /api/predict`
```json
{
  "model": "svm",
  "features": {
    "mean radius": 17.9, "mean perimeter": 119.0, "mean area": 1000.0,
    "mean concavity": 0.3, "mean concave points": 0.14,
    "worst radius": 25.0, "worst perimeter": 170.0, "worst area": 2000.0,
    "worst concavity": 0.7, "worst concave points": 0.25
  }
}
```
Returns predicted diagnosis, model used, and class probabilities.

## Branching

- `main` — reviewed, stable code only.
- Feature work happens on `feature/*` branches and is merged via
  reviewed pull request.
