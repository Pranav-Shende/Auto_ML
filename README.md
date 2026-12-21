# AutoML Studio

An end-to-end automated machine learning web application built with **Flask**, **Scikit-learn**, **Pandas**, and **Bootstrap 5**. Upload any tabular CSV dataset to automatically profile data quality, detect the ML task, train and compare leak-free Scikit-learn pipelines, tune hyperparameters, export trained `.joblib` artifacts, and run single or batch predictions—all from a clean web interface.

**Live Demo:** [auto-ml-21me.onrender.com](https://auto-ml-21me.onrender.com)

---

## Features

- **CSV Ingestion & Validation:** Upload tabular datasets with automatic schema inspection, row/column summaries, and sample previews.
- **Automated Dataset Profiling (`ml_engine/data_analyzer.py`):**
  - Calculates a heuristic **Dataset Health Score (0–100)**.
  - Detects missing values, duplicate rows, constant columns, likely ID columns, and IQR-based numeric outliers.
  - Displays per-column summary statistics (`mean`, `median`, `std`, `min`, `max`).
- **Automatic Task Detection (`ml_engine/task_detector.py`):** Infers Binary Classification, Multiclass Classification, or Regression directly from the target column (including discrete integer labels) with manual override support.
- **Leak-Free Preprocessing (`ml_engine/preprocessing.py`):** Uses Scikit-learn `Pipeline` and `ColumnTransformer` (median/most-frequent imputation, `StandardScaler`, safe `OneHotEncoder(handle_unknown="ignore")`, and sparse `TfidfVectorizer` support for free-text columns), fitted strictly on `X_train`.
- **Model Training & Leaderboard (`ml_engine/trainer.py`):**
  - **Quick Mode:** Trains 3 core algorithms for fast iteration.
  - **Standard Mode:** Trains up to 7 algorithms (Logistic Regression, Decision Tree, Random Forest, Extra Trees, HistGradientBoosting, KNN, SVM for classification; Linear Regression, Ridge, Decision Tree, Random Forest, Extra Trees, HistGradientBoosting for regression).
  - Performs stratified 80/20 splitting, k-fold cross-validation, held-out evaluation (`Accuracy`, `Precision`, `Recall`, `F1` or `R²`, `MAE`, `RMSE`, `MSE`), and ranks models in a live leaderboard.
- **Hyperparameter Tuning (`ml_engine/optimizer.py`):** Runs `RandomizedSearchCV` on selected models directly from the leaderboard, logs the best parameters, appends the tuned model, and overwrites the saved artifact if it beats the current best score.
- **Model Export & Prediction Lab (`routes/prediction_routes.py`):**
  - Download the winning fitted pipeline as a standalone `.joblib` file.
  - Run **single-record predictions** via a dynamically generated form (with confidence scores for classifiers).
  - Run **batch CSV predictions** and download the resulting CSV with appended predictions.
- **Live Feedback UI:** Global loading overlay with spinner, progress bar, and rotating status messages during training and hyperparameter tuning.
- **Deployment Ready:** Includes a lightweight `/health` endpoint for Render health checks and UptimeRobot monitoring.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend** | Python 3, Flask (App Factory + Blueprints), Gunicorn |
| **ML & Data** | Scikit-learn (`1.9.0`), Pandas (`3.0.3`), NumPy (`2.4.6`), Joblib (`1.5.3`) |
| **Frontend** | HTML5, CSS3, Bootstrap 5, Jinja2, JavaScript |
| **Deployment** | Render, `Procfile`, UptimeRobot (`/health`) |

---

## Project Structure

```text
AutoML/
├── app.py                   # Flask app factory & production entry point
├── config.py                # Paths & upload configuration
├── Procfile                 # Gunicorn process command
├── requirements.txt         # Production dependencies
├── ml_engine/
│   ├── data_analyzer.py     # Health scoring, stats & outlier detection
│   ├── task_detector.py     # Classification vs. regression inference
│   ├── preprocessing.py     # ColumnTransformer & Pipeline builder
│   ├── model_registry.py    # Algorithm registry (Quick / Standard modes)
│   ├── evaluator.py         # Held-out classification & regression metrics
│   ├── trainer.py           # Train/test split, CV & leaderboard engine
│   └── optimizer.py         # RandomizedSearchCV hyperparameter tuning
├── routes/
│   ├── main_routes.py       # Dashboard & /health endpoint
│   ├── upload_routes.py     # CSV upload, registry & dataset overview
│   ├── training_routes.py   # Training, leaderboard & /optimize routes
│   └── prediction_routes.py # .joblib download, single & batch inference
├── templates/               # Jinja2 HTML templates (base, dashboard, upload, etc.)
├── utils/                   # File metadata & validation helpers
├── uploads/                 # Runtime CSV storage (gitignored)
├── instance/                # Runtime JSON registries (gitignored)
└── saved_models/            # Exported .joblib pipelines (gitignored)
```
## Local Setup
### Clone the repository
```
git clone [https://github.com/Pranav-Shende/AutoML.git](https://github.com/Pranav-Shende/AutoML.git)
cd AutoML
```

### Create and activate a virtual environment
```
python -m venv ml_env
```
### Windows PowerShell:
```
ml_env\Scripts\Activate.ps1
```
### macOS / Linux:
```
source ml_env/bin/activate
```
## Install dependencies
```
pip install -r requirements.txt
```
## Run the application
```
python app.py
```
Open http://127.0.0.1:5000 in your browser.


## Deployment (Render)
- Build Command: pip install -r requirements.txt

- Start Command: gunicorn app:app --timeout 120 --workers 1

- Health Check Path: /health

- Environment Variables: Set SECRET_KEY to a secure random string.

# Future Scope 
- Dark mode UI overhaul & increased upload limit (100 MB+)

- Dataset selector & library UI (switch between previously uploaded CSVs)

- User authentication (Flask-Login + Flask-SQLAlchemy) with isolated user workspaces

- Interactive EDA charts in Dataset Overview (Chart.js / Matplotlib)

- Data quality guardrails & automated recommendations (blocking training on severely flawed datasets)

- In-depth Top-3 Models Report (view & download standalone HTML/PDF with confusion matrix, ROC curve, and feature importance)

- LLM API integration for plain-English dataset recommendations and feature engineering advice.

- .zip archive dataset uploads.

- Dedicated NLP and Deep Learning training pipelines (PyTorch/Transformers).

# Author
**Pranav Shende**
