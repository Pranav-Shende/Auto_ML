import time
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from ml_engine.preprocessing import build_preprocessor
from ml_engine.model_registry import get_models
from ml_engine.evaluator import evaluate_model


PARAM_GRIDS = {
    "Random Forest": {
        "model__n_estimators": [50, 100, 200, 300],
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    },
    "Extra Trees": {
        "model__n_estimators": [50, 100, 200, 300],
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_split": [2, 5, 10],
    },
    "Logistic Regression": {
        "model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "model__solver": ["lbfgs", "liblinear"],
    },
    "Decision Tree": {
        "model__max_depth": [None, 3, 5, 10, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    },
    "Random Forest Regressor": {
        "model__n_estimators": [50, 100, 200, 300],
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_split": [2, 5, 10],
    },
    "Ridge": {
        "model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
    },
    "SVM": {
        "model__estimator__C": [0.1, 1.0, 10.0, 100.0],
        "model__estimator__kernel": ["rbf", "linear"],
        "model__estimator__gamma": ["scale", "auto"],
    },
}


def tune_model(
    df: pd.DataFrame,
    target_col: str,
    task_type: str,
    model_name: str,
    n_iter: int = 10,
) -> dict:
    """Run RandomizedSearchCV on a specific model inside a leak-free Pipeline."""
    clean_df = df.dropna(subset=[target_col]).copy()
    X = clean_df.drop(columns=[target_col])
    y = clean_df[target_col]

    stratify = y if (task_type == "classification" and y.value_counts().min() >= 2) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    models = get_models(task_type, mode="standard")
    if model_name not in models:
        raise ValueError(f"Model '{model_name}' not found in registry.")

    param_dist = PARAM_GRIDS.get(model_name)
    if not param_dist:
        raise ValueError(f"No hyperparameter grid configured for '{model_name}'.")

    cv_folds = 5
    if task_type == "classification":
        cv_folds = max(2, min(5, int(y_train.value_counts().min())))

    scoring = "f1_weighted" if task_type == "classification" else "r2"

    pipeline = Pipeline(steps=[
        ("preprocessor", build_preprocessor(X_train, scale_numeric=True)),
        ("model", models[model_name]),
    ])

    start = time.perf_counter()
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv_folds,
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    train_time = round(time.perf_counter() - start, 2)

    best_pipeline = search.best_estimator_
    y_pred = best_pipeline.predict(X_test)
    metrics = evaluate_model(task_type, y_test, y_pred)

    return {
        "model_name": f"{model_name} (Tuned)",
        "best_params": search.best_params_,
        "cv_score": round(float(search.best_score_), 4),
        "train_time": train_time,
        "best_pipeline": best_pipeline,
        **metrics,
    }