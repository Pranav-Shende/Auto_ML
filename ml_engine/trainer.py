# import time
# import pandas as pd
# from sklearn.model_selection import train_test_split, cross_val_score
# from sklearn.pipeline import Pipeline

# from ml_engine.preprocessing import build_preprocessor
# from ml_engine.model_registry import get_models
# from ml_engine.evaluator import evaluate_model


# def train_and_compare(df: pd.DataFrame, target_col: str, task_type: str, mode: str = "standard") -> dict:
#     """Train multiple models inside leak-free Pipelines and return a sorted leaderboard."""
#     clean_df = df.dropna(subset=[target_col]).copy()
#     X = clean_df.drop(columns=[target_col])
#     y = clean_df[target_col]

#     stratify = None
#     if task_type == "classification" and y.value_counts().min() >= 2:
#         stratify = y

#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, random_state=42, stratify=stratify
#     )

#     models = get_models(task_type, mode=mode)
#     primary_metric = "f1" if task_type == "classification" else "r2"
#     cv_scoring = "f1_weighted" if task_type == "classification" else "r2"
#     cv_folds = 5
#     if task_type == "classification":
#         min_class = int(y_train.value_counts().min())
#         cv_folds = max(2, min(5, min_class))

#     results = []
#     best_pipeline = None
#     best_score = float("-inf")
#     best_model_name = None

#     for name, estimator in models.items():
#         preprocessor = build_preprocessor(X_train, scale_numeric=True)
#         pipeline = Pipeline(steps=[
#             ("preprocessor", preprocessor),
#             ("model", estimator),
#         ])

#         start = time.perf_counter()
#         cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv_folds, scoring=cv_scoring)
#         pipeline.fit(X_train, y_train)
#         train_time = round(time.perf_counter() - start, 2)

#         y_pred = pipeline.predict(X_test)
#         metrics = evaluate_model(task_type, y_test, y_pred)

#         entry = {
#             "model_name": name,
#             "cv_score": round(float(cv_scores.mean()), 4),
#             "train_time": train_time,
#             **metrics,
#         }
#         results.append(entry)

#         if metrics[primary_metric] > best_score:
#             best_score = metrics[primary_metric]
#             best_pipeline = pipeline
#             best_model_name = name

#     results.sort(key=lambda r: r[primary_metric], reverse=True)
#     for idx, row in enumerate(results, start=1):
#         row["rank"] = idx

#     return {
#         "task_type": task_type,
#         "target_col": target_col,
#         "primary_metric": primary_metric,
#         "mode": mode,
#         "rows_used": int(len(clean_df)),
#         "feature_columns": X.columns.tolist(),
#         "best_model_name": best_model_name,
#         "best_score": best_score,
#         "leaderboard": results,
#         "best_pipeline": best_pipeline,
#     }



import time
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline

from ml_engine.preprocessing import build_preprocessor
from ml_engine.model_registry import get_models
from ml_engine.evaluator import evaluate_model
from ml_engine.report_generator import build_top3_report_data


def train_and_compare(df: pd.DataFrame, target_col: str, task_type: str, mode: str = "standard") -> dict:
    """Train multiple models inside leak-free Pipelines and return a sorted leaderboard + Top-3 report data."""
    clean_df = df.dropna(subset=[target_col]).copy()
    X = clean_df.drop(columns=[target_col])
    y = clean_df[target_col]

    stratify = None
    if task_type == "classification" and y.value_counts().min() >= 2:
        stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    models = get_models(task_type, mode=mode)
    primary_metric = "f1" if task_type == "classification" else "r2"
    cv_scoring = "f1_weighted" if task_type == "classification" else "r2"
    cv_folds = 5
    if task_type == "classification":
        min_class = int(y_train.value_counts().min())
        cv_folds = max(2, min(5, min_class))

    results = []
    fitted_pipelines = {}
    best_pipeline = None
    best_score = float("-inf")
    best_model_name = None

    for name, estimator in models.items():
        preprocessor = build_preprocessor(X_train, scale_numeric=True)
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ])

        start = time.perf_counter()
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv_folds, scoring=cv_scoring)
        pipeline.fit(X_train, y_train)
        train_time = round(time.perf_counter() - start, 2)

        y_pred = pipeline.predict(X_test)
        metrics = evaluate_model(task_type, y_test, y_pred)

        entry = {
            "model_name": name,
            "cv_score": round(float(cv_scores.mean()), 4),
            "train_time": train_time,
            **metrics,
        }
        results.append(entry)
        fitted_pipelines[name] = pipeline

        if metrics[primary_metric] > best_score:
            best_score = metrics[primary_metric]
            best_pipeline = pipeline
            best_model_name = name

    results.sort(key=lambda r: r[primary_metric], reverse=True)
    for idx, row in enumerate(results, start=1):
        row["rank"] = idx

    # Build Top-3 report plots once using the exact fitted pipelines and test split
    top3_entries = []
    for row in results[:3]:
        name = row["model_name"]
        metrics_display = {
            k.upper(): round(v, 4) if isinstance(v, float) else v
            for k, v in row.items()
            if k in ("cv_score", "accuracy", "precision", "recall", "f1", "r2", "mae", "rmse")
        }
        top3_entries.append({
            "name": name,
            "metrics": metrics_display,
            "estimator": fitted_pipelines[name],
        })

    # Extract transformed feature names if the best preprocessor supports it
    try:
        feature_names = list(best_pipeline.named_steps["preprocessor"].get_feature_names_out())
    except Exception:
        feature_names = X.columns.tolist()

    report_models = build_top3_report_data(
        top3_entries=top3_entries,
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names,
        task_type=task_type,
    )

    return {
        "task_type": task_type,
        "target_col": target_col,
        "primary_metric": primary_metric,
        "mode": mode,
        "rows_used": int(len(clean_df)),
        "feature_columns": X.columns.tolist(),
        "best_model_name": best_model_name,
        "best_score": best_score,
        "leaderboard": results,
        "best_pipeline": best_pipeline,
        "report_models": report_models,
    }