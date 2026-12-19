import pandas as pd
import numpy as np


def detect_task(df: pd.DataFrame, target_col: str) -> dict:
    """Infer whether the target column represents classification or regression."""
    series = df[target_col].dropna()
    unique_count = int(series.nunique())
    dtype = series.dtype

    is_numeric = pd.api.types.is_numeric_dtype(dtype)
    is_bool = pd.api.types.is_bool_dtype(dtype)

    if is_bool or not is_numeric:
        task_type = "classification"
        subtype = "Binary Classification" if unique_count == 2 else "Multiclass Classification"
        reason = f"Target is non-numeric ({dtype}) with {unique_count} unique classes."
    elif unique_count == 2:
        task_type = "classification"
        subtype = "Binary Classification"
        reason = "Numeric target contains exactly 2 unique values."
    elif unique_count <= 20 and pd.api.types.is_integer_dtype(dtype):
        task_type = "classification"
        subtype = "Multiclass Classification"
        reason = f"Integer target has only {unique_count} discrete values."
    else:
        task_type = "regression"
        subtype = "Regression"
        reason = f"Continuous numeric target ({dtype}) with {unique_count} unique values."

    class_distribution = None
    if task_type == "classification":
        counts = series.value_counts().head(10).to_dict()
        class_distribution = {str(k): int(v) for k, v in counts.items()}

    return {
        "target_col": target_col,
        "task_type": task_type,          # "classification" or "regression"
        "subtype": subtype,              # display label
        "unique_count": unique_count,
        "reason": reason,
        "class_distribution": class_distribution,
    }