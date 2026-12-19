import pandas as pd
import numpy as np


def analyze_dataset(df: pd.DataFrame) -> dict:
    """Run automated profiling, health scoring, and quality warnings on a DataFrame."""
    total_rows, total_cols = df.shape
    duplicate_rows = int(df.duplicated().sum())
    missing_cells = int(df.isna().sum().sum())
    total_cells = total_rows * total_cols

    columns_report = []
    warnings = []

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number, "datetime64[ns]"]).columns.tolist()

    outlier_col_count = 0
    missing_col_count = 0
    clean_col_count = 0

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / total_rows) * 100, 1) if total_rows > 0 else 0.0
        unique_count = int(series.nunique(dropna=True))

        col_info = {
            "name": col,
            "dtype": str(series.dtype),
            "inferred_type": "numeric" if col in numeric_cols else "categorical",
            "missing": missing_count,
            "missing_pct": missing_pct,
            "unique": unique_count,
            "outliers": 0,
            "stats": {},
        }

        has_issue = False

        # Missing value check
        if missing_count > 0:
            missing_col_count += 1
            has_issue = True
            severity = "danger" if missing_pct >= 20 else "warning"
            warnings.append({
                "column": col,
                "level": severity,
                "message": f"{col}: {missing_pct}% missing values ({missing_count} rows).",
            })

        # Likely ID column heuristic
        if unique_count == total_rows and total_rows > 10:
            if col.lower().endswith("id") or col.lower() in {"id", "index", "uuid"} or col in categorical_cols:
                has_issue = True
                warnings.append({
                    "column": col,
                    "level": "info",
                    "message": f"{col}: appears to be a unique identifier; consider excluding from training.",
                })

        # Numeric stats & IQR outlier detection
        if col in numeric_cols:
            clean_series = series.dropna()
            if len(clean_series) > 0:
                q1 = clean_series.quantile(0.25)
                q3 = clean_series.quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr
                    outliers = int(((clean_series < lower) | (clean_series > upper)).sum())
                    col_info["outliers"] = outliers
                    if outliers > 0:
                        outlier_col_count += 1
                        has_issue = True
                        warnings.append({
                            "column": col,
                            "level": "warning",
                            "message": f"{col}: {outliers} potential IQR outlier(s) detected.",
                        })

                col_info["stats"] = {
                    "mean": round(float(clean_series.mean()), 2),
                    "median": round(float(clean_series.median()), 2),
                    "std": round(float(clean_series.std()), 2) if len(clean_series) > 1 else 0.0,
                    "min": round(float(clean_series.min()), 2),
                    "max": round(float(clean_series.max()), 2),
                }

        # Constant column check
        if unique_count <= 1:
            has_issue = True
            warnings.append({
                "column": col,
                "level": "danger",
                "message": f"{col}: contains only {unique_count} unique value(s); provides no predictive signal.",
            })

        if not has_issue:
            clean_col_count += 1

        columns_report.append(col_info)

    # Duplicate rows warning
    if duplicate_rows > 0:
        warnings.append({
            "column": "Dataset",
            "level": "warning",
            "message": f"Detected {duplicate_rows} duplicate row(s).",
        })

    # Heuristic Health Score (0–100)
    score = 100
    if total_cells > 0:
        score -= min(30, round((missing_cells / total_cells) * 100))
    if total_rows > 0:
        score -= min(20, round((duplicate_rows / total_rows) * 100))
    score -= min(20, outlier_col_count * 3)
    score = max(0, score)

    if score >= 85:
        label, badge_class = "Good", "success"
    elif score >= 65:
        label, badge_class = "Fair", "warning"
    else:
        label, badge_class = "Needs Attention", "danger"

    return {
        "health_score": score,
        "health_label": label,
        "health_badge": badge_class,
        "clean_columns": clean_col_count,
        "missing_columns": missing_col_count,
        "outlier_columns": outlier_col_count,
        "duplicate_rows": duplicate_rows,
        "numeric_count": len(numeric_cols),
        "categorical_count": len(categorical_cols),
        "columns_report": columns_report,
        "warnings": warnings,
    }