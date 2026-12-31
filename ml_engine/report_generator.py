import base64
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-GUI backend for Flask
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


def _fig_to_base64(fig) -> str:
    """Convert a Matplotlib figure into a base64 PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="#111827")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _plot_confusion_matrix(y_true, y_pred, model_name: str) -> str:
    fig, ax = plt.subplots(figsize=(4.2, 3.6), facecolor="#111827")
    ax.set_facecolor("#111827")
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(f"{model_name} — Confusion Matrix", color="#f9fafb", fontsize=10, pad=10)
    ax.tick_params(colors="#d1d5db")
    ax.xaxis.label.set_color("#d1d5db")
    ax.yaxis.label.set_color("#d1d5db")
    return _fig_to_base64(fig)


def _plot_roc_curve(estimator, X_test, y_test, model_name: str) -> str | None:
    """Generates ROC curve for binary classification if supported."""
    if len(np.unique(y_test)) != 2:
        return None
    if not (hasattr(estimator, "predict_proba") or hasattr(estimator, "decision_function")):
        return None

    fig, ax = plt.subplots(figsize=(4.2, 3.6), facecolor="#111827")
    ax.set_facecolor("#111827")
    display = RocCurveDisplay.from_estimator(
        estimator, X_test, y_test, ax=ax
    )
    if getattr(display, "line_", None) is not None:
        display.line_.set_color("#10b981")
        display.line_.set_linewidth(2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#6b7280", lw=1)
    ax.set_title(f"{model_name} — ROC Curve", color="#f9fafb", fontsize=10, pad=10)
    ax.tick_params(colors="#d1d5db")
    ax.xaxis.label.set_color("#d1d5db")
    ax.yaxis.label.set_color("#d1d5db")
    ax.legend(facecolor="#1f2937", edgecolor="#374151", labelcolor="#f9fafb", fontsize=8)
    for spine in ax.spines.values():
        spine.set_color("#374151")
    return _fig_to_base64(fig)


def _plot_feature_importance(estimator, feature_names: list[str], model_name: str) -> str | None:
    """Plots top 10 feature importances if the model exposes them."""
    importances = None
    if hasattr(estimator, "feature_importances_"):
        importances = np.array(estimator.feature_importances_)
    elif hasattr(estimator, "coef_"):
        coef = np.array(estimator.coef_)
        importances = np.abs(coef[0] if coef.ndim > 1 else coef)

    if importances is None or len(importances) != len(feature_names):
        return None

    top_idx = np.argsort(importances)[-10:]
    top_names = [feature_names[i] for i in top_idx]
    top_vals = importances[top_idx]

    fig, ax = plt.subplots(figsize=(5.5, 3.6), facecolor="#111827")
    ax.set_facecolor("#111827")
    ax.barh(top_names, top_vals, color="#2563eb", height=0.6)
    ax.set_title(f"{model_name} — Top Features", color="#f9fafb", fontsize=10, pad=10)
    ax.tick_params(colors="#d1d5db", labelsize=8)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#374151")
    return _fig_to_base64(fig)


def build_top3_report_data(
    top3_entries: list[dict],
    X_test,
    y_test,
    feature_names: list[str],
    task_type: str = "classification",
) -> list[dict]:
    """
    top3_entries: list of up to 3 dicts, each containing:
      - 'name': model name
      - 'metrics': dict of scores (accuracy, f1, cv_score, etc.)
      - 'estimator': fitted scikit-learn estimator or Pipeline
    """
    report_models = []
    for rank, entry in enumerate(top3_entries[:3], start=1):
        name = entry["name"]
        estimator = entry["estimator"]
        # Handle Pipeline wrapping a final step named 'model' or 'clf'
        inner_est = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator

        y_pred = estimator.predict(X_test)

        cm_img = None
        roc_img = None
        if task_type == "classification":
            cm_img = _plot_confusion_matrix(y_test, y_pred, name)
            roc_img = _plot_roc_curve(estimator, X_test, y_test, name)

        fi_img = _plot_feature_importance(inner_est, feature_names, name)

        report_models.append({
            "rank": rank,
            "name": name,
            "metrics": entry.get("metrics", {}),
            "confusion_matrix": cm_img,
            "roc_curve": roc_img,
            "feature_importance": fi_img,
        })

    return report_models