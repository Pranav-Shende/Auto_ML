import json
import uuid
from datetime import datetime
from pathlib import Path
import joblib
import pandas as pd
from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for

from utils.file_utils import get_dataset_metadata, load_all_datasets
from ml_engine.task_detector import detect_task
from ml_engine.trainer import train_and_compare
from ml_engine.optimizer import tune_model, PARAM_GRIDS
from flask import send_file

training_bp = Blueprint("training", __name__)


def _experiments_path() -> Path:
    return current_app.config["INSTANCE_FOLDER"] / "experiments.json"


def load_all_experiments() -> dict:
    path = _experiments_path()
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_experiment(exp_id: str, data: dict) -> None:
    experiments = load_all_experiments()
    experiments[exp_id] = data
    with open(_experiments_path(), "w", encoding="utf-8") as f:
        json.dump(experiments, f, indent=2)


@training_bp.route("/training", methods=["GET", "POST"])
def training():
    datasets = load_all_datasets()
    if not datasets:
        flash("Please upload a dataset before training models.", "warning")
        return redirect(url_for("upload.upload"))

    dataset_id = request.values.get("dataset_id") or list(datasets.keys())[-1]
    metadata = get_dataset_metadata(dataset_id)
    if not metadata:
        flash("Selected dataset not found.", "warning")
        return redirect(url_for("upload.upload"))

    df = pd.read_csv(Path(metadata["filepath"]))
    columns = df.columns.tolist()

    if request.method == "POST":
        target_col = request.form.get("target_column")
        mode = request.form.get("mode", "standard")
        task_override = request.form.get("task_override", "auto")

        if not target_col or target_col not in columns:
            flash("Please select a valid target column.", "danger")
            return redirect(request.url)

        detected = detect_task(df, target_col)
        task_type = detected["task_type"] if task_override == "auto" else task_override

        try:
            output = train_and_compare(df, target_col, task_type, mode=mode)
        except Exception as exc:
            flash(f"Training failed: {exc}", "danger")
            return redirect(request.url)

        exp_id = f"exp_{uuid.uuid4().hex[:8]}"
        model_path = current_app.config["SAVED_MODELS_FOLDER"] / f"{exp_id}.joblib"
        joblib.dump(output["best_pipeline"], model_path)

        # Save standalone Top-3 HTML report
        reports_dir = current_app.config["INSTANCE_FOLDER"] / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        report_path = reports_dir / f"{exp_id}.html"
        report_html = render_template(
            "report_top3.html",
            dataset_name=metadata["filename"],
            target_col=target_col,
            report_models=output["report_models"],
        )
        report_path.write_text(report_html, encoding="utf-8")

        exp_record = {
            "exp_id": exp_id,
            "dataset_id": dataset_id,
            "dataset_name": metadata["filename"],
            "target_col": target_col,
            "task_type": output["task_type"],
            "primary_metric": output["primary_metric"],
            "mode": output["mode"],
            "rows_used": output["rows_used"],
            "feature_columns": output["feature_columns"],
            "best_model_name": output["best_model_name"],
            "best_score": output["best_score"],
            "model_path": str(model_path),
            "leaderboard": output["leaderboard"],
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "report_path": str(report_path),
        }
        save_experiment(exp_id, exp_record)
        flash(f"Completed {len(output['leaderboard'])} models! Best: {output['best_model_name']}.", "success")
        return redirect(url_for("training.results", exp_id=exp_id))

    return render_template(
        "training.html",
        metadata=metadata,
        datasets=datasets,
        columns=columns,
        active_page="training",
    )


@training_bp.route("/results")
@training_bp.route("/results/<exp_id>")
def results(exp_id: str | None = None):
    experiments = load_all_experiments()
    if not experiments:
        return render_template("results.html", exp=None, active_page="results")

    selected_id = exp_id or list(experiments.keys())[-1]
    exp = experiments.get(selected_id)
    if not exp:
        flash("Experiment not found.", "warning")
        return redirect(url_for("training.results"))

    return render_template("results.html", exp=exp, active_page="results")



@training_bp.route("/optimize/<exp_id>", methods=["POST"])
def optimize(exp_id: str):
    experiments = load_all_experiments()
    exp = experiments.get(exp_id)
    if not exp:
        flash("Experiment not found.", "warning")
        return redirect(url_for("training.results"))

    model_name = request.form.get("model_name", exp["best_model_name"])
    metadata = get_dataset_metadata(exp["dataset_id"])
    df = pd.read_csv(Path(metadata["filepath"]))

    try:
        tuned = tune_model(df, exp["target_col"], exp["task_type"], model_name, n_iter=10)
    except Exception as exc:
        flash(f"Optimization failed: {exc}", "danger")
        return redirect(url_for("training.results", exp_id=exp_id))

    # Append tuned result and re-sort leaderboard
    primary = exp["primary_metric"]
    exp["leaderboard"].append({
        "model_name": tuned["model_name"],
        "cv_score": tuned["cv_score"],
        "train_time": tuned["train_time"],
        **{k: v for k, v in tuned.items() if k in ("accuracy", "precision", "recall", "f1", "r2", "mae", "rmse", "mse")},
    })
    exp["leaderboard"].sort(key=lambda r: r[primary], reverse=True)
    for idx, row in enumerate(exp["leaderboard"], start=1):
        row["rank"] = idx

    # Replace saved best model if tuned version wins
    if tuned[primary] >= exp["best_score"]:
        joblib.dump(tuned["best_pipeline"], exp["model_path"])
        exp["best_model_name"] = tuned["model_name"]
        exp["best_score"] = tuned[primary]

    save_experiment(exp_id, exp)
    clean_params = ", ".join(
    f"{k.replace('model__', '').replace('_', ' ').title()}: {v}"
    for k, v in tuned["best_params"].items()
)
    flash(f"Tuned {model_name}! Best params — {clean_params}", "success")
    return redirect(url_for("training.results", exp_id=exp_id))



@training_bp.route("/report/<exp_id>")
def report_view(exp_id: str):
    exp = load_all_experiments().get(exp_id)
    if not exp or not exp.get("report_path") or not Path(exp["report_path"]).exists():
        flash("Report not found for this experiment. Try running a new training job.", "warning")
        return redirect(url_for("training.results", exp_id=exp_id))
    return send_file(Path(exp["report_path"]), mimetype="text/html")


@training_bp.route("/report/<exp_id>/download")
def report_download(exp_id: str):
    exp = load_all_experiments().get(exp_id)
    if not exp or not exp.get("report_path") or not Path(exp["report_path"]).exists():
        flash("Report not found for this experiment.", "warning")
        return redirect(url_for("training.results", exp_id=exp_id))
    return send_file(
        Path(exp["report_path"]),
        mimetype="text/html",
        as_attachment=True,
        download_name=f"AutoML_Top3_Report_{exp_id}.html",
    )