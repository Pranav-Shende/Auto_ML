import io
from pathlib import Path
import joblib
import pandas as pd
from flask import Blueprint, flash, redirect, render_template, request, send_file, url_for

from routes.training_routes import load_all_experiments

prediction_bp = Blueprint("prediction", __name__)


def _get_experiment(exp_id: str | None = None) -> dict | None:
    experiments = load_all_experiments()
    if not experiments:
        return None
    target_id = exp_id or list(experiments.keys())[-1]
    return experiments.get(target_id)


@prediction_bp.route("/download-model/<exp_id>")
def download_model(exp_id: str):
    exp = _get_experiment(exp_id)
    if not exp or not Path(exp["model_path"]).exists():
        flash("Trained model file not found.", "danger")
        return redirect(url_for("training.results"))

    filename = f"{exp['exp_id']}_{exp['best_model_name'].lower().replace(' ', '_')}.joblib"
    return send_file(exp["model_path"], as_attachment=True, download_name=filename)


@prediction_bp.route("/predict", methods=["GET", "POST"])
@prediction_bp.route("/predict/<exp_id>", methods=["GET", "POST"])
def predict(exp_id: str | None = None):
    experiments = load_all_experiments()
    exp = _get_experiment(exp_id)

    if not exp:
        return render_template("prediction.html", exp=None, active_page="predict")

    single_result = None
    batch_error = None

    if request.method == "POST":
        action = request.form.get("action")
        model = joblib.load(exp["model_path"])
        feature_cols = exp["feature_columns"]

        if action == "single":
            row_data = {}
            for col in feature_cols:
                raw_val = request.form.get(f"feat_{col}", "").strip()
                try:
                    row_data[col] = float(raw_val) if raw_val != "" else None
                except ValueError:
                    row_data[col] = raw_val

            input_df = pd.DataFrame([row_data])
            pred = model.predict(input_df)[0]
            single_result = {"prediction": pred}

            if exp["task_type"] == "classification" and hasattr(model, "predict_proba"):
                probs = model.predict_proba(input_df)[0]
                single_result["confidence"] = round(float(max(probs)) * 100, 1)

        elif action == "batch":
            file = request.files.get("batch_file")
            if not file or file.filename == "":
                batch_error = "Please select a CSV file for batch prediction."
            else:
                try:
                    batch_df = pd.read_csv(file)
                    missing = [c for c in feature_cols if c not in batch_df.columns]
                    if missing:
                        batch_error = f"Missing required columns: {', '.join(missing)}"
                    else:
                        preds = model.predict(batch_df[feature_cols])
                        batch_df["predicted_" + exp["target_col"]] = preds

                        buffer = io.BytesIO()
                        batch_df.to_csv(buffer, index=False)
                        buffer.seek(0)
                        return send_file(
                            buffer,
                            mimetype="text/csv",
                            as_attachment=True,
                            download_name=f"predictions_{exp['exp_id']}.csv",
                        )
                except Exception as exc:
                    batch_error = f"Batch prediction failed: {exc}"

    return render_template(
        "prediction.html",
        exp=exp,
        experiments=experiments,
        single_result=single_result,
        batch_error=batch_error,
        active_page="predict",
    )