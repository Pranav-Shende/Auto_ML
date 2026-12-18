from flask import Blueprint, render_template
from utils.file_utils import load_all_datasets

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def dashboard():
    datasets = load_all_datasets()
    stats = {
        "total_experiments": 0,
        "models_trained": 0,
        "best_score": "—",
        "datasets_uploaded": len(datasets),
    }
    return render_template("dashboard.html", stats=stats, active_page="dashboard")


@main_bp.route("/training")
def training():
    return render_template("training.html", active_page="training")


@main_bp.route("/results")
def results():
    return render_template("results.html", active_page="results")


@main_bp.route("/predict")
def predict():
    return render_template("prediction.html", active_page="predict")