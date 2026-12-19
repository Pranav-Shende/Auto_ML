from flask import Blueprint, render_template
from utils.file_utils import load_all_datasets
from routes.training_routes import load_all_experiments

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def dashboard():
    datasets = load_all_datasets()
    experiments = load_all_experiments()
    models_trained = sum(len(e.get("leaderboard", [])) for e in experiments.values())
    latest_best = list(experiments.values())[-1]["best_score"] if experiments else "—"
    stats = {
        "total_experiments": len(experiments),
        "models_trained": models_trained,
        "best_score": latest_best,
        "datasets_uploaded": len(datasets),
    }
    return render_template("dashboard.html", stats=stats, active_page="dashboard")


@main_bp.route("/predict")
def predict():
    return render_template("prediction.html", active_page="predict")