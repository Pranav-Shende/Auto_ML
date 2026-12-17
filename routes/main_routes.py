from flask import Blueprint, render_template

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def dashboard():
    # Placeholder stats until we wire up instance/ metadata tracking
    stats = {
        "total_experiments": 0,
        "models_trained": 0,
        "best_score": "—",
        "datasets_uploaded": 0,
    }
    return render_template("dashboard.html", stats=stats, active_page="dashboard")


@main_bp.route("/upload")
def upload():
    return render_template("upload.html", active_page="upload")


@main_bp.route("/dataset")
def dataset_overview():
    return render_template("dataset_overview.html", active_page="dataset")


@main_bp.route("/training")
def training():
    return render_template("training.html", active_page="training")


@main_bp.route("/results")
def results():
    return render_template("results.html", active_page="results")


@main_bp.route("/predict")
def predict():
    return render_template("prediction.html", active_page="predict")