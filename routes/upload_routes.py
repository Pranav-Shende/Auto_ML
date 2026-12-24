import pandas as pd
from pathlib import Path
from ml_engine.data_analyzer import analyze_dataset,build_eda_charts
from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for
from utils.file_utils import (
    build_metadata,
    get_dataset_metadata,
    load_all_datasets,
    save_dataset_metadata,
    save_uploaded_csv,
    delete_dataset_metadata,
)
from utils.validation import allowed_file, validate_and_load_csv

upload_bp = Blueprint("upload", __name__)


@upload_bp.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        file = request.files.get("dataset_file")

        if not file or file.filename == "":
            flash("Please select a CSV file to upload.", "warning")
            return redirect(request.url)

        if not allowed_file(file.filename, current_app.config["ALLOWED_EXTENSIONS"]):
            flash("Only .csv files are currently supported.", "danger")
            return redirect(request.url)

        dataset_id, save_path, size_mb = save_uploaded_csv(file, file.filename)
        df, error = validate_and_load_csv(save_path)

        if error:
            save_path.unlink(missing_ok=True)
            flash(error, "danger")
            return redirect(request.url)

        metadata = build_metadata(
            dataset_id=dataset_id,
            original_filename=file.filename,
            filepath=str(save_path),
            rows=int(df.shape[0]),
            cols=int(df.shape[1]),
            size_mb=size_mb,
        )
        save_dataset_metadata(dataset_id, metadata)
        flash(f"Uploaded '{file.filename}' ({df.shape[0]:,} rows × {df.shape[1]} columns).", "success")
        return redirect(url_for("upload.dataset_overview", dataset_id=dataset_id))

    return render_template("upload.html", active_page="upload")


@upload_bp.route("/dataset")
def dataset_index():
    datasets = load_all_datasets()
    if datasets:
        latest_id = list(datasets.keys())[-1]
        return redirect(url_for("upload.dataset_overview", dataset_id=latest_id))
    return render_template("dataset_overview.html", metadata=None, active_page="dataset")


@upload_bp.route("/dataset/<dataset_id>")
def dataset_overview(dataset_id: str):
    metadata = get_dataset_metadata(dataset_id)
    if not metadata:
        flash("Dataset not found.", "warning")
        return redirect(url_for("upload.upload"))


    df = pd.read_csv(Path(metadata["filepath"]))
    preview_rows = df.head(15).to_dict(orient="records")
    columns = df.columns.tolist()
    analysis = analyze_dataset(df)
    eda_charts = build_eda_charts(df)

    return render_template(
        "dataset_overview.html",
        metadata=metadata,
        columns=columns,
        preview_rows=preview_rows,
        analysis=analysis,
        eda_charts=eda_charts,
        active_page="dataset",
    )

    

@upload_bp.route("/datasets")
def dataset_library():
    datasets = load_all_datasets()
    # Reverse so the newest uploads appear at the top
    dataset_list = list(reversed(list(datasets.values())))
    return render_template(
        "datasets.html",
        datasets=dataset_list,
        active_page="datasets",
    )


@upload_bp.route("/datasets/<dataset_id>/delete", methods=["POST"])
def delete_dataset(dataset_id: str):
    metadata = get_dataset_metadata(dataset_id)
    if not metadata:
        flash("Dataset not found.", "warning")
        return redirect(url_for("upload.dataset_library"))

    delete_dataset_metadata(dataset_id)
    flash(f"Deleted '{metadata['filename']}'.", "info")
    return redirect(url_for("upload.dataset_library"))