import json
import uuid
from datetime import datetime
from pathlib import Path
from flask import current_app


def _metadata_path() -> Path:
    return current_app.config["INSTANCE_FOLDER"] / "datasets.json"


def load_all_datasets() -> dict:
    path = _metadata_path()
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_dataset_metadata(dataset_id: str, metadata: dict) -> None:
    datasets = load_all_datasets()
    datasets[dataset_id] = metadata
    with open(_metadata_path(), "w", encoding="utf-8") as f:
        json.dump(datasets, f, indent=2)


def get_dataset_metadata(dataset_id: str) -> dict | None:
    return load_all_datasets().get(dataset_id)


def save_uploaded_csv(file_storage, original_filename: str) -> tuple[str, Path, float]:
    """Save CSV under a unique server-generated filename (never trusting user input)."""
    dataset_id = f"ds_{uuid.uuid4().hex[:8]}"
    safe_filename = f"{dataset_id}.csv"
    save_path = current_app.config["UPLOAD_FOLDER"] / safe_filename

    file_storage.save(save_path)
    size_mb = round(save_path.stat().st_size / (1024 * 1024), 3)
    return dataset_id, save_path, size_mb


def build_metadata(dataset_id: str, original_filename: str, filepath: str, rows: int, cols: int, size_mb: float) -> dict:
    return {
        "dataset_id": dataset_id,
        "filename": original_filename,
        "filepath": filepath,
        "rows": rows,
        "columns": cols,
        "size_mb": size_mb,
        "uploaded_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }

def delete_dataset_metadata(dataset_id: str) -> bool:
    datasets = load_all_datasets()
    metadata = datasets.pop(dataset_id, None)
    if not metadata:
        return False

    Path(metadata["filepath"]).unlink(missing_ok=True)
    with open(_metadata_path(), "w", encoding="utf-8") as f:
        json.dump(datasets, f, indent=2)
    return True