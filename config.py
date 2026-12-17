import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-change-in-production")

    # Storage directories
    UPLOAD_FOLDER = BASE_DIR / "uploads"
    SAVED_MODELS_FOLDER = BASE_DIR / "saved_models"
    INSTANCE_FOLDER = BASE_DIR / "instance"

    # Upload constraints
    MAX_CONTENT_LENGTH = 25 * 1024 * 1024  # 25 MB limit
    ALLOWED_EXTENSIONS = {"csv"}

    # Ensure required directories exist
    for folder in (UPLOAD_FOLDER, SAVED_MODELS_FOLDER, INSTANCE_FOLDER):
        folder.mkdir(parents=True, exist_ok=True)