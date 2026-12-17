import pandas as pd
from pathlib import Path


def allowed_file(filename: str, allowed_extensions: set[str]) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_extensions


def validate_and_load_csv(filepath: Path) -> tuple[pd.DataFrame | None, str | None]:
    """Validate uploaded CSV and return (DataFrame, error_message)."""
    if filepath.stat().st_size == 0:
        return None, "The uploaded file is empty."

    try:
        df = pd.read_csv(filepath)
    except pd.errors.EmptyDataError:
        return None, "The CSV file contains no readable data."
    except pd.errors.ParserError:
        return None, "Invalid CSV format. Please check delimiters and quoting."
    except Exception as exc:
        return None, f"Could not read CSV file: {exc}"

    if df.empty:
        return None, "The CSV file has headers but zero rows."

    if df.shape[1] < 2:
        return None, "Dataset must contain at least 2 columns (features + target)."

    # Check duplicate column names (Pandas appends .1, .2 automatically on read)
    raw_headers = pd.read_csv(filepath, nrows=0).columns.tolist()
    if any(col.startswith("Unnamed:") for col in df.columns):
        return None, "Missing or malformed column header detected."
    if len(set(df.columns)) != len(raw_headers):
        return None, "Duplicate column names detected."

    return df, None