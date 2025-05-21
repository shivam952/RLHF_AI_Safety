import math
from pathlib import Path

def get_project_root() -> Path:
    """Returns the root path of the project."""
    return Path(__file__).parent.parent.parent

def get_data_path() -> Path:
    """Returns the path to the data directory."""
    return get_project_root() / "data"

def get_time_string(t: float) -> str:
    """
    Convert a time in seconds to a human-readable string
    """

    if t < 60:
        return f"{t:.2f} seconds"
    elif t < 3600:
        return f"{math.floor(t / 60)} minutes and {t % 60:.2f} seconds"
    elif t < 86400:
        return f"{math.floor(t / 3600)} hours, {math.floor(t / 60) % 60} minutes, and {t % 60:.2f} seconds"
    else:
        return (f"{math.floor(t / 86400)} days, {math.floor(t / 3600) % 24} hours, {math.floor(t / 60) % 60} minutes, "
                f"and {t % 60:.2f} seconds")
    