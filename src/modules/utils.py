from pathlib import Path

def get_project_root() -> Path:
    """Returns the root path of the project."""
    return Path(__file__).parent.parent.parent

def get_data_path() -> Path:
    """Returns the path to the data directory."""
    return get_project_root() / "data"