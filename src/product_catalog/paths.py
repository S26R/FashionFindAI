"""Resolve catalog asset paths across machines and working directories."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_catalog_image_path(path: str | Path) -> Path:
    """Resolve an image path stored in the catalog.

    Supports current-machine absolute paths and project-relative paths so a
    catalog remains usable after moving or cloning the project.
    """
    candidate = Path(path)
    if candidate.is_file():
        return candidate

    project_candidate = PROJECT_ROOT / candidate
    if project_candidate.is_file():
        return project_candidate

    # Recover project-relative paths from absolute paths written by older
    # versions of the catalog generators.
    parts = candidate.parts
    for index in range(len(parts) - 1):
        if tuple(part.lower() for part in parts[index:index + 2]) == ("data", "raw"):
            recovered = PROJECT_ROOT.joinpath(*parts[index:])
            if recovered.is_file():
                return recovered

    return project_candidate
