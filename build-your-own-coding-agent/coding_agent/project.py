"""Scaffold a new project by copying the Django template (the tutorial's `start` function)."""

import shutil
from pathlib import Path

from .config import ROOT

TEMPLATE_DIR = ROOT / "django_template"
PROJECTS_DIR = ROOT / "projects"

# Don't copy local environments, caches or the template's database into new projects.
_IGNORE = shutil.ignore_patterns(".venv", "__pycache__", ".git", "db.sqlite3")


def start(project_name: str) -> Path | None:
    """Copy the template into `projects/<project_name>` and return its path, or None on failure."""
    project_name = project_name.strip()
    if not project_name:
        print("Project name cannot be empty.")
        return None
    if Path(project_name).name != project_name or project_name in {".", ".."}:
        print("Project name must be a plain folder name, without slashes.")
        return None

    if not TEMPLATE_DIR.exists():
        print(f"Template not found at {TEMPLATE_DIR}. Run `make template` first.")
        return None

    project_dir = PROJECTS_DIR / project_name
    if project_dir.exists():
        print(f"Directory '{project_dir}' already exists. Please choose a different name or remove the existing directory.")
        return None

    shutil.copytree(TEMPLATE_DIR, project_dir, ignore=_IGNORE)
    print(f"Django template copied to '{project_dir}'.")
    return project_dir
