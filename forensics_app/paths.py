"""Project-anchored locations for saved models and datasets."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATASETS_DIR = PROJECT_ROOT / "datasets"
CLIP_EVAL_DIR = DATASETS_DIR / "clip_eval"


def resolve_path(path: str | Path) -> Path:
    """Return an absolute path for a user-supplied or default path."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    return PROJECT_ROOT / candidate
