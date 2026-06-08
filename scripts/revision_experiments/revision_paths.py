"""Shared paths for JISA major-revision diagnostic artifacts."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REVISION_ROOT = PROJECT_ROOT / "outputs" / "revision"
REVISION_TABLES = REVISION_ROOT / "tables"
REVISION_FIGURES = REVISION_ROOT / "figures"
REVISION_JSON = REVISION_ROOT / "json"
REVISION_REPORTS = REVISION_ROOT / "reports"
REVISION_MODELS = REVISION_ROOT / "models"
REVISION_MODELS_CNN = REVISION_MODELS / "cnn"


def ensure_revision_dirs() -> None:
    for p in (
        REVISION_TABLES,
        REVISION_FIGURES,
        REVISION_JSON,
        REVISION_REPORTS,
        REVISION_MODELS,
        REVISION_MODELS_CNN,
    ):
        p.mkdir(parents=True, exist_ok=True)
