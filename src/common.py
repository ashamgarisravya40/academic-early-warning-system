"""Shared configuration and helpers for the early-warning project.

All paths are relative to the repository root so every script runs from any folder.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "student_academic_synthetic.csv"
DATA_CLEAN = ROOT / "data" / "processed" / "clean.csv"
SPLIT_FILE = ROOT / "data" / "processed" / "split.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
DOCS_DIR = ROOT / "docs"
FINAL_MODEL = MODELS_DIR / "final_model.joblib"

RANDOM_STATE = 42
TARGET = "risk_label"
CLASSES = ["High", "Low", "Medium"]  # alphabetical = scikit-learn's class order
DISPLAY_ORDER = ["Low", "Medium", "High"]

RAW_FEATURES = [
    "attendance_pct",
    "internal1_marks",
    "internal2_marks",
    "assignment_pct",
    "quiz_pct",
    "prev_sem_pct",
]
DERIVED_FEATURES = ["internal_trend"]  # internal2_marks - internal1_marks
MODEL_FEATURES = RAW_FEATURES + DERIVED_FEATURES
PCT_COLS = ["attendance_pct", "assignment_pct", "quiz_pct", "prev_sem_pct"]
MARK_COLS = ["internal1_marks", "internal2_marks"]
MARK_MAX = 30.0

# Columns that must NEVER be model features.
LEAKAGE_COLUMNS = ["end_sem_pct", "student_id", "gender", "section", TARGET]

BANNER = "Decision support only. Faculty review required. Synthetic data."

FEATURE_LABELS = {
    "attendance_pct": "Attendance (%)",
    "internal1_marks": "Internal 1 marks (/30)",
    "internal2_marks": "Internal 2 marks (/30)",
    "assignment_pct": "Assignments (%)",
    "quiz_pct": "Quizzes (%)",
    "prev_sem_pct": "Previous semester (%)",
    "internal_trend": "Internal trend (Int2 - Int1)",
}


def ensure_dirs() -> None:
    """Create every output folder the pipeline writes to."""
    for p in [DATA_RAW.parent, DATA_CLEAN.parent, MODELS_DIR, FIG_DIR, DOCS_DIR]:
        p.mkdir(parents=True, exist_ok=True)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add features derived ONLY from the six raw indicators."""
    out = df.copy()
    out["internal_trend"] = out["internal2_marks"] - out["internal1_marks"]
    return out


def get_X(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model feature matrix (raw + derived features, in fixed order)."""
    return add_derived(df)[MODEL_FEATURES]


def load_clean() -> pd.DataFrame:
    """Load the cleaned dataset written by preprocess.py."""
    return pd.read_csv(DATA_CLEAN)


def load_split(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Return the rows of `df` belonging to split `name` ('train', 'val' or 'test')."""
    split = pd.read_csv(SPLIT_FILE)
    ids = split.loc[split["split"] == name, "student_id"]
    return df[df["student_id"].isin(ids)].reset_index(drop=True)


def to_py(obj):
    """Convert numpy types to plain Python so objects can be JSON-serialised."""
    if isinstance(obj, dict):
        return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_py(obj), indent=2), encoding="utf-8")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    """Render a DataFrame as a GitHub-style markdown table (no extra dependencies)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append("n/a" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
