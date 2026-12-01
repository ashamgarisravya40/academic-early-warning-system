"""Scoring helpers shared by evaluation, explanations, tests and the Streamlit app."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from . import common as C
from .preprocess import clean


def predict_with_cutoff(proba: np.ndarray, classes, cutoff: float) -> np.ndarray:
    """Predict 'High' if P(High) >= cutoff, otherwise the likelier of the other classes."""
    classes = list(classes)
    hi = classes.index("High")
    others = np.array([i for i in range(len(classes)) if i != hi])
    best_other = others[np.argmax(proba[:, others], axis=1)]
    idx = np.where(proba[:, hi] >= cutoff, hi, best_other)
    return np.array(classes, dtype=object)[idx]


def load_bundle(path=C.FINAL_MODEL) -> dict:
    """Load the saved final model bundle (pipeline, cutoff, features, reference stats...)."""
    return joblib.load(path)


def missing_columns(df: pd.DataFrame) -> list[str]:
    """Columns the model needs that are absent from `df`."""
    return [c for c in C.RAW_FEATURES if c not in df.columns]


def prepare_input(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the same cleaning rules used in training to an uploaded dataframe."""
    absent = missing_columns(df)
    if absent:
        raise ValueError(f"Missing required column(s): {', '.join(absent)}")
    return clean(df)


def score(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Return `df` plus class probabilities and the final risk decision."""
    pipe = bundle["pipeline"]
    proba = pipe.predict_proba(C.get_X(df))
    out = df.copy().reset_index(drop=True)
    for i, cls in enumerate(pipe.classes_):
        out[f"p_{cls}"] = proba[:, i]
    out["risk_pred"] = predict_with_cutoff(proba, pipe.classes_, bundle["cutoff"])
    return out


def top_factors(row: pd.Series, bundle: dict, k: int = 3) -> list[str]:
    """Plain-English list of the indicators pulling this student towards higher risk.

    APPROXIMATION (not exact model attribution): for each feature we multiply
    (a) its permutation importance on validation data by
    (b) how far the student is BELOW the training average, in standard deviations.
    All indicators are 'higher is better', so only below-average values count.
    """
    ref = bundle["reference"]
    weights = bundle.get("importance") or {f: 1.0 for f in C.MODEL_FEATURES}
    derived = C.add_derived(pd.DataFrame([row]))
    scored = []
    for f in C.MODEL_FEATURES:
        val = derived.iloc[0][f]
        if pd.isna(val):
            continue
        mean, std = ref["mean"][f], ref["std"][f] or 1.0
        z_below = (mean - val) / std
        if z_below > 0:
            scored.append((weights.get(f, 0.0) * z_below, f, val, mean))
    scored.sort(reverse=True)
    return [
        f"{C.FEATURE_LABELS[f]}: {val:.1f} (training average {mean:.1f})"
        for _, f, val, mean in scored[:k]
    ]


def with_display_id(scored: pd.DataFrame, authorized: bool) -> pd.DataFrame:
    """Add a `display_id` column. Real student IDs are shown ONLY in authorized view."""
    out = scored.copy()
    if authorized and "student_id" in out.columns:
        out["display_id"] = out["student_id"].astype(str)
    else:
        out["display_id"] = [f"Student #{i + 1}" for i in range(len(out))]
    return out


def neutral_actions(risk: str) -> list[str]:
    """Neutral prompts for a human reviewer. They are NOT decisions."""
    base = {
        "High": [
            "Review the student's attendance and recent internal results.",
            "Consider an informal one-to-one conversation to understand any difficulties.",
            "Check whether academic or counselling support is available and relevant.",
        ],
        "Medium": [
            "Keep the student on a watch list until the next assessment.",
            "Consider sharing a reminder of available academic resources.",
        ],
        "Low": ["No action suggested by the model; continue routine monitoring."],
    }
    return base.get(risk, [])
