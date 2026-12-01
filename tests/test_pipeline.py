"""Tests for the early-warning pipeline. Run from the repo root:  pytest -q

Tests marked "needs artifacts" skip with a clear message until `python run_all.py` has run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import common as C  # noqa: E402
from src import inference as inf  # noqa: E402
from src.evaluate import choose_cutoff  # noqa: E402
from src.explain import group_metrics  # noqa: E402
from src.preprocess import build_preprocessor, clean  # noqa: E402


def _row(**kw):
    base = {
        "student_id": "S1", "gender": "Female", "section": "A", "attendance_pct": 80.0,
        "internal1_marks": 20.0, "internal2_marks": 22.0, "assignment_pct": 75.0,
        "quiz_pct": 70.0, "prev_sem_pct": 65.0, "end_sem_pct": 60.0, "risk_label": "Low",
    }
    base.update(kw)
    return base


def _need_artifacts():
    if not (C.FINAL_MODEL.exists() and C.SPLIT_FILE.exists() and C.DATA_CLEAN.exists()):
        pytest.skip("needs artifacts: run `python run_all.py` first")


# ---------- cleaning rules (one test per rule) ----------
def test_clean_removes_exact_duplicates():
    df = pd.DataFrame([_row(), _row(), _row(student_id="S2")])
    out, rep = clean(df)
    assert len(out) == 2 and rep["duplicates_removed"] == 1


def test_clean_converts_percent_strings():
    df = pd.DataFrame([_row(attendance_pct="78.5%"), _row(student_id="S2", attendance_pct=90.0)])
    df["attendance_pct"] = df["attendance_pct"].astype(str)
    out, rep = clean(df)
    assert out["attendance_pct"].tolist() == [78.5, 90.0]
    assert rep["percent_strings_converted"]["attendance_pct"] == 1


def test_clean_blanks_out_of_range_values():
    df = pd.DataFrame([
        _row(student_id="A", attendance_pct=130.0),
        _row(student_id="B", internal1_marks=35.0),
        _row(student_id="C", quiz_pct=-5.0),
    ])
    out, rep = clean(df)
    assert out["attendance_pct"].isna().sum() == 1
    assert out["internal1_marks"].isna().sum() == 1
    assert out["quiz_pct"].isna().sum() == 1
    assert sum(rep["out_of_range_set_to_nan"].values()) == 3


def test_clean_does_not_fill_missing_values():
    df = pd.DataFrame([_row(quiz_pct=np.nan)])
    out, _ = clean(df)
    assert out["quiz_pct"].isna().all()  # imputation belongs inside the Pipeline


def test_clean_drops_rows_without_target():
    df = pd.DataFrame([_row(), _row(student_id="S2", risk_label=np.nan)])
    out, rep = clean(df)
    assert len(out) == 1 and rep["missing_target_removed"] == 1


# ---------- leakage ----------
def test_feature_list_has_no_leakage_columns():
    assert not set(C.MODEL_FEATURES) & set(C.LEAKAGE_COLUMNS)
    X = C.get_X(pd.DataFrame([_row()]))
    assert list(X.columns) == C.MODEL_FEATURES
    assert not set(X.columns) & set(C.LEAKAGE_COLUMNS)


def test_preprocessor_only_uses_model_features():
    prep = build_preprocessor()
    used = [c for _, _, cols in prep.transformers for c in cols]
    assert used == C.MODEL_FEATURES


def test_final_bundle_features_have_no_leakage():
    _need_artifacts()
    bundle = inf.load_bundle()
    assert not set(bundle["features"]) & set(C.LEAKAGE_COLUMNS)
    assert list(bundle["pipeline"].named_steps) == ["prep", "model"]  # preprocessing inside Pipeline


# ---------- split ----------
def test_split_has_no_overlap_and_is_stratified():
    _need_artifacts()
    df, split = C.load_clean(), pd.read_csv(C.SPLIT_FILE)
    parts = {k: set(split.loc[split["split"] == k, "student_id"]) for k in ["train", "val", "test"]}
    assert not parts["train"] & parts["val"]
    assert not parts["train"] & parts["test"]
    assert not parts["val"] & parts["test"]
    assert sum(len(v) for v in parts.values()) == len(df)
    overall = df[C.TARGET].value_counts(normalize=True)
    for name, ids in parts.items():
        share = df[df["student_id"].isin(ids)][C.TARGET].value_counts(normalize=True)
        for cls in overall.index:
            assert abs(share.get(cls, 0) - overall[cls]) < 0.05, (name, cls)


# ---------- cutoff and prediction ----------
def test_cutoff_rule_flags_high_first():
    classes = ["High", "Low", "Medium"]
    proba = np.array([[0.40, 0.35, 0.25],   # P(High) >= 0.35 -> High
                      [0.20, 0.50, 0.30],   # below cutoff -> likelier of Low/Medium = Low
                      [0.20, 0.30, 0.50]])  # -> Medium
    pred = inf.predict_with_cutoff(proba, classes, 0.35)
    assert pred.tolist() == ["High", "Low", "Medium"]


def test_choose_cutoff_meets_recall_target_when_possible():
    rng = np.random.default_rng(0)
    y = np.array(["High"] * 40 + ["Low"] * 80 + ["Medium"] * 80)
    p_high = np.where(y == "High", rng.beta(5, 2, 200), rng.beta(2, 5, 200))
    rest = (1 - p_high) / 2
    proba = np.column_stack([p_high, rest, rest])  # classes: High, Low, Medium
    res = choose_cutoff(y, proba, ["High", "Low", "Medium"], target=0.75)
    assert res["mode"] == "recall_target" and res["recall"] >= 0.75


def test_final_model_predicts_only_valid_labels():
    _need_artifacts()
    bundle = inf.load_bundle()
    scored = inf.score(C.load_clean().head(50), bundle)
    assert set(scored["risk_pred"]) <= {"Low", "Medium", "High"}
    probs = scored[["p_High", "p_Low", "p_Medium"]].sum(axis=1)
    assert np.allclose(probs, 1.0)


# ---------- fairness helper ----------
def test_group_metrics_computes_recall_and_fpr():
    test = pd.DataFrame({
        C.TARGET: ["High", "High", "Low", "Low", "High", "Low"],
        "gender": ["F", "F", "F", "M", "M", "M"],
    })
    pred = np.array(["High", "Low", "High", "Low", "High", "Low"], dtype=object)
    out = group_metrics(test, pred, "gender").set_index("group")
    assert out.loc["F", "high_recall"] == 0.5 and out.loc["F", "false_positive_rate"] == 1.0
    assert out.loc["M", "high_recall"] == 1.0 and out.loc["M", "false_positive_rate"] == 0.0


# ---------- privacy / dashboard ----------
def test_student_ids_hidden_unless_authorized():
    scored = pd.DataFrame({"student_id": ["STU0001", "STU0002"], "risk_pred": ["Low", "High"]})
    hidden = inf.with_display_id(scored, authorized=False)["display_id"].tolist()
    shown = inf.with_display_id(scored, authorized=True)["display_id"].tolist()
    assert hidden == ["Student #1", "Student #2"]
    assert shown == ["STU0001", "STU0002"]


def test_dashboard_runs_and_shows_banner():
    pytest.importorskip("streamlit")
    _need_artifacts()
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=90).run()
    assert not at.exception
    assert any(C.BANNER in w.value for w in at.warning)
