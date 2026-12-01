"""Stage 3: stratified split, cross-validated model comparison. The test split is NOT touched here."""
from __future__ import annotations

import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import common as C
from .preprocess import build_preprocessor

RS = C.RANDOM_STATE


def make_split(df: pd.DataFrame) -> pd.DataFrame:
    """Stratified 70/15/15 split. Saves data/processed/split.csv (student_id -> split)."""
    if df["student_id"].duplicated().any():
        raise ValueError("student_id must be unique after cleaning")
    ids, y = df["student_id"], df[C.TARGET]
    train_ids, tmp_ids, _, y_tmp = train_test_split(ids, y, test_size=0.30, stratify=y, random_state=RS)
    val_ids, test_ids = train_test_split(tmp_ids, test_size=0.50, stratify=y_tmp, random_state=RS)
    split = pd.concat(
        [
            pd.DataFrame({"student_id": train_ids, "split": "train"}),
            pd.DataFrame({"student_id": val_ids, "split": "val"}),
            pd.DataFrame({"student_id": test_ids, "split": "test"}),
        ],
        ignore_index=True,
    )
    split.to_csv(C.SPLIT_FILE, index=False)
    return split


def model_specs() -> dict:
    """Model -> (estimator, small hyper-parameter grid). Grids are kept small on purpose."""
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RS),
            {"model__C": [0.1, 1.0, 10.0]},
        ),
        "decision_tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=RS),
            {"model__max_depth": [3, 5, 8], "model__min_samples_leaf": [5, 15]},
        ),
        "random_forest": (
            RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", random_state=RS, n_jobs=1),
            {"model__max_depth": [6, 12], "model__min_samples_leaf": [3, 8]},
        ),
        "svm_rbf": (
            SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=RS),
            {"model__C": [0.5, 1.0, 5.0]},
        ),
    }


def split_xy(df: pd.DataFrame, name: str):
    part = C.load_split(df, name)
    return C.get_X(part), part[C.TARGET]


def main() -> pd.DataFrame:
    warnings.filterwarnings("ignore")
    C.ensure_dirs()
    df = C.load_clean()
    split = make_split(df)
    X_tr, y_tr = split_xy(df, "train")
    X_va, y_va = split_xy(df, "val")
    print(f"[train] split sizes: train={len(X_tr)} val={len(X_va)} test={int((split['split'] == 'test').sum())}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
    rows = []
    for name, (estimator, grid) in model_specs().items():
        t0 = time.time()
        pipe = Pipeline([("prep", build_preprocessor()), ("model", estimator)])
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=1, refit=True)
        gs.fit(X_tr, y_tr)
        best = gs.best_estimator_
        pred = best.predict(X_va)
        i = gs.best_index_
        rows.append(
            {
                "model": name,
                "cv_f1_macro_mean": gs.cv_results_["mean_test_score"][i],
                "cv_f1_macro_std": gs.cv_results_["std_test_score"][i],
                "val_accuracy": accuracy_score(y_va, pred),
                "val_f1_macro": f1_score(y_va, pred, average="macro"),
                "val_high_recall": recall_score(y_va == "High", pred == "High"),
                "val_high_precision": precision_score(y_va == "High", pred == "High", zero_division=0),
                "best_params": str({k.replace("model__", ""): v for k, v in gs.best_params_.items()}),
            }
        )
        joblib.dump(best, C.MODELS_DIR / f"{name}.joblib")
        print(f"[train] {name:<20} cv_f1={rows[-1]['cv_f1_macro_mean']:.3f} "
              f"val_f1={rows[-1]['val_f1_macro']:.3f} ({time.time() - t0:.0f}s)")

    table = pd.DataFrame(rows)
    table.to_csv(C.REPORTS_DIR / "model_comparison.csv", index=False)
    return table


if __name__ == "__main__":
    main()
