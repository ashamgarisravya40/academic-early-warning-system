"""Stage 4: choose the best model on VALIDATION data, tune the High-risk cutoff on VALIDATION
data, then evaluate on the TEST split exactly once."""
from __future__ import annotations

import datetime as dt
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from . import common as C
from .inference import predict_with_cutoff

TARGET_HIGH_RECALL = 0.75


def choose_cutoff(y_val, proba_val: np.ndarray, classes, target: float = TARGET_HIGH_RECALL) -> dict:
    """Pick the High-risk probability cutoff using VALIDATION data only.

    Rule: among cutoffs with High recall >= target, take the one with the best precision
    (ties -> the higher cutoff). If the target is unreachable, fall back to the best F2 score.
    """
    is_high = np.asarray(y_val) == "High"
    rows = []
    for cutoff in np.round(np.arange(0.05, 0.951, 0.01), 2):
        pred_high = predict_with_cutoff(proba_val, classes, cutoff) == "High"
        rows.append(
            {
                "cutoff": float(cutoff),
                "recall": recall_score(is_high, pred_high, zero_division=0),
                "precision": precision_score(is_high, pred_high, zero_division=0),
                "f2": fbeta_score(is_high, pred_high, beta=2, zero_division=0),
            }
        )
    ok = [r for r in rows if r["recall"] >= target]
    if ok:
        best, mode = max(ok, key=lambda r: (r["precision"], r["cutoff"])), "recall_target"
    else:
        best, mode = max(rows, key=lambda r: (r["f2"], r["cutoff"])), "f2_fallback"
    return {**best, "mode": mode, "target_recall": target}


def _metrics(y_true, y_pred) -> dict:
    is_high_t, is_high_p = np.asarray(y_true) == "High", np.asarray(y_pred) == "High"
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "high_recall": recall_score(is_high_t, is_high_p, zero_division=0),
        "high_precision": precision_score(is_high_t, is_high_p, zero_division=0),
    }


def _per_class(y_true, y_pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=C.DISPLAY_ORDER, zero_division=0
    )
    return {
        c: {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(s[i])}
        for i, c in enumerate(C.DISPLAY_ORDER)
    }


def _confusion_figure(y_true, y_pred, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=C.DISPLAY_ORDER)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), C.DISPLAY_ORDER)
    ax.set_yticks(range(3), C.DISPLAY_ORDER)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "confusion_matrix.png", dpi=130)
    plt.close(fig)


def main() -> dict:
    warnings.filterwarnings("ignore")
    C.ensure_dirs()
    df = C.load_clean()
    comparison = pd.read_csv(C.REPORTS_DIR / "model_comparison.csv")
    best_name = comparison.sort_values(
        ["val_f1_macro", "cv_f1_macro_mean"], ascending=False
    ).iloc[0]["model"]
    pipe = joblib.load(C.MODELS_DIR / f"{best_name}.joblib")
    classes = list(pipe.classes_)

    train, val = C.load_split(df, "train"), C.load_split(df, "val")
    X_va, y_va = C.get_X(val), val[C.TARGET]
    cut = choose_cutoff(y_va, pipe.predict_proba(X_va), classes)

    # ---- the ONLY place the test split is used to score the chosen model ----
    test = C.load_split(df, "test")
    X_te, y_te = C.get_X(test), test[C.TARGET]
    proba_te = pipe.predict_proba(X_te)
    pred_default = pipe.predict(X_te)
    pred_tuned = predict_with_cutoff(proba_te, classes, cut["cutoff"])

    X_tr = C.get_X(train)
    reference = {"mean": X_tr.mean().to_dict(), "std": X_tr.std(ddof=0).to_dict()}
    bundle = {
        "pipeline": pipe,
        "cutoff": cut["cutoff"],
        "features": C.MODEL_FEATURES,
        "classes": classes,
        "model_name": best_name,
        "reference": reference,
        "importance": None,  # filled in by explain.py
        "metadata": {"created": dt.datetime.now().isoformat(timespec="seconds"), "synthetic_data": True},
    }
    joblib.dump(bundle, C.FINAL_MODEL)
    _confusion_figure(y_te, pred_tuned, "Test confusion matrix (tuned cutoff)")

    metrics = {
        "best_model": best_name,
        "cutoff": cut,
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "class_counts_test": y_te.value_counts().to_dict(),
        "test_default": _metrics(y_te, pred_default),
        "test_tuned": _metrics(y_te, pred_tuned),
        "per_class_tuned": _per_class(y_te, pred_tuned),
        "per_class_default": _per_class(y_te, pred_default),
    }
    C.save_json(metrics, C.REPORTS_DIR / "metrics.json")
    write_summary(metrics, comparison)
    t = metrics["test_tuned"]
    print(f"[evaluate] best={best_name} cutoff={cut['cutoff']:.2f} ({cut['mode']}) | "
          f"test acc={t['accuracy']:.3f} macroF1={t['macro_f1']:.3f} "
          f"High recall={t['high_recall']:.3f} precision={t['high_precision']:.3f}")
    return metrics


def write_summary(m: dict, comparison: pd.DataFrame) -> None:
    cut = m["cutoff"]
    comp = comparison.drop(columns=["best_params"]).copy()
    both = pd.DataFrame(
        [
            {"decision rule": "Default (argmax)", **m["test_default"]},
            {"decision rule": f"Tuned High-risk cutoff {cut['cutoff']:.2f}", **m["test_tuned"]},
        ]
    )
    pc = pd.DataFrame(
        [{"class": k, **v} for k, v in m["per_class_tuned"].items()]
    )
    lines = [
        "# Results summary (synthetic data)",
        "",
        f"Split sizes: train {m['n_train']}, validation {m['n_val']}, test {m['n_test']} (stratified 70/15/15).",
        "",
        "## Model comparison (train CV + validation)",
        "",
        C.md_table(comp),
        "",
        f"Selected model (best validation macro-F1): **{m['best_model']}**.",
        "",
        "## High-risk cutoff (chosen on validation data only)",
        "",
        f"- Rule: predict High if P(High) >= cutoff, otherwise the likelier of Low/Medium.",
        f"- Mode: `{cut['mode']}` (target High recall {cut['target_recall']:.2f}).",
        f"- Cutoff: **{cut['cutoff']:.2f}**; validation High recall {cut['recall']:.3f}, precision {cut['precision']:.3f}.",
        "",
        "## Test-set results (evaluated once)",
        "",
        C.md_table(both),
        "",
        "Per-class results with the tuned cutoff:",
        "",
        C.md_table(pc),
        "",
        "## Caveats",
        "",
        "- The data is synthetic: these numbers show the pipeline works, not real-world accuracy.",
        f"- The test set has only {m['class_counts_test'].get('High', 0)} High-risk students, so High-risk "
        "metrics are noisy.",
        "- The cutoff was tuned on a small validation set and may not transfer exactly.",
    ]
    (C.REPORTS_DIR / "results_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
