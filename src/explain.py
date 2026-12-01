"""Stage 5: explainability (no SHAP) and fairness audit across gender and section."""
from __future__ import annotations

import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import common as C
from .inference import predict_with_cutoff


def permutation_importances(bundle: dict, X_val, y_val) -> pd.DataFrame:
    """Permutation importance (drop in macro-F1) on validation data."""
    res = permutation_importance(
        bundle["pipeline"], X_val, y_val, scoring="f1_macro",
        n_repeats=20, random_state=C.RANDOM_STATE, n_jobs=1,
    )
    out = pd.DataFrame(
        {"feature": X_val.columns, "importance_mean": res.importances_mean, "importance_std": res.importances_std}
    ).sort_values("importance_mean", ascending=False)
    return out.reset_index(drop=True)


def _importance_chart(imp: pd.DataFrame) -> None:
    d = imp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([C.FEATURE_LABELS[f] for f in d["feature"]], d["importance_mean"],
            xerr=d["importance_std"], color="#4a78a8")
    ax.set_xlabel("Drop in macro-F1 when the feature is shuffled (validation set)")
    ax.set_title("Permutation importance")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "permutation_importance.png", dpi=130)
    plt.close(fig)


def _native_chart(bundle: dict) -> str | None:
    """Coefficients (linear) or feature_importances_ (trees). Returns a description or None."""
    model = bundle["pipeline"].named_steps["model"]
    feats = [C.FEATURE_LABELS[f] for f in C.MODEL_FEATURES]
    if hasattr(model, "coef_"):
        hi = list(model.classes_).index("High")
        vals, title = model.coef_[hi], "Logistic regression coefficients for High risk (standardised features)"
    elif hasattr(model, "feature_importances_"):
        vals, title = model.feature_importances_, "Impurity-based feature importance"
    else:
        return None
    order = np.argsort(vals)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(np.array(feats)[order], vals[order], color="#6a8f5a")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "model_native_importance.png", dpi=130)
    plt.close(fig)
    return title


def group_metrics(test: pd.DataFrame, pred: np.ndarray, group: str) -> pd.DataFrame:
    """High-risk recall, precision, FPR and selection rate for each group."""
    rows = []
    actual_high = (test[C.TARGET] == "High").to_numpy()
    pred_high = pred == "High"
    for g, idx in test.groupby(group).groups.items():
        m = test.index.get_indexer(idx)
        a, p = actual_high[m], pred_high[m]
        tp, fp = int((a & p).sum()), int((~a & p).sum())
        rows.append(
            {
                "attribute": group, "group": g, "n": len(m), "actual_high": int(a.sum()),
                "selection_rate": p.mean(),
                "high_recall": tp / a.sum() if a.sum() else np.nan,
                "high_precision": tp / (tp + fp) if (tp + fp) else np.nan,
                "false_positive_rate": fp / (~a).sum() if (~a).sum() else np.nan,
                "accuracy": (pred[m] == test.loc[idx, C.TARGET].to_numpy()).mean(),
            }
        )
    return pd.DataFrame(rows)


def write_fairness_report(fair: pd.DataFrame) -> None:
    lines = [
        "# Fairness audit (synthetic data)",
        "",
        "Groups are compared on the TEST split using the final model and cutoff. "
        "`gender` and `section` were never used as features, and in the synthetic data they have no "
        "causal effect on outcomes, so large gaps would point to chance or a pipeline problem.",
        "",
        C.md_table(fair),
        "",
        "## Gaps (largest minus smallest across groups)",
        "",
    ]
    for attr, sub in fair.groupby("attribute"):
        for col in ["selection_rate", "high_recall", "false_positive_rate"]:
            v = sub[col].dropna()
            gap = f"{v.max() - v.min():.3f}" if len(v) > 1 else "n/a"
            lines.append(f"- {attr} / {col}: {gap}")
    lines += [
        "",
        "## How to read this cautiously",
        "",
        "- Some groups contain very few High-risk students, so recall and precision can swing "
        "widely from a single student. Treat differences as indicative only.",
        "- Equal rates on synthetic data do not guarantee fairness on real data. A real deployment "
        "would need a larger audit, additional protected attributes, and review by an ethics committee.",
        "- The audit uses a single test split and no significance testing.",
    ]
    (C.REPORTS_DIR / "fairness.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> pd.DataFrame:
    warnings.filterwarnings("ignore")
    C.ensure_dirs()
    df = C.load_clean()
    bundle = joblib.load(C.FINAL_MODEL)

    val = C.load_split(df, "val")
    imp = permutation_importances(bundle, C.get_X(val), val[C.TARGET])
    imp.to_csv(C.REPORTS_DIR / "permutation_importance.csv", index=False)
    _importance_chart(imp)
    _native_chart(bundle)

    pos = imp["importance_mean"].clip(lower=0)
    weights = (pos / pos.sum()) if pos.sum() > 0 else pd.Series(1 / len(imp), index=imp.index)
    bundle["importance"] = dict(zip(imp["feature"], weights.astype(float)))
    joblib.dump(bundle, C.FINAL_MODEL)

    # Fairness: uses the final, already-chosen model; nothing is tuned on the test split.
    test = C.load_split(df, "test")
    proba = bundle["pipeline"].predict_proba(C.get_X(test))
    pred = predict_with_cutoff(proba, bundle["pipeline"].classes_, bundle["cutoff"])
    fair = pd.concat([group_metrics(test, pred, "gender"), group_metrics(test, pred, "section")],
                     ignore_index=True)
    fair.to_csv(C.REPORTS_DIR / "fairness.csv", index=False)
    write_fairness_report(fair)
    print(f"[explain] top feature: {imp.iloc[0]['feature']} | fairness rows: {len(fair)}")
    return fair


if __name__ == "__main__":
    main()
