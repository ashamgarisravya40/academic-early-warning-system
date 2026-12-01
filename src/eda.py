"""Stage 2: exploratory data analysis figures (saved to reports/figures)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import common as C

COLORS = {"Low": "#4c9f70", "Medium": "#e0a030", "High": "#c8503c"}


def _save(fig, name: str) -> None:
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, dpi=130)
    plt.close(fig)


def class_balance(df: pd.DataFrame) -> None:
    counts = df[C.TARGET].value_counts().reindex(C.DISPLAY_ORDER)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(counts.index, counts.values, color=[COLORS[c] for c in counts.index])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v} ({v / counts.sum():.0%})", ha="center", va="bottom")
    ax.set_title("Class balance (synthetic data)")
    ax.set_ylabel("Students")
    _save(fig, "class_balance.png")


def feature_histograms(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, col in zip(axes.ravel(), C.RAW_FEATURES):
        ax.hist(df[col].dropna(), bins=25, color="#4a78a8", edgecolor="white")
        ax.set_title(C.FEATURE_LABELS[col])
    fig.suptitle("Feature distributions")
    _save(fig, "feature_histograms.png")


def boxplots_by_risk(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, col in zip(axes.ravel(), C.RAW_FEATURES):
        data = [df.loc[df[C.TARGET] == k, col].dropna() for k in C.DISPLAY_ORDER]
        bp = ax.boxplot(data, tick_labels=C.DISPLAY_ORDER, patch_artist=True)
        for patch, k in zip(bp["boxes"], C.DISPLAY_ORDER):
            patch.set_facecolor(COLORS[k])
        ax.set_title(C.FEATURE_LABELS[col])
    fig.suptitle("Indicators by risk level")
    _save(fig, "boxplots_by_risk.png")


def correlation_heatmap(df: pd.DataFrame) -> None:
    cols = C.RAW_FEATURES
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), [C.FEATURE_LABELS[c] for c in cols], rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), [C.FEATURE_LABELS[c] for c in cols])
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    ax.set_title("Correlation of indicators")
    _save(fig, "correlation_heatmap.png")


def missing_values(df: pd.DataFrame) -> None:
    miss = df[C.RAW_FEATURES].isna().sum()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh([C.FEATURE_LABELS[c] for c in miss.index], miss.values, color="#a85a5a")
    ax.set_title("Missing values after cleaning (imputed inside the Pipeline)")
    ax.set_xlabel("Rows")
    _save(fig, "missing_values.png")


def risk_by_group(df: pd.DataFrame, group: str) -> None:
    share = pd.crosstab(df[group], df[C.TARGET], normalize="index").reindex(columns=C.DISPLAY_ORDER)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    bottom = np.zeros(len(share))
    for k in C.DISPLAY_ORDER:
        ax.bar(share.index.astype(str), share[k].values, bottom=bottom, label=k, color=COLORS[k])
        bottom += share[k].values
    ax.set_ylabel("Share of students")
    ax.set_title(f"Risk share by {group}")
    ax.legend()
    _save(fig, f"risk_by_{group}.png")


def main() -> None:
    C.ensure_dirs()
    df = C.load_clean()
    class_balance(df)
    feature_histograms(df)
    boxplots_by_risk(df)
    correlation_heatmap(df)
    missing_values(df)
    risk_by_group(df, "gender")
    risk_by_group(df, "section")
    print(f"[eda] saved {len(list(C.FIG_DIR.glob('*.png')))} figures to {C.FIG_DIR}")


if __name__ == "__main__":
    main()
