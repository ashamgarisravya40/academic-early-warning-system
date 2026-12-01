"""Stage 1: data cleaning and the model preprocessing pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import common as C


def load_raw(path=C.DATA_RAW) -> pd.DataFrame:
    """Read the raw CSV exactly as stored (no cleaning)."""
    return pd.read_csv(path)


def _to_numeric(s: pd.Series) -> tuple[pd.Series, int, int]:
    """Convert a column to float. Returns (series, '%' strings fixed, unparseable values)."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float), 0, 0
    txt = s.astype("string")
    n_pct = int(txt.str.contains("%", na=False).sum())
    num = pd.to_numeric(txt.str.replace("%", "", regex=False).str.strip(), errors="coerce")
    num = num.astype("float64")
    n_bad = int((num.isna() & txt.notna()).sum())
    return num, n_pct, n_bad


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean a raw/uploaded dataframe and return (clean_df, change_report).

    Rules (each one is counted in the report):
      1. drop exact duplicate rows
      2. drop rows whose risk_label is missing (only if that column exists)
      3. convert strings such as "78.5%" to numbers
      4. set out-of-range values to NaN (percentages outside 0-100, marks outside 0-30)
    Missing values are NOT filled here; imputation happens inside the model Pipeline so it
    is fitted on training data only.
    """
    report: dict = {"rows_in": int(len(df))}
    out = df.copy()

    n0 = len(out)
    out = out.drop_duplicates().reset_index(drop=True)
    report["duplicates_removed"] = int(n0 - len(out))

    n0 = len(out)
    if C.TARGET in out.columns:
        out = out[out[C.TARGET].notna()].reset_index(drop=True)
    report["missing_target_removed"] = int(n0 - len(out))

    numeric_cols = [c for c in C.PCT_COLS + C.MARK_COLS + ["end_sem_pct"] if c in out.columns]
    pct_fixed, unparseable = {}, {}
    for col in numeric_cols:
        out[col], n_pct, n_bad = _to_numeric(out[col])
        pct_fixed[col], unparseable[col] = n_pct, n_bad
    report["percent_strings_converted"] = pct_fixed
    report["unparseable_to_nan"] = unparseable

    out_of_range = {}
    for col in numeric_cols:
        hi = C.MARK_MAX if col in C.MARK_COLS else 100.0
        bad = out[col].notna() & ((out[col] < 0) | (out[col] > hi))
        out_of_range[col] = int(bad.sum())
        out.loc[bad, col] = np.nan
    report["out_of_range_set_to_nan"] = out_of_range

    report["missing_after_cleaning"] = {c: int(out[c].isna().sum()) for c in numeric_cols}
    report["rows_out"] = int(len(out))
    return out, report


def build_preprocessor(features: list[str] | None = None) -> ColumnTransformer:
    """Median imputation + standard scaling over the model features."""
    feats = list(features or C.MODEL_FEATURES)
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return ColumnTransformer([("num", numeric, feats)], remainder="drop")


def write_quality_report(report: dict, path) -> None:
    """Write the data-quality markdown file with the real counts."""
    lines = [
        "# Data quality report",
        "",
        "Dataset: synthetic student records (no real students).",
        "",
        f"- Rows in raw file: **{report['rows_in']}**",
        f"- Exact duplicate rows removed: **{report['duplicates_removed']}**",
        f"- Rows removed for missing target: **{report['missing_target_removed']}**",
        f"- Rows in cleaned file: **{report['rows_out']}**",
        "",
        "## Per-column changes",
        "",
        "| Column | '%' strings converted | Unparseable -> NaN | Out-of-range -> NaN | Missing after cleaning |",
        "|---|---|---|---|---|",
    ]
    for col, miss in report["missing_after_cleaning"].items():
        lines.append(
            f"| {col} | {report['percent_strings_converted'][col]} | "
            f"{report['unparseable_to_nan'][col]} | {report['out_of_range_set_to_nan'][col]} | {miss} |"
        )
    lines += [
        "",
        "Missing values are imputed (median) inside the model Pipeline, fitted on training data only.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> dict:
    C.ensure_dirs()
    raw = load_raw()
    cleaned, report = clean(raw)
    cleaned.to_csv(C.DATA_CLEAN, index=False)
    C.save_json(report, C.REPORTS_DIR / "data_quality.json")
    write_quality_report(report, C.REPORTS_DIR / "data_quality.md")
    print(f"[preprocess] {report['rows_in']} -> {report['rows_out']} rows "
          f"({report['duplicates_removed']} duplicates removed)")
    return report


if __name__ == "__main__":
    main()
