"""Streamlit dashboard for the AI-Powered Academic Early-Warning System.

Run from the repository root:   streamlit run app/streamlit_app.py
Decision support only: a human must review every flag. All data is synthetic.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src import common as C
from src import inference as inf

PAGES = ["Overview", "Student table", "Student detail", "Model & Fairness"]
HIDDEN_COLUMNS = ["gender", "section", "end_sem_pct", "risk_label"]  # never shown in tables


@st.cache_resource
def get_bundle():
    """Load the trained model bundle once."""
    return inf.load_bundle()


def load_data(source: str):
    """Return the cleaned dataframe for the chosen data source, or None (with a message)."""
    if source == "Sample data (synthetic)":
        if not C.DATA_CLEAN.exists():
            st.error("Sample data not found. Run `python run_all.py` first.")
            return None
        return pd.read_csv(C.DATA_CLEAN)

    file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])
    if file is None:
        st.info("Upload a CSV with the six indicator columns, or switch to the sample data.")
        return None
    try:
        raw = pd.read_csv(file)
    except Exception as exc:  # unreadable or not a CSV
        st.error(f"Could not read that file as a CSV: {exc}")
        return None
    try:
        cleaned, report = inf.prepare_input(raw)
    except ValueError as exc:
        st.error(str(exc))
        st.caption("Required columns: " + ", ".join(C.RAW_FEATURES))
        return None
    st.sidebar.success(
        f"Loaded {report['rows_out']} rows "
        f"({report['duplicates_removed']} duplicates removed, "
        f"{sum(report['out_of_range_set_to_nan'].values())} out-of-range values blanked)."
    )
    if cleaned.empty:
        st.error("The file has no usable rows.")
        return None
    return cleaned


def visible_columns(scored: pd.DataFrame, authorized: bool) -> list[str]:
    cols = ["display_id", "risk_pred", "p_High", "p_Medium", "p_Low"] + C.RAW_FEATURES
    return [c for c in cols if c in scored.columns]


def page_overview(scored: pd.DataFrame) -> None:
    st.subheader("Overview")
    counts = scored["risk_pred"].value_counts().reindex(C.DISPLAY_ORDER).fillna(0).astype(int)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", len(scored))
    c2.metric("High risk", int(counts["High"]))
    c3.metric("Medium risk", int(counts["Medium"]))
    c4.metric("Low risk", int(counts["Low"]))
    st.bar_chart(counts.rename("Students"))
    st.markdown("**Average indicators by predicted risk level**")
    avg = scored.groupby("risk_pred")[C.RAW_FEATURES].mean().reindex(C.DISPLAY_ORDER).round(1)
    st.dataframe(avg.rename(columns=C.FEATURE_LABELS))
    st.caption("Predicted levels are decision-support flags, not verdicts about any student.")


def page_table(scored: pd.DataFrame, authorized: bool) -> None:
    st.subheader("Student table")
    levels = st.multiselect("Show risk levels", C.DISPLAY_ORDER, default=C.DISPLAY_ORDER)
    view = scored[scored["risk_pred"].isin(levels)].sort_values("p_High", ascending=False)
    table = view[visible_columns(view, authorized)]
    st.dataframe(table)
    st.download_button(
        "Download this table as CSV",
        table.to_csv(index=False).encode("utf-8"),
        file_name="risk_table.csv",
        mime="text/csv",
    )


def page_detail(scored: pd.DataFrame, bundle: dict) -> None:
    st.subheader("Student detail")
    options = scored.sort_values("p_High", ascending=False)["display_id"].tolist()
    choice = st.selectbox("Choose a student (sorted by High-risk probability)", options)
    row = scored[scored["display_id"] == choice].iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted risk", str(row["risk_pred"]))
    c2.metric("P(High)", f"{row['p_High']:.0%}")
    c3.metric("Model cutoff for High", f"{bundle['cutoff']:.2f}")

    st.markdown("**Class probabilities**")
    st.bar_chart(pd.DataFrame({"Probability": [row["p_Low"], row["p_Medium"], row["p_High"]]},
                              index=C.DISPLAY_ORDER))

    st.markdown("**Indicators vs the class average (all shown as %)**")
    ref = bundle["reference"]["mean"]
    rows = {}
    for f in C.RAW_FEATURES:
        scale = 100.0 / C.MARK_MAX if f in C.MARK_COLS else 1.0
        rows[C.FEATURE_LABELS[f]] = {"Student": row[f] * scale, "Class average": ref[f] * scale}
    st.bar_chart(pd.DataFrame(rows).T)

    st.markdown("**Indicators pulling towards higher risk (approximate)**")
    factors = inf.top_factors(row, bundle)
    if factors:
        for line in factors:
            st.write("- " + line)
    else:
        st.write("No indicator is below the training average.")
    st.caption("Approximation: permutation importance x distance below the training average.")

    st.markdown("**Prompts for the faculty reviewer**")
    for line in inf.neutral_actions(str(row["risk_pred"])):
        st.write("- " + line)
    st.caption("These are prompts for a human, not decisions. Faculty judgement comes first.")


def page_model() -> None:
    st.subheader("Model & Fairness")
    comp = C.REPORTS_DIR / "model_comparison.csv"
    if comp.exists():
        st.markdown("**Model comparison (train CV and validation)**")
        st.dataframe(pd.read_csv(comp).drop(columns=["best_params"], errors="ignore"))
    summary = C.REPORTS_DIR / "results_summary.md"
    if summary.exists():
        with st.expander("Full results summary"):
            st.markdown(summary.read_text(encoding="utf-8"))
    for name, caption in [("confusion_matrix.png", "Test confusion matrix"),
                          ("permutation_importance.png", "Permutation importance")]:
        path = C.FIG_DIR / name
        if path.exists():
            st.image(str(path), caption=caption)
    fair = C.REPORTS_DIR / "fairness.csv"
    if fair.exists():
        st.markdown("**Fairness audit on the test split (synthetic data, small groups)**")
        st.dataframe(pd.read_csv(fair))
    note = C.REPORTS_DIR / "fairness.md"
    if note.exists():
        with st.expander("How to read the fairness audit"):
            st.markdown(note.read_text(encoding="utf-8"))


def main() -> None:
    st.set_page_config(page_title="Academic Early-Warning System", layout="wide")
    st.warning(C.BANNER)  # permanent banner on every page
    st.title("AI-Powered Academic Performance & Early-Warning System")

    page = st.sidebar.radio("Page", PAGES)
    source = st.sidebar.radio("Data source", ["Sample data (synthetic)", "Upload CSV"])
    authorized = st.sidebar.checkbox("Authorized view (show student IDs)", value=False)

    if not C.FINAL_MODEL.exists():
        st.error("No trained model found. Run `python run_all.py` in the project folder first.")
        st.stop()
    bundle = get_bundle()

    if page == "Model & Fairness":
        page_model()
        return

    data = load_data(source)
    if data is None:
        st.stop()
    try:
        scored = inf.with_display_id(inf.score(data, bundle), authorized)
    except Exception as exc:
        st.error(f"Could not score this data: {exc}")
        st.stop()

    if page == "Overview":
        page_overview(scored)
    elif page == "Student table":
        page_table(scored, authorized)
    else:
        page_detail(scored, bundle)


main()
