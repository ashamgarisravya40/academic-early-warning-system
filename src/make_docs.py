"""Stage 8: write docs/RESULTS.md, docs/report_sections.md and docs/seminar_outline.md.

Every number is read from the output files of the real run (metrics.json, data_quality.json,
model_comparison.csv, permutation_importance.csv, fairness.csv). Nothing is typed in by hand.
"""
from __future__ import annotations

import pandas as pd

from . import common as C


def _load():
    return {
        "m": C.load_json(C.REPORTS_DIR / "metrics.json"),
        "q": C.load_json(C.REPORTS_DIR / "data_quality.json"),
        "comp": pd.read_csv(C.REPORTS_DIR / "model_comparison.csv"),
        "imp": pd.read_csv(C.REPORTS_DIR / "permutation_importance.csv"),
        "fair": pd.read_csv(C.REPORTS_DIR / "fairness.csv"),
    }


def _gap(fair: pd.DataFrame, attr: str, col: str) -> float:
    v = fair.loc[fair["attribute"] == attr, col].dropna()
    return float(v.max() - v.min()) if len(v) > 1 else float("nan")


def _facts(d: dict) -> dict:
    """Derive every figure used in the docs once, so all three files agree."""
    m, q, imp, fair = d["m"], d["q"], d["imp"], d["fair"]
    t, df_ = m["test_tuned"], m["test_default"]
    hi = m["per_class_tuned"]["High"]
    tp = round(hi["recall"] * hi["support"])
    flagged = round(tp / hi["precision"]) if hi["precision"] else 0
    return {
        "rows_in": q["rows_in"], "rows_out": q["rows_out"], "dups": q["duplicates_removed"],
        "n_pct": sum(q["percent_strings_converted"].values()),
        "n_oor": sum(q["out_of_range_set_to_nan"].values()),
        "n_miss": sum(v for k, v in q["missing_after_cleaning"].items() if k != "end_sem_pct"),
        "best": m["best_model"], "cut": m["cutoff"]["cutoff"], "cut_mode": m["cutoff"]["mode"],
        "acc": t["accuracy"], "f1": t["macro_f1"], "rec": t["high_recall"], "prec": t["high_precision"],
        "acc0": df_["accuracy"], "f10": df_["macro_f1"], "rec0": df_["high_recall"], "prec0": df_["high_precision"],
        "n_tr": m["n_train"], "n_va": m["n_val"], "n_te": m["n_test"],
        "high_n": hi["support"], "tp": tp, "flagged": flagged,
        "top3": [C.FEATURE_LABELS[f] for f in imp["feature"].head(3)],
        "gap_sec_rec": _gap(fair, "section", "high_recall"),
        "gap_gen_rec": _gap(fair, "gender", "high_recall"),
        "gap_sec_fpr": _gap(fair, "section", "false_positive_rate"),
        "gap_gen_fpr": _gap(fair, "gender", "false_positive_rate"),
    }


def write_results(d: dict, f: dict) -> None:
    comp = d["comp"].drop(columns=["best_params"])
    per = pd.DataFrame([{"class": k, **v} for k, v in d["m"]["per_class_tuned"].items()])
    imp = d["imp"].copy()
    imp["feature"] = imp["feature"].map(C.FEATURE_LABELS)
    text = f"""# RESULTS (auto-generated from the real run; synthetic data)

## Data cleaning
- Raw rows: {f['rows_in']}; duplicates removed: {f['dups']}; cleaned rows: {f['rows_out']}.
- "%" strings converted: {f['n_pct']}; out-of-range values blanked: {f['n_oor']}.
- Missing indicator values left for in-pipeline median imputation: {f['n_miss']}.

## Split
Train {f['n_tr']}, validation {f['n_va']}, test {f['n_te']} (stratified 70/15/15, random_state=42).

## Model comparison
{C.md_table(comp)}

Selected model (best validation macro-F1): **{f['best']}**.

## High-risk cutoff
Chosen on validation data only; mode `{f['cut_mode']}`; cutoff **{f['cut']:.2f}**.

## Test results (evaluated once)
| decision rule | accuracy | macro-F1 | High recall | High precision |
|---|---|---|---|---|
| Default (argmax) | {f['acc0']:.3f} | {f['f10']:.3f} | {f['rec0']:.3f} | {f['prec0']:.3f} |
| Tuned cutoff {f['cut']:.2f} | {f['acc']:.3f} | {f['f1']:.3f} | {f['rec']:.3f} | {f['prec']:.3f} |

Per-class results (tuned cutoff):

{C.md_table(per)}

## Permutation importance (validation)
{C.md_table(imp)}

## Fairness gaps (test split; largest minus smallest group)
- gender: High recall gap {f['gap_gen_rec']:.3f}, false-positive-rate gap {f['gap_gen_fpr']:.3f}
- section: High recall gap {f['gap_sec_rec']:.3f}, false-positive-rate gap {f['gap_sec_fpr']:.3f}

Groups are small (few High-risk students each), so these gaps are indicative only.
"""
    (C.DOCS_DIR / "RESULTS.md").write_text(text, encoding="utf-8")


def write_report_sections(f: dict) -> None:
    text = f"""# Report sections (draft, generated from the real run)

> Replace nothing silently: edit the wording to your own style, but keep every number tied to docs/RESULTS.md.
> The data is SYNTHETIC. Say so in the report, in the seminar and during the demo.

## Methodology

**Data.** A synthetic dataset of {f['rows_in']} raw records was generated with fixed random seed 42. Two hidden
traits per student (ability and effort) drive six observable indicators: attendance, two internal tests,
assignments, quizzes and previous-semester percentage. A later outcome (end-semester percentage) is generated
from the same hidden traits plus noise and an occasional unpredictable shock. The risk label is derived only from
that outcome using documented cut-offs (High below 40, Medium 40 to 59, Low 60 and above). The outcome is never
used as a feature, so the model cannot simply re-learn the labelling rule. Gender and section are random and have
no effect on outcomes; they are used only in the fairness audit.

**Cleaning.** {f['dups']} exact duplicate rows were removed ({f['rows_in']} to {f['rows_out']} rows); {f['n_pct']}
attendance values stored as text with a percent sign were converted; {f['n_oor']} out-of-range values were set to
missing; the remaining missing values were imputed with the median inside a scikit-learn Pipeline, fitted on training
data only, which prevents leakage from the validation and test sets.

**Features.** The six indicators plus one derived feature, internal trend (Internal 2 minus Internal 1).

**Split and models.** A stratified 70/15/15 split gave {f['n_tr']} training, {f['n_va']} validation and {f['n_te']}
test students. Logistic Regression, Decision Tree, Random Forest and an RBF Support Vector Machine were tuned with
small grids using 5-fold stratified cross-validation on the training set, scored by macro-F1, with class weighting
to handle the smaller High-risk class. The model was chosen using validation macro-F1.

**Decision rule.** A student is flagged High risk if the predicted probability of High is at least a cutoff chosen on
the validation set (target: High-risk recall of at least 0.75 with the best precision). Otherwise the likelier of
Low and Medium is reported. The test set was used once, for the final evaluation.

**Explainability and fairness.** Permutation importance on validation data shows which indicators matter most.
Per-student explanations are an approximation: importance multiplied by how far a student is below the training
average. Fairness was audited by comparing High-risk recall, precision, false-positive rate and selection rate across
gender and section on the test set.

## Results

The selected model was **{f['best']}** with a High-risk cutoff of {f['cut']:.2f}. On the held-out test set it reached
accuracy {f['acc']:.3f}, macro-F1 {f['f1']:.3f}, High-risk recall {f['rec']:.3f} and High-risk precision
{f['prec']:.3f}. With the default decision rule the figures were accuracy {f['acc0']:.3f} and High-risk recall
{f['rec0']:.3f}, so the tuned cutoff changed accuracy by {f['acc'] - f['acc0']:+.3f} and High-risk precision by
{f['prec'] - f['prec0']:+.3f}. The most important indicators were {', '.join(f['top3'])}. The full tables are in
docs/RESULTS.md.

## Discussion

The test set contains {f['high_n']} High-risk students; the model flagged about {f['flagged']} students as High risk
and about {f['tp']} of them were truly High risk. In an early-warning setting this trade-off is deliberate: missing a
struggling student is usually more costly than an unnecessary check-in, which is why High-risk recall was prioritised
over precision. Moderate overall accuracy is expected, because the synthetic outcome includes random noise and
unpredictable shocks that no model can foresee. This is a property of the data design, not evidence of model quality
on real students.

On the test split the High-risk recall gap across groups was {f['gap_gen_rec']:.3f} for gender and
{f['gap_sec_rec']:.3f} for section (false-positive-rate gaps: {f['gap_gen_fpr']:.3f} and {f['gap_sec_fpr']:.3f}).
Because each group contains only a handful of High-risk students, a single student can move these figures
substantially, so the gaps are treated as indicative, not conclusive.

## Limitations and ethics

- The data is synthetic. The results show that the pipeline works; they do not show how accurate the system would be
  on real students, and the model must not be deployed on real data without re-validation.
- Small validation and test sets make High-risk metrics and the tuned cutoff noisy.
- The fairness audit covers only gender and section, uses a single split, and has no significance testing.
- The explanation method is an approximation, not an exact attribution of the model's reasoning.
- Privacy: the dashboard hides student IDs unless an authorized view is ticked; a real deployment would need consent,
  access control, data minimisation and institutional approval.
- Human in the loop: the system only produces flags and neutral prompts for faculty. It never makes decisions about a
  student, and every flag needs human review.
- Labels reflect a past outcome (end-semester result), which can encode earlier inequities. Real data would need a
  careful definition of "risk" agreed with faculty.
"""
    (C.DOCS_DIR / "report_sections.md").write_text(text, encoding="utf-8")


def write_seminar(f: dict) -> None:
    text = f"""# Seminar outline (10 slides) and demo script

All numbers come from docs/RESULTS.md. Say "synthetic data" on slides 3, 7 and 10 and during the demo.

1. **Title.** AI-Powered Academic Performance and Early-Warning System. Name, guide, date.
   *Notes:* one sentence on the goal: help faculty notice struggling students earlier.
2. **Problem and motivation.** Late detection of at-risk students; what information is already available early.
   *Notes:* attendance, internals, assignments, quizzes, previous results.
3. **Data (synthetic).** Why synthetic; how the hidden-trait design avoids a circular label; the six indicators.
   *Notes:* {f['rows_in']} raw rows, {f['dups']} duplicates, {f['n_pct']} text percentages, {f['n_oor']} invalid values, deliberately injected.
4. **Pipeline.** Clean, split 70/15/15, Pipeline with imputation and scaling, four models, cutoff, explain, dashboard.
   *Notes:* show the diagram; stress "fit on training only".
5. **Models compared.** Table of the four models (CV and validation macro-F1).
   *Notes:* selected {f['best']}; the choice was made on validation, not test.
6. **Risk cutoff.** Why recall matters for early warning; chosen cutoff {f['cut']:.2f}.
   *Notes:* recall versus precision trade-off; target High recall 0.75.
7. **Results.** Test accuracy {f['acc']:.3f}, macro-F1 {f['f1']:.3f}, High recall {f['rec']:.3f}, precision {f['prec']:.3f}. Confusion matrix.
   *Notes:* synthetic data: shows the pipeline works, not real-world accuracy; {f['high_n']} High-risk students in test.
8. **Explainability and fairness.** Top indicators: {', '.join(f['top3'])}. Group comparison by gender and section.
   *Notes:* gaps are indicative only because groups are small.
9. **Live demo.** See the script below.
10. **Limitations, ethics, future work.** Synthetic data, human in the loop, privacy, validate on real data with consent,
    larger fairness audit, richer features.

## Live demo script (3 minutes)
1. Open the dashboard (`streamlit run app/streamlit_app.py`). Point at the permanent banner.
2. Overview page: counts per risk level.
3. Student table: sort by High-risk probability; filter High only; download the CSV.
4. Student detail: open the top student; explain probabilities, the indicator chart and the top factors; read the
   neutral faculty prompts and stress that a human decides.
5. Tick "Authorized view" to show IDs appear only then.
6. Model & Fairness page: comparison table, confusion matrix, fairness table; mention the small-group caveat.
7. Upload a CSV missing a column to show the friendly error.
"""
    (C.DOCS_DIR / "seminar_outline.md").write_text(text, encoding="utf-8")


def main() -> None:
    C.ensure_dirs()
    d = _load()
    f = _facts(d)
    write_results(d, f)
    write_report_sections(f)
    write_seminar(f)
    print("[docs] wrote docs/RESULTS.md, docs/report_sections.md, docs/seminar_outline.md")


if __name__ == "__main__":
    main()
