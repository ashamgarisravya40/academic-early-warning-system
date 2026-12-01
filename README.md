# AI-Powered Academic Performance and Early-Warning System

BCA capstone project, ICFAI Tech, Hyderabad.

A decision-support tool that classifies students as **Low / Medium / High** academic risk from early
indicators (attendance, two internal tests, assignments, quizzes, previous-semester percentage), explains the
result, and shows it in a Streamlit dashboard for **faculty review**.

> **All data in this repository is SYNTHETIC.** No real student is involved. Results show that the pipeline
> works; they do not show how accurate the system would be on real students.

## Quick start (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
python run_all.py --fresh      # rebuilds every output in about 10-60 seconds
pytest
streamlit run app/streamlit_app.py
```

Needs Python 3.12 with pandas, numpy, scikit-learn, matplotlib, streamlit and pytest. SHAP is not used.

## What `run_all.py` does

| Stage | Module | Output |
|---|---|---|
| 1 Clean | `src/preprocess.py` | `data/processed/clean.csv`, `reports/data_quality.md` |
| 2 EDA | `src/eda.py` | 7 figures in `reports/figures/` |
| 3 Train | `src/train.py` | stratified 70/15/15 split, 4 tuned models, `reports/model_comparison.csv` |
| 4 Evaluate | `src/evaluate.py` | best model on validation, High-risk cutoff, one test evaluation, `reports/results_summary.md`, `models/final_model.joblib` |
| 5 Explain | `src/explain.py` | permutation importance, fairness audit (`reports/fairness.md`) |
| 6 Docs | `src/make_docs.py` | `docs/RESULTS.md`, `docs/report_sections.md`, `docs/seminar_outline.md` |
| 7 Verify | `src/verify.py` | `VERIFY.md` (PASS / REVIEW / FAIL checks) |

## Design decisions

- **No circular label.** Hidden traits drive both the indicators and a later outcome (`end_sem_pct`).
  `risk_label` comes only from that outcome (High < 40, Medium 40-59, Low >= 60). The outcome is never a feature.
- **No leakage.** Imputation and scaling live inside a scikit-learn Pipeline fitted on training data only.
  The test split is used once, to evaluate the final model.
- **Features:** six indicators plus `internal_trend` (Internal 2 minus Internal 1).
  `gender` and `section` are used only in the fairness audit.
- **Early-warning cutoff:** predict High if P(High) >= cutoff, chosen on validation data to reach High recall >= 0.75.
- **Human in the loop:** the dashboard shows a permanent banner, hides student IDs unless "Authorized view" is ticked,
  and offers only neutral prompts to the faculty reviewer.

## Structure

```
app/streamlit_app.py     dashboard
src/                     pipeline modules (common, preprocess, eda, train, evaluate, explain, inference, ...)
tests/test_pipeline.py   pytest suite
data/raw/                synthetic CSV (regenerate with python src/generate_synthetic_data.py)
run_all.py               one-command pipeline
```

## Limitations

Synthetic data; small validation and test sets; the explanation method is an approximation; the fairness audit covers
only gender and section on a single split. Do not use on real students without consent, institutional approval and
re-validation.
