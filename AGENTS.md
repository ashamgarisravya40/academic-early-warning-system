# Project: AI-Powered Academic Performance and Early-Warning System
BCA capstone, ICFAI Tech Hyderabad. Windows, VS Code, Python 3.12 in .venv.
Run everything with .\.venv\Scripts\python. NEVER install packages (the network is
unreliable); if something is missing, tell me and use a fallback.

## Data
- Synthetic, labelled as such everywhere. Raw: data/raw/student_academic_synthetic.csv
- Target: risk_label (Low/Medium/High). end_sem_pct is the outcome and is NEVER a feature.
- Features: attendance_pct, internal1_marks (/30), internal2_marks (/30), assignment_pct,
  quiz_pct, prev_sem_pct. Drop student_id. gender and section are for the fairness audit only.
- Raw data has missing values, duplicates, out-of-range values and "78%" strings.

## Environment
- pandas 3.x, numpy 2.x, scikit-learn 1.9, matplotlib, plotly, streamlit, pytest.
- SHAP is NOT installed. Use permutation importance and model coefficients; never import shap.
- Avoid chained assignment and inplace=True.

## Rules
- scikit-learn Pipelines, fit on training data only (no leakage). random_state=42.
- Stratified 70/15/15 split. Test set touched once, at the end.
- Code in src/, charts in reports/figures, models in models/ (joblib).
- Keep GridSearch grids small so each script runs in under 5 minutes.
- Never invent numbers: every figure in a report must come from a real run.
- After each task: run pytest, summarise changes, suggest a git commit message.
- Dashboard must show: "Decision support only. Faculty review required. Synthetic data."