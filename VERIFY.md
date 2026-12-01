# VERIFY (self-audit of the last full run)

Best model: **logistic_regression**, cutoff 0.50. Test accuracy 0.650, macro-F1 0.645, High recall 0.759, High precision 0.500.

| Check | Result | Detail |
|---|---|---|
| a. De-duplication works | **PASS** | 1212 -> 1200 rows (12 duplicates removed) |
| b. No leakage columns in features | **PASS** | features = ['attendance_pct', 'internal1_marks', 'internal2_marks', 'assignment_pct', 'quiz_pct', 'prev_sem_pct', 'internal_trend'] |
| c. Test split used only by evaluate/explain (final model) | **PASS** | files requesting the test split: ['evaluate.py', 'explain.py'] |
| d. Preprocessing fitted inside the Pipeline on train only | **PASS** | pipeline steps: ['prep', 'model']; imputer/scaler are fitted only when the Pipeline is fitted on the training split |
| e. Test accuracy is plausible | **PASS** | test accuracy 0.650 |
| f. Docs numbers match the real outputs | **PASS** | looked for ['0.650', '0.759', '0.50'] in RESULTS.md and report_sections.md |
| g. pytest suite | **PASS** | ...............                                                          [100%] |
| h. Banner and authorized-view checkbox present | **PASS** | checked in app/streamlit_app.py source |
| i. Train/val/test have no overlap | **PASS** | sizes 840/180/180 |

PASS = verified. REVIEW = needs a human look. NOT RUN = tool missing here. FAIL = fix before submitting.

## Reproduce
```powershell
python run_all.py --fresh   # deletes generated files, rebuilds everything
pytest -q
streamlit run app/streamlit_app.py
```
