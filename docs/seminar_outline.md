# Seminar outline (10 slides) and demo script

All numbers come from docs/RESULTS.md. Say "synthetic data" on slides 3, 7 and 10 and during the demo.

1. **Title.** AI-Powered Academic Performance and Early-Warning System. Name, guide, date.
   *Notes:* one sentence on the goal: help faculty notice struggling students earlier.
2. **Problem and motivation.** Late detection of at-risk students; what information is already available early.
   *Notes:* attendance, internals, assignments, quizzes, previous results.
3. **Data (synthetic).** Why synthetic; how the hidden-trait design avoids a circular label; the six indicators.
   *Notes:* 1212 raw rows, 12 duplicates, 8 text percentages, 13 invalid values, deliberately injected.
4. **Pipeline.** Clean, split 70/15/15, Pipeline with imputation and scaling, four models, cutoff, explain, dashboard.
   *Notes:* show the diagram; stress "fit on training only".
5. **Models compared.** Table of the four models (CV and validation macro-F1).
   *Notes:* selected logistic_regression; the choice was made on validation, not test.
6. **Risk cutoff.** Why recall matters for early warning; chosen cutoff 0.50.
   *Notes:* recall versus precision trade-off; target High recall 0.75.
7. **Results.** Test accuracy 0.650, macro-F1 0.645, High recall 0.759, precision 0.500. Confusion matrix.
   *Notes:* synthetic data: shows the pipeline works, not real-world accuracy; 29 High-risk students in test.
8. **Explainability and fairness.** Top indicators: Internal 2 marks (/30), Previous semester (%), Internal 1 marks (/30). Group comparison by gender and section.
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
