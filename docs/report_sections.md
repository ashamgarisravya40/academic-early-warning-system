# Report sections (draft, generated from the real run)

> Replace nothing silently: edit the wording to your own style, but keep every number tied to docs/RESULTS.md.
> The data is SYNTHETIC. Say so in the report, in the seminar and during the demo.

## Methodology

**Data.** A synthetic dataset of 1212 raw records was generated with fixed random seed 42. Two hidden
traits per student (ability and effort) drive six observable indicators: attendance, two internal tests,
assignments, quizzes and previous-semester percentage. A later outcome (end-semester percentage) is generated
from the same hidden traits plus noise and an occasional unpredictable shock. The risk label is derived only from
that outcome using documented cut-offs (High below 40, Medium 40 to 59, Low 60 and above). The outcome is never
used as a feature, so the model cannot simply re-learn the labelling rule. Gender and section are random and have
no effect on outcomes; they are used only in the fairness audit.

**Cleaning.** 12 exact duplicate rows were removed (1212 to 1200 rows); 8
attendance values stored as text with a percent sign were converted; 13 out-of-range values were set to
missing; the remaining missing values were imputed with the median inside a scikit-learn Pipeline, fitted on training
data only, which prevents leakage from the validation and test sets.

**Features.** The six indicators plus one derived feature, internal trend (Internal 2 minus Internal 1).

**Split and models.** A stratified 70/15/15 split gave 840 training, 180 validation and 180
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

The selected model was **logistic_regression** with a High-risk cutoff of 0.50. On the held-out test set it reached
accuracy 0.650, macro-F1 0.645, High-risk recall 0.759 and High-risk precision
0.500. With the default decision rule the figures were accuracy 0.628 and High-risk recall
0.759, so the tuned cutoff changed accuracy by +0.022 and High-risk precision by
+0.051. The most important indicators were Internal 2 marks (/30), Previous semester (%), Internal 1 marks (/30). The full tables are in
docs/RESULTS.md.

## Discussion

The test set contains 29 High-risk students; the model flagged about 44 students as High risk
and about 22 of them were truly High risk. In an early-warning setting this trade-off is deliberate: missing a
struggling student is usually more costly than an unnecessary check-in, which is why High-risk recall was prioritised
over precision. Moderate overall accuracy is expected, because the synthetic outcome includes random noise and
unpredictable shocks that no model can foresee. This is a property of the data design, not evidence of model quality
on real students.

On the test split the High-risk recall gap across groups was 0.130 for gender and
0.500 for section (false-positive-rate gaps: 0.024 and 0.193).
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
