# RESULTS (auto-generated from the real run; synthetic data)

## Data cleaning
- Raw rows: 1212; duplicates removed: 12; cleaned rows: 1200.
- "%" strings converted: 8; out-of-range values blanked: 13.
- Missing indicator values left for in-pipeline median imputation: 157.

## Split
Train 840, validation 180, test 180 (stratified 70/15/15, random_state=42).

## Model comparison
| model | cv_f1_macro_mean | cv_f1_macro_std | val_accuracy | val_f1_macro | val_high_recall | val_high_precision |
|---|---|---|---|---|---|---|
| logistic_regression | 0.661 | 0.017 | 0.700 | 0.686 | 0.793 | 0.511 |
| decision_tree | 0.637 | 0.026 | 0.594 | 0.577 | 0.655 | 0.373 |
| random_forest | 0.691 | 0.022 | 0.678 | 0.649 | 0.552 | 0.485 |
| svm_rbf | 0.658 | 0.022 | 0.694 | 0.676 | 0.690 | 0.513 |

Selected model (best validation macro-F1): **logistic_regression**.

## High-risk cutoff
Chosen on validation data only; mode `recall_target`; cutoff **0.50**.

## Test results (evaluated once)
| decision rule | accuracy | macro-F1 | High recall | High precision |
|---|---|---|---|---|
| Default (argmax) | 0.628 | 0.620 | 0.759 | 0.449 |
| Tuned cutoff 0.50 | 0.650 | 0.645 | 0.759 | 0.500 |

Per-class results (tuned cutoff):

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| Low | 0.773 | 0.718 | 0.745 | 71 |
| Medium | 0.629 | 0.550 | 0.587 | 80 |
| High | 0.500 | 0.759 | 0.603 | 29 |

## Permutation importance (validation)
| feature | importance_mean | importance_std |
|---|---|---|
| Internal 2 marks (/30) | 0.241 | 0.022 |
| Previous semester (%) | 0.112 | 0.029 |
| Internal 1 marks (/30) | 0.108 | 0.026 |
| Internal trend (Int2 - Int1) | 0.103 | 0.019 |
| Quizzes (%) | 0.025 | 0.030 |
| Attendance (%) | 0.009 | 0.022 |
| Assignments (%) | -0.013 | 0.018 |

## Fairness gaps (test split; largest minus smallest group)
- gender: High recall gap 0.130, false-positive-rate gap 0.024
- section: High recall gap 0.500, false-positive-rate gap 0.193

Groups are small (few High-risk students each), so these gaps are indicative only.
