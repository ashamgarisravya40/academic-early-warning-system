# Results summary (synthetic data)

Split sizes: train 840, validation 180, test 180 (stratified 70/15/15).

## Model comparison (train CV + validation)

| model | cv_f1_macro_mean | cv_f1_macro_std | val_accuracy | val_f1_macro | val_high_recall | val_high_precision |
|---|---|---|---|---|---|---|
| logistic_regression | 0.661 | 0.017 | 0.700 | 0.686 | 0.793 | 0.511 |
| decision_tree | 0.637 | 0.026 | 0.594 | 0.577 | 0.655 | 0.373 |
| random_forest | 0.691 | 0.022 | 0.678 | 0.649 | 0.552 | 0.485 |
| svm_rbf | 0.658 | 0.022 | 0.694 | 0.676 | 0.690 | 0.513 |

Selected model (best validation macro-F1): **logistic_regression**.

## High-risk cutoff (chosen on validation data only)

- Rule: predict High if P(High) >= cutoff, otherwise the likelier of Low/Medium.
- Mode: `recall_target` (target High recall 0.75).
- Cutoff: **0.50**; validation High recall 0.759, precision 0.564.

## Test-set results (evaluated once)

| decision rule | accuracy | macro_f1 | high_recall | high_precision |
|---|---|---|---|---|
| Default (argmax) | 0.628 | 0.620 | 0.759 | 0.449 |
| Tuned High-risk cutoff 0.50 | 0.650 | 0.645 | 0.759 | 0.500 |

Per-class results with the tuned cutoff:

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| Low | 0.773 | 0.718 | 0.745 | 71 |
| Medium | 0.629 | 0.550 | 0.587 | 80 |
| High | 0.500 | 0.759 | 0.603 | 29 |

## Caveats

- The data is synthetic: these numbers show the pipeline works, not real-world accuracy.
- The test set has only 29 High-risk students, so High-risk metrics are noisy.
- The cutoff was tuned on a small validation set and may not transfer exactly.
