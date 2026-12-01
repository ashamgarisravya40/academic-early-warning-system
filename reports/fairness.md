# Fairness audit (synthetic data)

Groups are compared on the TEST split using the final model and cutoff. `gender` and `section` were never used as features, and in the synthetic data they have no causal effect on outcomes, so large gaps would point to chance or a pipeline problem.

| attribute | group | n | actual_high | selection_rate | high_recall | high_precision | false_positive_rate | accuracy |
|---|---|---|---|---|---|---|---|---|
| gender | Female | 75 | 7 | 0.200 | 0.857 | 0.400 | 0.132 | 0.667 |
| gender | Male | 105 | 22 | 0.276 | 0.727 | 0.552 | 0.157 | 0.638 |
| section | A | 40 | 6 | 0.200 | 0.500 | 0.375 | 0.147 | 0.575 |
| section | B | 44 | 7 | 0.386 | 1.000 | 0.412 | 0.270 | 0.614 |
| section | C | 48 | 9 | 0.208 | 0.778 | 0.700 | 0.077 | 0.688 |
| section | D | 48 | 7 | 0.188 | 0.714 | 0.556 | 0.098 | 0.708 |

## Gaps (largest minus smallest across groups)

- gender / selection_rate: 0.076
- gender / high_recall: 0.130
- gender / false_positive_rate: 0.024
- section / selection_rate: 0.199
- section / high_recall: 0.500
- section / false_positive_rate: 0.193

## How to read this cautiously

- Some groups contain very few High-risk students, so recall and precision can swing widely from a single student. Treat differences as indicative only.
- Equal rates on synthetic data do not guarantee fairness on real data. A real deployment would need a larger audit, additional protected attributes, and review by an ethics committee.
- The audit uses a single test split and no significance testing.
