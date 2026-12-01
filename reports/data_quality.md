# Data quality report

Dataset: synthetic student records (no real students).

- Rows in raw file: **1212**
- Exact duplicate rows removed: **12**
- Rows removed for missing target: **0**
- Rows in cleaned file: **1200**

## Per-column changes

| Column | '%' strings converted | Unparseable -> NaN | Out-of-range -> NaN | Missing after cleaning |
|---|---|---|---|---|
| attendance_pct | 8 | 0 | 6 | 42 |
| assignment_pct | 0 | 0 | 0 | 36 |
| quiz_pct | 0 | 0 | 3 | 39 |
| prev_sem_pct | 0 | 0 | 0 | 36 |
| internal1_marks | 0 | 0 | 4 | 4 |
| internal2_marks | 0 | 0 | 0 | 0 |
| end_sem_pct | 0 | 0 | 0 | 0 |

Missing values are imputed (median) inside the model Pipeline, fitted on training data only.
