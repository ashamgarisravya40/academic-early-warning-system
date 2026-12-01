"""
Synthetic student-academic dataset generator
Project : AI-Powered Academic Performance and Early-Warning System
Author  : A. Sravya

IMPORTANT - DISCLOSURE
This data is ARTIFICIAL. It contains no real students. It must be described as
synthetic in the report, seminar and dashboard. Results obtained on it show that the
pipeline works; they do NOT show how accurate the system would be on real students.

DESIGN (why the label is not circular)
1. Two hidden traits per student: `ability` and `effort` (never saved to the CSV).
2. The observable indicators (attendance, internals, assignments, quizzes,
   previous-semester %) are noisy functions of those hidden traits.
3. The future outcome `end_sem_pct` is generated from the hidden traits plus noise
   and an unpredictable "life event" shock for ~5% of students.
4. `risk_label` is derived ONLY from `end_sem_pct` using documented cut-offs:
       High   : end_sem_pct < 40
       Medium : 40 <= end_sem_pct < 60
       Low    : end_sem_pct >= 60
   `end_sem_pct` is an outcome, NOT a model feature (it is not known at prediction time).
5. `gender` and `section` have NO causal effect on outcomes, so a fairness audit
   should find roughly equal behaviour across them.
6. Deliberate data-quality problems are injected so that preprocessing has work to do:
   missing values, duplicate rows, out-of-range values, and "78%" style strings.

Usage:
    python generate_synthetic_data.py --n 1200 --seed 42 --out data/raw/student_academic_synthetic.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(n: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Hidden traits (correlated 0.3)
    ability = rng.normal(0, 1, n)
    effort = 0.3 * ability + np.sqrt(1 - 0.3**2) * rng.normal(0, 1, n)

    def clip(x, lo, hi):
        return np.clip(x, lo, hi)

    prev_sem = clip(62 + 11 * ability + 4 * effort + rng.normal(0, 6, n), 25, 98)
    attendance = clip(76 + 9 * effort + 3 * ability + rng.normal(0, 8, n), 30, 100)
    internal1_pct = clip(56 + 10 * ability + 6 * effort + rng.normal(0, 9, n), 5, 100)
    # Second internal: some drift driven by effort (captures improving/declining trend)
    internal2_pct = clip(internal1_pct + 3 * effort + rng.normal(0, 7, n), 5, 100)
    assignment = clip(72 + 9 * effort + 4 * ability + rng.normal(0, 11, n), 10, 100)
    quiz = clip(62 + 9 * ability + 5 * effort + rng.normal(0, 11, n), 5, 100)

    # Outcome: not a feature
    shock = np.where(rng.random(n) < 0.05, rng.normal(-12, 4, n), 0.0)
    end_sem = clip(
        57 + 10 * ability + 7 * effort + shock + rng.normal(0, 8, n), 0, 100
    )

    risk = np.where(end_sem < 40, "High", np.where(end_sem < 60, "Medium", "Low"))

    df = pd.DataFrame(
        {
            "student_id": [f"STU{str(i + 1).zfill(4)}" for i in range(n)],
            "gender": rng.choice(["Female", "Male"], n, p=[0.48, 0.52]),
            "section": rng.choice(["A", "B", "C", "D"], n),
            "attendance_pct": attendance.round(1),
            "internal1_marks": (internal1_pct / 100 * 30).round(1),  # out of 30
            "internal2_marks": (internal2_pct / 100 * 30).round(1),  # out of 30
            "assignment_pct": assignment.round(1),
            "quiz_pct": quiz.round(1),
            "prev_sem_pct": prev_sem.round(1),
            "end_sem_pct": end_sem.round(1),  # OUTCOME - exclude from features
            "risk_label": risk,  # TARGET
        }
    )

    # ---- inject realistic data-quality problems ----
    df = _inject_noise(df, rng)
    return df


def _inject_noise(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    n = len(df)
    df = df.copy()

    # 1) Missing values (~3% in a few indicator columns)
    for col in ["attendance_pct", "assignment_pct", "quiz_pct", "prev_sem_pct"]:
        idx = rng.choice(n, size=int(0.03 * n), replace=False)
        df.loc[idx, col] = np.nan

    # 2) Out-of-range / invalid values (a handful)
    df.loc[rng.choice(n, 6, replace=False), "attendance_pct"] = rng.choice([105.0, 112.0, 130.0], 6)
    df.loc[rng.choice(n, 4, replace=False), "internal1_marks"] = rng.choice([-1.0, 35.0], 4)
    df.loc[rng.choice(n, 3, replace=False), "quiz_pct"] = -5.0

    # 3) Inconsistent format: attendance stored as "78%" strings in ~0.8% of rows
    df["attendance_pct"] = df["attendance_pct"].astype("object")
    idx = rng.choice(n, size=int(0.008 * n), replace=False)
    for i in idx:
        v = df.at[i, "attendance_pct"]
        if pd.notna(v):
            df.at[i, "attendance_pct"] = f"{v}%"

    # 4) Duplicate rows (12 exact duplicates)
    dup = df.sample(12, random_state=1)
    df = pd.concat([df, dup], ignore_index=True)

    # shuffle so duplicates are not all at the bottom
    return df.sample(frac=1, random_state=7).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/raw/student_academic_synthetic.csv")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = generate(args.n, args.seed)
    data.to_csv(out, index=False)
    print(f"Saved {len(data)} rows to {out}")
    print(data["risk_label"].value_counts(normalize=True).round(3))
