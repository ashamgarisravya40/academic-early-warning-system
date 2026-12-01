"""Run the whole pipeline: data -> preprocess -> EDA -> train -> evaluate -> explain -> docs -> verify.

Usage (from the repository root, with the virtual environment active):
    python run_all.py            # run all stages
    python run_all.py --fresh    # delete generated files first, then run all stages
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time

from src import common as C
from src import eda, evaluate, explain, make_docs, preprocess, train, verify
from src.generate_synthetic_data import generate


def ensure_raw_data() -> None:
    """Create the synthetic CSV if it is missing (deterministic, seed 42)."""
    if C.DATA_RAW.exists():
        return
    C.DATA_RAW.parent.mkdir(parents=True, exist_ok=True)
    generate(n=1200, seed=42).to_csv(C.DATA_RAW, index=False)
    print(f"[data] generated {C.DATA_RAW}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true", help="delete generated outputs first")
    args = parser.parse_args()

    if args.fresh:
        for folder in [C.DATA_CLEAN.parent, C.MODELS_DIR, C.REPORTS_DIR]:
            shutil.rmtree(folder, ignore_errors=True)
        print("[fresh] removed data/processed, models and reports")

    C.ensure_dirs()
    ensure_raw_data()
    stages = [
        ("preprocess", preprocess.main),
        ("eda", eda.main),
        ("train", train.main),
        ("evaluate", evaluate.main),
        ("explain", explain.main),
        ("docs", make_docs.main),
    ]
    t_all = time.time()
    for name, fn in stages:
        t0 = time.time()
        fn()
        print(f"--- {name} done in {time.time() - t0:.1f}s\n")

    results = verify.main()
    failed = [c for c, s, _ in results if s == "FAIL"]
    print(f"\nTotal time {time.time() - t_all:.0f}s. Verification: "
          f"{'ALL CHECKS OK' if not failed else 'FAILED: ' + '; '.join(failed)}")
    print("Next: streamlit run app/streamlit_app.py")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
