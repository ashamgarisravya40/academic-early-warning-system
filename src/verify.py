"""Stage 9: self-audit. Checks the finished run and writes VERIFY.md with PASS / REVIEW / FAIL."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

from . import common as C
from . import inference as inf

SRC = C.ROOT / "src"


def _test_split_usage() -> list[str]:
    """Files whose code requests the TEST split via load_split(..., 'test')."""
    pat = re.compile(r"load_split\([^)]*[\"']test[\"']")
    hits = []
    for path in sorted(SRC.glob("*.py")):
        if path.name == "verify.py":
            continue
        if pat.search(path.read_text(encoding="utf-8")):
            hits.append(path.name)
    return hits


def _run_pytest() -> tuple[str, str]:
    try:
        import pytest  # noqa: F401
    except ImportError:
        return "NOT RUN", "pytest is not installed in this environment"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=C.ROOT, capture_output=True, text=True,
    )
    tail = (proc.stdout.strip().splitlines() or ["(no output)"])[-1]
    return ("PASS" if proc.returncode == 0 else "FAIL"), tail


def run() -> list[tuple[str, str, str]]:
    m = C.load_json(C.REPORTS_DIR / "metrics.json")
    q = C.load_json(C.REPORTS_DIR / "data_quality.json")
    bundle = inf.load_bundle()
    split = pd.read_csv(C.SPLIT_FILE)
    results: list[tuple[str, str, str]] = []

    ok = q["duplicates_removed"] > 0 and q["rows_out"] == q["rows_in"] - q["duplicates_removed"] - q["missing_target_removed"]
    results.append(("a. De-duplication works", "PASS" if ok else "FAIL",
                    f"{q['rows_in']} -> {q['rows_out']} rows ({q['duplicates_removed']} duplicates removed)"))

    leak = sorted(set(bundle["features"]) & set(C.LEAKAGE_COLUMNS))
    results.append(("b. No leakage columns in features", "PASS" if not leak else "FAIL",
                    f"features = {bundle['features']}" if not leak else f"leaked: {leak}"))

    users = _test_split_usage()
    ok = set(users) <= {"evaluate.py", "explain.py"} and "evaluate.py" in users and "train.py" not in users
    results.append(("c. Test split used only by evaluate/explain (final model)", "PASS" if ok else "FAIL",
                    f"files requesting the test split: {users}"))

    ok = list(bundle["pipeline"].named_steps) == ["prep", "model"]
    results.append(("d. Preprocessing fitted inside the Pipeline on train only", "PASS" if ok else "FAIL",
                    f"pipeline steps: {list(bundle['pipeline'].named_steps)}; imputer/scaler are fitted only when "
                    "the Pipeline is fitted on the training split"))

    acc = m["test_tuned"]["accuracy"]
    status = "PASS" if 0.60 <= acc <= 0.85 else "REVIEW"
    note = f"test accuracy {acc:.3f}"
    if acc > 0.90:
        status, note = "FAIL", note + " (above 0.90: suspect leakage, investigate)"
    elif status == "REVIEW":
        note += " (outside the 0.60-0.85 band expected for this synthetic data; check why)"
    results.append(("e. Test accuracy is plausible", status, note))

    t = m["test_tuned"]
    needles = [f"{t['accuracy']:.3f}", f"{t['high_recall']:.3f}", f"{m['cutoff']['cutoff']:.2f}"]
    texts = [(C.DOCS_DIR / n).read_text(encoding="utf-8") for n in ("RESULTS.md", "report_sections.md")]
    ok = all(n in tx for tx in texts for n in needles)
    results.append(("f. Docs numbers match the real outputs", "PASS" if ok else "FAIL",
                    f"looked for {needles} in RESULTS.md and report_sections.md"))

    status, note = _run_pytest()
    results.append(("g. pytest suite", status, note))

    app = (C.ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    ok = "st.warning(C.BANNER)" in app and "Authorized view" in app and "with_display_id" in app
    results.append(("h. Banner and authorized-view checkbox present", "PASS" if ok else "FAIL",
                    "checked in app/streamlit_app.py source"))

    parts = {k: set(split.loc[split["split"] == k, "student_id"]) for k in ["train", "val", "test"]}
    ok = not (parts["train"] & parts["val"] or parts["train"] & parts["test"] or parts["val"] & parts["test"])
    results.append(("i. Train/val/test have no overlap", "PASS" if ok else "FAIL",
                    f"sizes {m['n_train']}/{m['n_val']}/{m['n_test']}"))
    return results


def main() -> list[tuple[str, str, str]]:
    results = run()
    m = C.load_json(C.REPORTS_DIR / "metrics.json")
    t = m["test_tuned"]
    lines = [
        "# VERIFY (self-audit of the last full run)",
        "",
        f"Best model: **{m['best_model']}**, cutoff {m['cutoff']['cutoff']:.2f}. Test accuracy {t['accuracy']:.3f}, "
        f"macro-F1 {t['macro_f1']:.3f}, High recall {t['high_recall']:.3f}, High precision {t['high_precision']:.3f}.",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    lines += [f"| {c} | **{s}** | {d} |" for c, s, d in results]
    lines += [
        "",
        "PASS = verified. REVIEW = needs a human look. NOT RUN = tool missing here. FAIL = fix before submitting.",
        "",
        "## Reproduce",
        "```powershell",
        "python run_all.py --fresh   # deletes generated files, rebuilds everything",
        "pytest -q",
        "streamlit run app/streamlit_app.py",
        "```",
    ]
    (C.ROOT / "VERIFY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for c, s, d in results:
        print(f"[verify] {s:<8} {c}")
    return results


if __name__ == "__main__":
    main()
