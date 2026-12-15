"""
EXAMPLE ONLY, not one of the project's methods. A minimal chi-square scorer that
shows the exact prediction file format Evaluation.py expects (John's Baselines.py
is the real chi-square method). Running it writes
results/predictions/chi2_dev_reference.csv; delete that file before the final
Evaluation.py run so it does not appear in the results.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from Evaluation import LENGTHS, PRED_DIR, choose_threshold, load_split  # noqa: E402


def chi2_stat(counts):
    N = counts.sum(1, keepdims=True)
    E = N / 37
    return ((counts - E) ** 2 / E).sum(1)


rows = []
for exp in ["standard", "matched_tv"]:
    for L in LENGTHS:
        _, cva, yva, _ = load_split(exp, L, "validation")
        _, cte, yte, mte = load_split(exp, L, "test")
        thr = choose_threshold(yva, chi2_stat(cva))
        s = chi2_stat(cte)
        rows.append(pd.DataFrame(dict(
            method="chi2_dev_reference", experiment=exp, seq_length=L, train_size=0,
            sequence_id=mte.sequence_id, y_true=yte, score=s,
            y_pred=(s >= thr).astype(int), threshold=thr)))
PRED_DIR.mkdir(parents=True, exist_ok=True)
pd.concat(rows).to_csv(PRED_DIR / "chi2_dev_reference.csv", index=False)
print("wrote chi2_dev_reference.csv")
