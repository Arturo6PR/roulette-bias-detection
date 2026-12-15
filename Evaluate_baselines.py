import csv
from pathlib import Path

import numpy as np

from Dirichlet_bayes import log_bayes_factors


DATA_PATH = Path("output/data/roulette_dataset.npz")
PREDICTION_PATH = Path("results/predictions/statistical_baselines.csv")
THRESHOLD_PATH = Path("output/data/baseline_validation_thresholds.csv")

K = 37
ALPHA = 10.0
TARGET_FALSE_POSITIVE_RATE = 0.05
SEQUENCE_LENGTHS = (50, 100, 500, 1000, 5000)
EXPERIMENTS = ("standard", "matched_tv")
METHODS = ("chi_square", "dirichlet_bayes")
PREDICTION_FIELDS = (
    "method",
    "experiment",
    "seq_length",
    "train_size",
    "sequence_id",
    "y_true",
    "score",
    "y_pred",
    "threshold",
)


def chi_square_statistics(count_matrix):
    """Calculate one uniform-null Pearson statistic per count row."""
    count_matrix = np.asarray(count_matrix, dtype=float)
    if count_matrix.ndim != 2 or count_matrix.shape[1] != K:
        raise ValueError(f"count_matrix must have shape (n, {K})")
    totals = count_matrix.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("each count row must have a positive total")
    expected = totals / K
    return np.sum((count_matrix - expected) ** 2 / expected, axis=1)


def score_counts(count_matrix, method):
    if method == "chi_square":
        return chi_square_statistics(count_matrix)
    if method == "dirichlet_bayes":
        return log_bayes_factors(count_matrix, alpha=ALPHA)
    raise ValueError(f"unknown method: {method}")


def calibrate_thresholds(data):
    """Use pooled fair validation rows to set a 5% FPR threshold by length."""
    validation = data["split"] == "validation"
    thresholds = {}
    rows = []

    for method in METHODS:
        validation_scores = score_counts(data["counts"][validation], method)
        validation_lengths = data["sequence_length"][validation]
        validation_y = data["y"][validation]
        for n in SEQUENCE_LENGTHS:
            group = (validation_lengths == n) & (validation_y == 0)
            fair_scores = validation_scores[group]
            threshold = float(
                np.quantile(fair_scores, 1 - TARGET_FALSE_POSITIVE_RATE)
            )
            observed_fpr = float(np.mean(fair_scores > threshold))
            thresholds[(method, n)] = threshold
            rows.append(
                {
                    "method": method,
                    "sequence_length": n,
                    "threshold": threshold,
                    "validation_false_positive_rate": observed_fpr,
                    "alpha": ALPHA if method == "dirichlet_bayes" else "",
                }
            )

    return thresholds, rows


def make_test_predictions(data, thresholds):
    """Score the test split only after validation thresholds are fixed."""
    prediction_rows = []
    test = data["split"] == "test"

    for experiment in EXPERIMENTS:
        for n in SEQUENCE_LENGTHS:
            group = test & (data["experiment"] == experiment) & (
                data["sequence_length"] == n
            )
            indices = np.flatnonzero(group)
            counts = data["counts"][indices]
            for method in METHODS:
                scores = score_counts(counts, method)
                threshold = thresholds[(method, n)]
                predictions = (scores > threshold).astype(int)
                for position, index in enumerate(indices):
                    prediction_rows.append(
                        {
                            "method": method,
                            "experiment": experiment,
                            "seq_length": n,
                            "train_size": 0,
                            "sequence_id": int(data["sequence_id"][index]),
                            "y_true": int(data["y"][index]),
                            "score": float(scores[position]),
                            "y_pred": int(predictions[position]),
                            "threshold": threshold,
                        }
                    )
    return prediction_rows


def write_csv(rows, path, fieldnames=None):
    if not rows:
        raise ValueError("rows must not be empty")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(fieldnames or rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def validate_prediction_rows(rows):
    expected_rows = len(METHODS) * len(EXPERIMENTS) * len(SEQUENCE_LENGTHS) * 2000
    if len(rows) != expected_rows:
        raise AssertionError(f"expected {expected_rows} predictions, got {len(rows)}")
    keys = {
        (
            row["method"],
            row["experiment"],
            row["seq_length"],
            row["sequence_id"],
        )
        for row in rows
    }
    if len(keys) != len(rows):
        raise AssertionError("prediction rows contain duplicate sequence IDs")
    if any(row["y_pred"] not in (0, 1) for row in rows):
        raise AssertionError("predictions must use labels zero and one")


def main():
    if not DATA_PATH.exists():
        raise SystemExit(f"Dataset not found: {DATA_PATH}")

    with np.load(DATA_PATH) as loaded:
        data = {key: loaded[key] for key in loaded.files}

    thresholds, threshold_rows = calibrate_thresholds(data)
    predictions = make_test_predictions(data, thresholds)
    validate_prediction_rows(predictions)
    write_csv(threshold_rows, THRESHOLD_PATH)
    write_csv(predictions, PREDICTION_PATH, PREDICTION_FIELDS)

    print(f"Wrote {len(predictions):,} common-format test predictions.")
    print(f"Wrote {len(threshold_rows)} validation thresholds.")
    print("Run Evaluation.py to calculate shared metrics and figures.")


if __name__ == "__main__":
    main()
