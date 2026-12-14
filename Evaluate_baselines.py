import csv
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import MatplotlibDeprecationWarning
from sklearn.metrics import roc_auc_score

from Dirichlet_bayes import log_bayes_factors


DATA_PATH = Path("output/data/roulette_dataset.npz")
PREDICTION_PATH = Path("results/predictions/statistical_baselines.csv")
PERFORMANCE_PATH = Path("results/statistical_baselines_performance.csv")
THRESHOLD_PATH = Path("output/data/baseline_validation_thresholds.csv")
FIGURE_PATH = Path("results/figures/statistical_baselines.png")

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
    fair = data["y"] == 0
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

    if not np.all(fair[validation] == (data["y"][validation] == 0)):
        raise AssertionError("validation fair-row selection failed")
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


def binary_metrics(y_true, y_pred, scores):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    true_positive = int(np.sum((y_true == 1) & (y_pred == 1)))
    true_negative = int(np.sum((y_true == 0) & (y_pred == 0)))
    false_positive = int(np.sum((y_true == 0) & (y_pred == 1)))
    false_negative = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    fpr = (
        false_positive / (false_positive + true_negative)
        if false_positive + true_negative
        else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "n": int(y_true.size),
        "accuracy": (true_positive + true_negative) / y_true.size,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "tn": true_negative,
        "fp": false_positive,
        "fn": false_negative,
        "tp": true_positive,
    }


def performance_rows(data, prediction_rows):
    """Calculate overall and condition-level test metrics."""
    metadata = {
        int(sequence_id): {
            "favored_count": int(data["favored_count"][index]),
            "strength": float(data["bias_strength"][index]),
            "tv_distance": float(data["tv_distance"][index]),
        }
        for index, sequence_id in enumerate(data["sequence_id"])
    }
    results = []

    for method in METHODS:
        for experiment in EXPERIMENTS:
            for n in SEQUENCE_LENGTHS:
                group = [
                    row
                    for row in prediction_rows
                    if row["method"] == method
                    and row["experiment"] == experiment
                    and row["seq_length"] == n
                ]
                results.append(
                    metric_row(method, experiment, n, "all", "all", None, None, group)
                )

                fair_rows = [row for row in group if row["y_true"] == 0]
                condition_keys = sorted(
                    {
                        (
                            metadata[row["sequence_id"]]["favored_count"],
                            metadata[row["sequence_id"]]["strength"],
                            metadata[row["sequence_id"]]["tv_distance"],
                        )
                        for row in group
                        if row["y_true"] == 1
                    }
                )
                for favored_count, strength, tv_distance in condition_keys:
                    biased_rows = [
                        row
                        for row in group
                        if row["y_true"] == 1
                        and metadata[row["sequence_id"]]["favored_count"]
                        == favored_count
                        and np.isclose(
                            metadata[row["sequence_id"]]["strength"],
                            strength,
                        )
                    ]
                    condition = f"k{favored_count}_b{strength:.3g}"
                    results.append(
                        metric_row(
                            method,
                            experiment,
                            n,
                            condition,
                            f"k{favored_count}",
                            strength,
                            tv_distance,
                            fair_rows + biased_rows,
                        )
                    )
    return results


def metric_row(
    method,
    experiment,
    n,
    condition,
    bias_type,
    strength,
    tv_distance,
    rows,
):
    metrics = binary_metrics(
        [row["y_true"] for row in rows],
        [row["y_pred"] for row in rows],
        [row["score"] for row in rows],
    )
    return {
        "method": method,
        "experiment": experiment,
        "seq_length": n,
        "train_size": 0,
        "threshold": rows[0]["threshold"],
        "condition": condition,
        "bias_type": bias_type,
        "strength": "" if strength is None else strength,
        "tv_distance": "" if tv_distance is None else tv_distance,
        **metrics,
    }


def write_csv(rows, path, fieldnames=None):
    if not rows:
        raise ValueError("rows must not be empty")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(fieldnames or rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_overall_performance(rows):
    overall = [row for row in rows if row["condition"] == "all"]
    positions = np.arange(len(SEQUENCE_LENGTHS))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey="col")

    for row_index, experiment in enumerate(EXPERIMENTS):
        for method in METHODS:
            group = sorted(
                (
                    row
                    for row in overall
                    if row["experiment"] == experiment and row["method"] == method
                ),
                key=lambda row: row["seq_length"],
            )
            label = method.replace("_", " ")
            axes[row_index, 0].plot(
                positions,
                [row["recall"] for row in group],
                marker="o",
                label=label,
            )
            axes[row_index, 1].plot(
                positions,
                [row["roc_auc"] for row in group],
                marker="o",
                label=label,
            )

        axes[row_index, 0].set_ylabel(
            ("Standard" if experiment == "standard" else "Matched TV") + "\nScore"
        )
        for column in range(2):
            axes[row_index, column].grid(axis="y", alpha=0.25)
            axes[row_index, column].set_ylim(0, 1.02)

    axes[0, 0].set_title("Recall at calibrated 5% FPR", loc="left")
    axes[0, 1].set_title("ROC-AUC", loc="left")
    for ax in axes[-1]:
        ax.set_xticks(positions, [f"{n:,}" for n in SEQUENCE_LENGTHS])
        ax.set_xlabel("Spins per sequence")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Statistical Baseline Test Performance", fontsize=16, x=0.08, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The .* parameter as float was deprecated.*",
            category=MatplotlibDeprecationWarning,
        )
        fig.savefig(FIGURE_PATH, dpi=200)
    plt.close(fig)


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
    results = performance_rows(data, predictions)

    write_csv(threshold_rows, THRESHOLD_PATH)
    write_csv(predictions, PREDICTION_PATH, PREDICTION_FIELDS)
    write_csv(results, PERFORMANCE_PATH)
    plot_overall_performance(results)

    print(f"Wrote {len(predictions):,} common-format test predictions.")
    print("method             experiment   N       FPR   Recall     AUC")
    for row in results:
        if row["condition"] == "all":
            print(
                f"{row['method']:18s} "
                f"{row['experiment']:10s} "
                f"{row['seq_length']:5d} "
                f"{row['fpr']:8.3f} "
                f"{row['recall']:8.3f} "
                f"{row['roc_auc']:7.3f}"
            )


if __name__ == "__main__":
    main()
