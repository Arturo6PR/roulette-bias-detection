import csv
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import MatplotlibDeprecationWarning
from scipy.special import gammaln


ALPHA_VALUES = (0.1, 0.5, 1.0, 2.0, 10.0)
SEQUENCE_LENGTHS = (50, 100, 500, 1000, 5000)
EXPERIMENTS = ("standard", "matched_tv")


def _validate_alpha(alpha):
    if not np.isscalar(alpha) or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite")
    return float(alpha)


def _validate_counts(counts, ndim):
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != ndim or 0 in counts.shape:
        description = "vector" if ndim == 1 else "matrix"
        raise ValueError(f"counts must be a nonempty {description}")
    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError("counts must be finite and nonnegative")
    if not np.allclose(counts, np.round(counts)):
        raise ValueError("counts must contain whole numbers")
    return counts


def dirichlet_posterior(counts, alpha=1.0):
    """Return posterior parameters and means for a symmetric Dirichlet prior."""
    counts = _validate_counts(counts, ndim=1)
    alpha = _validate_alpha(alpha)

    posterior_parameters = counts + alpha
    posterior_mean = posterior_parameters / posterior_parameters.sum()
    return posterior_parameters, posterior_mean


def log_bayes_factors(count_matrix, alpha=1.0):
    """Return log BF_10 for every row of a count matrix."""
    count_matrix = _validate_counts(count_matrix, ndim=2)
    alpha = _validate_alpha(alpha)

    n = count_matrix.sum(axis=1)
    k = count_matrix.shape[1]
    return (
        gammaln(k * alpha)
        - gammaln(n + k * alpha)
        + np.sum(
            gammaln(count_matrix + alpha) - gammaln(alpha),
            axis=1,
        )
        + n * np.log(k)
    )


def log_bayes_factor(counts, alpha=1.0):
    """Return log BF_10 for one count vector."""
    counts = _validate_counts(counts, ndim=1)
    return float(log_bayes_factors(counts[np.newaxis, :], alpha=alpha)[0])


def dirichlet_test(counts, alpha, threshold):
    """Return a log Bayes factor and a calibrated fair/bias prediction."""
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    score = log_bayes_factor(counts, alpha=alpha)
    return score, int(score > threshold)


def evaluate_prior_sensitivity(
    dataset_path="output/data/roulette_dataset.npz",
    alpha_values=ALPHA_VALUES,
    false_positive_rate=0.05,
):
    """Evaluate candidate priors using validation data only."""
    if not 0 < false_positive_rate < 1:
        raise ValueError("false_positive_rate must be between zero and one")

    with np.load(dataset_path) as data:
        validation = data["split"] == "validation"
        counts = data["counts"][validation]
        y = data["y"][validation]
        lengths = data["sequence_length"][validation]
        experiments = data["experiment"][validation]

    results = []
    for alpha in alpha_values:
        scores = log_bayes_factors(counts, alpha=alpha)
        for n in SEQUENCE_LENGTHS:
            length_rows = lengths == n
            fair_rows = length_rows & (y == 0)
            biased_rows = length_rows & (y == 1)
            threshold = float(
                np.quantile(scores[fair_rows], 1 - false_positive_rate)
            )
            predictions = scores > threshold

            row = {
                "alpha": float(alpha),
                "sequence_length": n,
                "threshold": threshold,
                "validation_false_positive_rate": float(
                    np.mean(predictions[fair_rows])
                ),
                "validation_recall": float(np.mean(predictions[biased_rows])),
            }
            for experiment in EXPERIMENTS:
                experiment_biased = biased_rows & (experiments == experiment)
                row[f"{experiment}_recall"] = float(
                    np.mean(predictions[experiment_biased])
                )
            results.append(row)

    return results


def summarize_alpha_values(sensitivity_results):
    """Return macro validation performance for every candidate alpha."""
    summaries = []
    alpha_values = sorted({row["alpha"] for row in sensitivity_results})
    for alpha in alpha_values:
        rows = [row for row in sensitivity_results if row["alpha"] == alpha]
        summaries.append(
            {
                "alpha": alpha,
                "mean_false_positive_rate": float(
                    np.mean([row["validation_false_positive_rate"] for row in rows])
                ),
                "mean_validation_recall": float(
                    np.mean([row["validation_recall"] for row in rows])
                ),
                "mean_standard_recall": float(
                    np.mean([row["standard_recall"] for row in rows])
                ),
                "mean_matched_tv_recall": float(
                    np.mean([row["matched_tv_recall"] for row in rows])
                ),
            }
        )
    return summaries


def select_alpha(alpha_summaries):
    """Select the alpha with highest macro recall, preferring alpha near one on ties."""
    return max(
        alpha_summaries,
        key=lambda row: (
            row["mean_validation_recall"],
            -abs(np.log(row["alpha"])),
        ),
    )["alpha"]


def selected_calibration(sensitivity_results, selected_alpha):
    """Return the length-specific thresholds for the selected prior."""
    return [
        row for row in sensitivity_results if row["alpha"] == selected_alpha
    ]


def save_table(rows, path):
    """Save a nonempty list of dictionaries as CSV."""
    if not rows:
        raise ValueError("rows must not be empty")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_prior_sensitivity(sensitivity_results, path):
    """Plot validation recall at calibrated 5% false-positive thresholds."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    positions = np.arange(len(SEQUENCE_LENGTHS))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

    for ax, experiment in zip(axes, EXPERIMENTS):
        for alpha in ALPHA_VALUES:
            rows = sorted(
                (row for row in sensitivity_results if row["alpha"] == alpha),
                key=lambda row: row["sequence_length"],
            )
            recalls = [row[f"{experiment}_recall"] for row in rows]
            ax.plot(positions, recalls, marker="o", label=f"alpha = {alpha:g}")
        title = "Standard experiment" if experiment == "standard" else "Matched TV"
        ax.set_title(title, loc="left")
        ax.set_xticks(positions, [f"{n:,}" for n in SEQUENCE_LENGTHS])
        ax.set_xlabel("Spins per sequence")
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("Validation recall at 5% false-positive rate")
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle("Dirichlet Prior Sensitivity", fontsize=16, x=0.07, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The .* parameter as float was deprecated.*",
            category=MatplotlibDeprecationWarning,
        )
        fig.savefig(path, dpi=200)
    plt.close(fig)


def verify_implementation():
    """Run deterministic posterior and scalar-versus-batch checks."""
    parameters, mean = dirichlet_posterior([4, 1, 0], alpha=1.0)
    if not np.allclose(parameters, [5, 2, 1]):
        raise AssertionError("posterior parameters are incorrect")
    if not np.allclose(mean, [0.625, 0.25, 0.125]):
        raise AssertionError("posterior means are incorrect")

    fair_like = np.full(37, 100)
    strongly_biased = fair_like.copy()
    strongly_biased[0] += 1000
    strongly_biased[1:] -= 20
    examples = np.vstack([fair_like, strongly_biased])
    batch_scores = log_bayes_factors(examples, alpha=1.0)
    if not np.isclose(log_bayes_factor(fair_like), batch_scores[0]):
        raise AssertionError("scalar and batch scores differ")
    if not batch_scores[0] < 0 < batch_scores[1]:
        raise AssertionError("Bayes-factor direction check failed")


def main():
    verify_implementation()
    sensitivity_results = evaluate_prior_sensitivity()
    alpha_summaries = summarize_alpha_values(sensitivity_results)
    selected = select_alpha(alpha_summaries)
    calibration = selected_calibration(sensitivity_results, selected)

    save_table(
        sensitivity_results,
        "output/data/dirichlet_prior_sensitivity.csv",
    )
    save_table(
        alpha_summaries,
        "output/data/dirichlet_alpha_summary.csv",
    )
    save_table(
        calibration,
        "output/data/dirichlet_calibration.csv",
    )
    plot_prior_sensitivity(
        sensitivity_results,
        "output/figures/dirichlet_prior_sensitivity.png",
    )

    print("Posterior and Bayes-factor checks passed.")
    print("alpha  FPR     Recall  Standard  Matched TV")
    for row in alpha_summaries:
        print(
            f"{row['alpha']:5.1f} "
            f"{row['mean_false_positive_rate']:7.4f} "
            f"{row['mean_validation_recall']:7.4f} "
            f"{row['mean_standard_recall']:9.4f} "
            f"{row['mean_matched_tv_recall']:10.4f}"
        )
    print(f"Selected alpha: {selected:g}")
    print("N     Threshold      FPR   Recall")
    for row in calibration:
        print(
            f"{row['sequence_length']:5d} "
            f"{row['threshold']:11.4f} "
            f"{row['validation_false_positive_rate']:8.4f} "
            f"{row['validation_recall']:8.4f}"
        )


if __name__ == "__main__":
    main()
