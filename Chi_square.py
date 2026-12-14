import csv
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import MatplotlibDeprecationWarning
from scipy import stats


K = 37
SEQUENCE_LENGTHS = (50, 100, 500, 1000, 5000)


def _validate_counts(counts):
    """Return one valid, nonempty roulette count vector as floats."""
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 1 or counts.size != K:
        raise ValueError(f"counts must be a one-dimensional vector of length {K}")
    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError("counts must be finite and nonnegative")
    if not np.allclose(counts, np.round(counts)):
        raise ValueError("counts must contain whole numbers")
    if counts.sum() <= 0:
        raise ValueError("counts must contain at least one observation")
    return counts


def pearson_chi_square_statistic(counts):
    """Calculate Pearson's statistic for a uniform roulette-wheel null."""
    counts = _validate_counts(counts)
    expected = counts.sum() / counts.size
    return float(np.sum((counts - expected) ** 2 / expected))


def chi_square_test(counts, alpha=0.05):
    """Return the analytical statistic, p-value, and fair/bias prediction."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")

    counts = _validate_counts(counts)
    statistic = pearson_chi_square_statistic(counts)
    degrees_of_freedom = counts.size - 1
    p_value = float(stats.chi2.sf(statistic, degrees_of_freedom))
    prediction = int(p_value < alpha)
    return statistic, p_value, prediction


def simulate_null_statistics(n, n_simulations=10_000, seed=42):
    """Simulate Pearson statistics from independent fair roulette sequences."""
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("n must be a positive integer")
    if not isinstance(n_simulations, (int, np.integer)) or n_simulations <= 0:
        raise ValueError("n_simulations must be a positive integer")

    rng = np.random.default_rng(seed)
    fair_probabilities = np.full(K, 1 / K)
    simulated_counts = rng.multinomial(
        n=n,
        pvals=fair_probabilities,
        size=n_simulations,
    )
    expected = n / K
    return np.sum(
        (simulated_counts - expected) ** 2 / expected,
        axis=1,
    )


def empirical_critical_value(null_statistics, alpha=0.05):
    """Return the upper-tail empirical rejection threshold."""
    null_statistics = np.asarray(null_statistics, dtype=float)
    if null_statistics.ndim != 1 or null_statistics.size == 0:
        raise ValueError("null_statistics must be a nonempty vector")
    if not np.all(np.isfinite(null_statistics)):
        raise ValueError("null_statistics must be finite")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    return float(np.quantile(null_statistics, 1 - alpha))


def monte_carlo_p_value(observed_statistic, null_statistics):
    """Calculate an upper-tail Monte Carlo p-value with a plus-one correction."""
    null_statistics = np.asarray(null_statistics, dtype=float)
    if null_statistics.ndim != 1 or null_statistics.size == 0:
        raise ValueError("null_statistics must be a nonempty vector")
    if not np.all(np.isfinite(null_statistics)):
        raise ValueError("null_statistics must be finite")
    if not np.isfinite(observed_statistic) or observed_statistic < 0:
        raise ValueError("observed_statistic must be finite and nonnegative")

    extreme = np.count_nonzero(null_statistics >= observed_statistic)
    return (extreme + 1) / (null_statistics.size + 1)


def calibrate_sequence_lengths(
    sequence_lengths=SEQUENCE_LENGTHS,
    n_simulations=10_000,
    alpha=0.05,
    seed=42,
):
    """Calibrate and independently check thresholds for every sequence length."""
    analytical_threshold = float(stats.chi2.ppf(1 - alpha, df=K - 1))
    results = []
    null_distributions = {}

    for index, n in enumerate(sequence_lengths):
        calibration_statistics = simulate_null_statistics(
            n=n,
            n_simulations=n_simulations,
            seed=seed + 2 * index,
        )
        validation_statistics = simulate_null_statistics(
            n=n,
            n_simulations=n_simulations,
            seed=seed + 2 * index + 1,
        )
        empirical_threshold = empirical_critical_value(
            calibration_statistics,
            alpha=alpha,
        )

        results.append(
            {
                "sequence_length": n,
                "expected_count": n / K,
                "analytical_threshold": analytical_threshold,
                "empirical_threshold": empirical_threshold,
                "analytical_false_positive_rate": float(
                    np.mean(validation_statistics > analytical_threshold)
                ),
                "empirical_false_positive_rate": float(
                    np.mean(validation_statistics > empirical_threshold)
                ),
            }
        )
        null_distributions[n] = calibration_statistics

    return results, null_distributions


def save_calibration_table(results, path):
    """Save calibration results as a reproducible CSV table."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


def plot_null_distributions(results, null_distributions, path):
    """Plot empirical null distributions against the chi-square approximation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(11, 11), sharex=True, sharey=True)
    axes = axes.ravel()
    x = np.linspace(0, 80, 500)
    theoretical_density = stats.chi2.pdf(x, df=K - 1)

    for ax, result in zip(axes, results):
        n = result["sequence_length"]
        ax.hist(
            null_distributions[n],
            bins=np.linspace(0, 80, 41),
            density=True,
            color="steelblue",
            alpha=0.65,
            label="Monte Carlo null",
        )
        ax.plot(
            x,
            theoretical_density,
            color="black",
            lw=1.5,
            label="Chi-square(36) density",
        )
        ax.axvline(
            result["analytical_threshold"],
            color="firebrick",
            linestyle="--",
            label="Analytical 5% threshold",
        )
        ax.axvline(
            result["empirical_threshold"],
            color="darkgreen",
            linestyle=":",
            linewidth=2,
            label="Empirical 5% threshold",
        )
        ax.set_title(
            f"N = {n:,} (expected count = {result['expected_count']:.2f})",
            loc="left",
        )
        ax.set_ylabel("Density")
        ax.grid(axis="y", alpha=0.2)

    axes[-1].set_visible(False)
    for ax in axes[-2:]:
        ax.set_xlabel("Pearson chi-square statistic")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower right",
        bbox_to_anchor=(0.92, 0.08),
        frameon=False,
    )
    fig.suptitle(
        "Fair-Wheel Pearson Null Distributions by Sequence Length",
        fontsize=16,
        x=0.08,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    # Matplotlib 3.10 emits raster-coordinate warnings under Python 3.15.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The .* parameter as float was deprecated.*",
            category=MatplotlibDeprecationWarning,
        )
        fig.savefig(path, dpi=200)
    plt.close(fig)


def verify_against_scipy():
    """Check the manual calculation against SciPy on a fixed fair sample."""
    rng = np.random.default_rng(42)
    counts = rng.multinomial(100, np.full(K, 1 / K))
    statistic, p_value, _ = chi_square_test(counts)
    expected = np.full(K, counts.sum() / K)
    scipy_result = stats.chisquare(f_obs=counts, f_exp=expected)
    if not np.isclose(statistic, scipy_result.statistic):
        raise AssertionError("manual statistic does not match SciPy")
    if not np.isclose(p_value, scipy_result.pvalue):
        raise AssertionError("manual p-value does not match SciPy")


def main():
    verify_against_scipy()
    results, null_distributions = calibrate_sequence_lengths()
    save_calibration_table(results, "output/data/chi_square_calibration.csv")
    plot_null_distributions(
        results,
        null_distributions,
        "output/figures/chi_square_null_distributions.png",
    )

    print("Manual statistic and p-value match scipy.stats.chisquare().")
    print("N     Expected  Analytical  Empirical  Analytical FPR  Empirical FPR")
    for row in results:
        print(
            f"{row['sequence_length']:5d} "
            f"{row['expected_count']:9.2f} "
            f"{row['analytical_threshold']:11.3f} "
            f"{row['empirical_threshold']:10.3f} "
            f"{row['analytical_false_positive_rate']:15.4f} "
            f"{row['empirical_false_positive_rate']:13.4f}"
        )


if __name__ == "__main__":
    main()
