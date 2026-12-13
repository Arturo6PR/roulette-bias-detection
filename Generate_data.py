from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# possible numbers on a European roulette wheel
K = 37
numbers = np.arange(K)

sequence_lengths = [50, 100, 500, 1000, 5000]
bias_strengths = [0.10, 0.25, 0.50, 1.00]
favored_counts = [1, 5]
training_sizes = [100, 500, 1000, 5000, 10000]
split_sizes = {"train": 10000, "validation": 2000, "test": 2000}


def fair_distribution():
    return np.ones(K) / K


def biased_distribution(b, k):
    """Favor k numbers by increasing each probability by b times 1/37."""
    if k < 1 or k >= K or b < 0:
        raise ValueError("Check the number of favored outcomes and the increase")

    p_high = (1 + b) / K
    p_low = (1 - k * p_high) / (K - k)
    if p_low < 0:
        raise ValueError("The remaining probability cannot be negative")

    # choose the favored numbers again for each sequence
    favored = np.random.choice(numbers, size=k, replace=False)
    p = np.full(K, p_low)
    p[favored] = p_high
    return p, favored


def generate_spins(N, p):
    if len(p) != K or np.any(p < 0) or not np.all(np.isfinite(p)):
        raise ValueError("Check the 37 probabilities before generating spins")
    if not np.isclose(np.sum(p), 1):
        raise ValueError("The probabilities need to add up to 1")

    return np.random.choice(numbers, size=N, p=p)


def get_counts(spins):
    return np.bincount(spins, minlength=K)


def get_frequencies(counts):
    return counts / np.sum(counts)


def get_standard_conditions():
    # save the condition ID, relative increase and number of favored outcomes
    conditions = []
    for b in bias_strengths:
        for k in favored_counts:
            conditions.append((len(conditions) + 1, b, k))
    return conditions


def get_matched_tv_conditions():
    # keep the total increase the same when it is spread over five numbers
    conditions = []
    for condition_id, b, k in get_standard_conditions():
        conditions.append((condition_id, b / k, k))
    return conditions


def make_sequence(N, b, k):
    # use negative one for the spots without a favored number
    favored = np.full(5, -1, dtype=np.int8)
    if k == 0:
        p = fair_distribution()
    else:
        p, selected = biased_distribution(b, k)
        favored[:k] = selected

    spins = generate_spins(N, p)
    counts = get_counts(spins)
    return counts, get_frequencies(counts), favored


def generate_split(N, split_name, size, conditions):
    # half of the sequences are fair
    half = size // 2
    if size % 2 or half % len(conditions):
        raise ValueError("The full split needs equal groups for each bias condition")

    settings = [(0, 0.0, 0)] * half
    for condition in conditions:
        settings.extend([condition] * (half // len(conditions)))

    counts = np.zeros((size, K), dtype=np.uint16)
    X = np.zeros((size, K), dtype=np.float32)
    favored = np.full((size, 5), -1, dtype=np.int8)
    for i, (_, b, k) in enumerate(settings):
        counts[i], X[i], favored[i] = make_sequence(N, b, k)

    # use the same row order for the counts, frequencies and labels
    order = np.random.permutation(size)
    settings = [settings[i] for i in order]
    ids = np.array([row[0] for row in settings], dtype=np.int8)
    strengths = np.array([row[1] for row in settings])
    k = np.array([row[2] for row in settings], dtype=np.int8)
    y = (k > 0).astype(np.uint8)

    return {
        "X": X[order],
        "counts": counts[order],
        "y": y,
        "sequence_length": np.full(size, N, dtype=np.int32),
        "split": np.repeat(split_name, size),
        "bias_type": np.where(y == 0, "fair", "biased"),
        "bias_strength": strengths.astype(np.float32),
        "favored_count": k,
        "favored_numbers": favored[order],
        "tv_distance": (k * strengths / K).astype(np.float32),
        "condition_id": ids
    }


def make_training_order(train_indices, condition_id):
    # shuffle the fair rows and each bias condition separately
    fair = np.random.permutation(train_indices[condition_id == 0])
    biased = []
    for current_id in np.unique(condition_id[condition_id > 0]):
        rows = train_indices[condition_id == current_id]
        biased.append(np.random.permutation(rows))

    # take one row from each condition and alternate fair and biased rows
    order = np.empty(len(train_indices), dtype=int)
    order[::2] = fair
    order[1::2] = np.array(biased).T.flatten()
    return order


def generate_group(N, experiment, conditions, first_id):
    # keep the three splits for this length together
    splits = []
    for name, size in split_sizes.items():
        split = generate_split(N, name, size, conditions)
        split["experiment"] = np.repeat(experiment, size)
        splits.append(split)

    group = {}
    for key in splits[0]:
        group[key] = np.concatenate([part[key] for part in splits])

    rows = np.arange(first_id, first_id + len(group["y"]), dtype=np.int32)
    group["sequence_id"] = rows
    train = group["split"] == "train"
    order = make_training_order(rows[train], group["condition_id"][train])
    return group, order


def check_data(data):
    X, counts, y = data["X"], data["counts"], data["y"]
    lengths = data["sequence_length"]
    n_conditions = len(bias_strengths) * len(favored_counts)
    if X.shape != (len(y), K) or counts.shape != X.shape:
        raise ValueError("Each sequence needs 37 counts and 37 frequencies")
    if not np.all(counts.sum(axis=1) == lengths):
        raise ValueError("The counts need to add up to the number of spins")
    if not np.allclose(X.sum(axis=1), 1) or not np.allclose(X, counts / lengths[:, None]):
        raise ValueError("Check the relative frequencies against the counts")
    if not np.array_equal(y, data["favored_count"] > 0):
        raise ValueError("Use 0 for fair sequences and 1 for biased sequences")
    if len(np.unique(data["sequence_id"])) != len(y):
        raise ValueError("Each sequence needs its own ID")

    for name, order in zip(data["group_names"], data["training_orders"]):
        experiment, N = name.split("_N")
        group = (data["experiment"] == experiment) & (lengths == int(N))
        for split, size in split_sizes.items():
            rows = np.where(group & (data["split"] == split))[0]
            if len(rows) != size or y[rows].sum() != size // 2:
                raise ValueError("Check the size and class balance of each split")
            totals = np.bincount(data["condition_id"][rows], minlength=n_conditions + 1)
            per_condition = (size // 2) // n_conditions
            if totals[0] != size // 2 or not np.all(totals[1:] == per_condition):
                raise ValueError("Check the eight bias conditions in each split")
            if split == "train" and not np.array_equal(np.sort(order), rows):
                raise ValueError("The training order needs each training row once")

        # the eight groups can differ by one row in a smaller subset
        for size in training_sizes:
            rows = order[:size]
            totals = np.bincount(data["condition_id"][rows], minlength=n_conditions + 1)
            if y[rows].sum() != size // 2 or np.ptp(totals[1:]) > 1:
                raise ValueError("Check the balance of the training subset")


def plot_frequencies(values, titles, reference, title, note, path):
    # use the same scale for all the panels in each figure
    n = len(values)
    height = 1.55 * n + 1
    fig, axes = plt.subplots(n, 1, figsize=(10, height), sharex=True, sharey=True)
    fig.suptitle(title, x=0.066, y=1 - 0.09 / height, ha="left", fontsize=16)
    fig.text(0.066, 1 - 0.54 / height, note, color="#444444")
    upper = 1.15 * 100 * max(np.max(values), np.max(reference))

    for i, ax in enumerate(axes):
        ax.bar(numbers, 100 * values[i], color="steelblue", width=0.78)
        ax.plot(numbers, 100 * reference[i], color="firebrick", linestyle="--")
        ax.set_title(titles[i], loc="left", fontsize=11)
        ax.set_xlim(-0.7, 36.7)
        ax.set_ylim(0, upper)
        ax.set_yticks(np.arange(0, upper, 2))
        ax.set_ylabel("Percent")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right", "left"]].set_visible(False)

    axes[-1].set_xticks(numbers)
    axes[-1].set_xlabel("Roulette number")
    fig.tight_layout(rect=[0, 0, 1, 1 - 0.29 / height])
    fig.savefig(path, dpi=200)
    plt.close(fig)


def make_exploratory_plots(folder):
    # use the same three wheels for both plots
    fair = fair_distribution()
    single, one = biased_distribution(0.50, 1)
    multiple, five = biased_distribution(0.50, 5)
    probabilities = [fair, single, multiple]
    five_numbers = ", ".join(str(i) for i in sorted(five))
    titles = ["Fair wheel", f"One favored number ({one[0]})",
              f"Five favored numbers ({five_numbers})"]

    plot_frequencies(probabilities, titles, [fair] * 3,
                     "Probabilities for a Fair Wheel and Two Biased Wheels",
                     "We increased the probability of each favored number by 50%. "
                     "The dashed line shows 1/37.",
                     folder / "example_distributions.png")

    observed = []
    for p in probabilities:
        spins = generate_spins(1000, p)
        observed.append(get_frequencies(get_counts(spins)))

    plot_frequencies(observed, titles, probabilities,
                     "Observed Frequencies from 1,000 Spins",
                     "The bars show how often each number came up. "
                     "The dashed line shows the probability we used.",
                     folder / "observed_frequencies.png")


def compare_lengths(data, folder):
    # use the first fair training sequence at each length for the plot
    fair = (data["experiment"] == "standard") & (data["y"] == 0)
    train = data["split"] == "train"
    observed, titles = [], []
    for N in sequence_lengths:
        rows = np.where(fair & train & (data["sequence_length"] == N))[0]
        observed.append(data["X"][rows[0]])
        titles.append(f"{N:,} spins")

        # count the numbers that did not come up in each sequence
        missing = np.sum(data["counts"][rows] == 0, axis=1)
        print(f"{N:,} spins, average number of missing outcomes {missing.mean():.2f}")

    plot_frequencies(observed, titles, [fair_distribution()] * len(observed),
                     "Observed Frequencies for a Fair Wheel",
                     "Each plot shows one training sequence. "
                     "The dashed line shows the fair probability of 2.70%.",
                     folder / "fair_sequence_lengths.png")


def compare_tv(folder):
    # calculate the distance from the fair wheel separately for each distribution
    fair = fair_distribution()
    distances, labels, positions = [], [], []
    for condition_id, b, k in get_matched_tv_conditions():
        p, _ = biased_distribution(b, k)
        tv = 0.5 * np.sum(np.abs(p - fair))
        distances.append(tv)
        labels.append(f"{b:.0%}")
        positions.append(condition_id + (condition_id - 1) // 2)

    if not np.allclose(distances[::2], distances[1::2]):
        raise ValueError("The two distances in each pair should match")

    fig, ax = plt.subplots(figsize=(9, 5.3))
    ax.barh(positions[::2], distances[::2], color="steelblue", label="One favored number")
    ax.barh(positions[1::2], distances[1::2], color="firebrick", label="Five favored numbers")
    for position, tv in zip(positions, distances):
        ax.text(tv + 0.00045, position, f"{tv:.5f}", va="center")

    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.032)
    ax.set_ylabel("Increase per favored number")
    ax.set_xlabel("Total variation distance from a fair wheel")
    ax.set_title("Total Variation with One or Five Favored Numbers",
                 loc="left", fontsize=15, pad=14)
    ax.legend(frameon=False, loc="upper right")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(folder / "matched_tv_conditions.png", dpi=200)
    plt.close(fig)


def main():
    # set the seed once for both experiments
    np.random.seed(42)
    data_folder = Path("output/data")
    figure_folder = Path("output/figures")
    data_folder.mkdir(parents=True, exist_ok=True)
    figure_folder.mkdir(parents=True, exist_ok=True)

    experiments = {"standard": get_standard_conditions(),
                   "matched_tv": get_matched_tv_conditions()}
    groups, names, orders = [], [], []
    first_id = 0
    for experiment, conditions in experiments.items():
        for N in sequence_lengths:
            group, order = generate_group(N, experiment, conditions, first_id)
            groups.append(group)
            names.append(f"{experiment}_N{N}")
            orders.append(order)
            first_id += len(group["y"])

    # put the ten groups in the same file
    data = {}
    for key in groups[0]:
        data[key] = np.concatenate([group[key] for group in groups])
    for name in split_sizes:
        data[name + "_indices"] = np.where(data["split"] == name)[0]
    data["group_names"] = np.array(names)
    data["training_sizes"] = np.array(training_sizes)
    data["training_orders"] = np.array(orders)

    check_data(data)
    np.savez_compressed(data_folder / "roulette_dataset.npz", **data)
    print("Sequences", len(data["y"]))
    print("Features per sequence", data["X"].shape[1])
    for name in split_sizes:
        print(name, len(data[name + "_indices"]))

    make_exploratory_plots(figure_folder)
    compare_lengths(data, figure_folder)
    compare_tv(figure_folder)


if __name__ == "__main__":
    main()
