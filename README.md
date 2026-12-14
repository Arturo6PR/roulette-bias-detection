# Roulette Bias Detection

Anis, John, Esteban and Arturo | EECE 5644

We generated 140,000 sequences of European roulette spins. Each row represents one sequence. We labeled it 0 if the wheel was fair and 1 if it was biased.

We included the [dataset](output/data/roulette_dataset.npz) so we can all use the same sequences and splits. Our shared [report](Report.md) explains how we generated the data and what we observed. It also has the remaining section headings ready for the rest of the team.

This branch also contains the Pearson chi-square and Dirichlet Bayes-factor baselines. Their settings are selected with validation data, and their predictions use the independent test split in the same format as the team's common evaluation code.

## Files currently included

| File | What it contains |
| --- | --- |
| `README.md` | How to use our dataset and saved splits |
| `Generate_data.py` | Generates and checks the sequences, dataset, splits and figures |
| `Chi_square.py` | Pearson chi-square test, Monte Carlo calibration and null-distribution figure |
| `Dirichlet_bayes.py` | Dirichlet posterior, log Bayes factors and validation-only prior sensitivity |
| `Evaluate_baselines.py` | Validation thresholds, test predictions, metrics and baseline comparison figure |
| `Report.md` | Shared report, including the statistical and Bayesian methodology and results |
| `output/data/roulette_dataset.npz` | Frequencies, counts, labels, metadata and saved split indices |
| `output/data/*.csv` | Statistical calibration thresholds and prior-sensitivity results |
| `output/figures/` | Data-generation, Monte Carlo and prior-sensitivity figures |
| `results/predictions/statistical_baselines.csv` | Common-format test predictions for both baselines |
| `results/statistical_baselines_performance.csv` | Overall and condition-level test metrics |
| `results/figures/statistical_baselines.png` | Test recall and ROC-AUC by sequence length |
| `requirements.txt` | Reproducible Python dependencies |
| `.gitignore` | Keeps local Python and editor files out of the repository |

## How we split the data

We used 50, 100, 500, 1,000 and 5,000 spins per sequence in each of the two experiments. The table shows the number of sequences for **one experiment at one length** and the totals across all ten groups.

| Split | Fair | Biased | Total per group | Total across all groups |
| --- | ---: | ---: | ---: | ---: |
| Training | 5,000 | 5,000 | 10,000 | 100,000 |
| Validation | 1,000 | 1,000 | 2,000 | 20,000 |
| Test | 1,000 | 1,000 | 2,000 | 20,000 |
| Total | 7,000 | 7,000 | 14,000 | 140,000 |

**Standard experiment.** The condition determined whether we favored one number or five. We randomly selected the numbers for each biased sequence. We increased the probability of each favored number by 10%, 25%, 50% or 100%. A 100% increase doubled the probability from 1/37 to 2/37.

**Same total variation distance.** We wanted to compare wheels where we moved the same amount of probability to the favored numbers. We divided each increase by five when we favored five numbers. For example, a 50% increase for one number gave us the same total variation (TV) distance from a fair wheel as a 10% increase for each of five numbers.

## How to load the data

Run the examples in order from the folder that contains `Generate_data.py`. The first example uses 1,000 spins per sequence in the standard experiment. To use the second experiment, change `experiment` to `"matched_tv"`.

```python
import numpy as np

data = np.load("output/data/roulette_dataset.npz")
X = data["X"]
y = data["y"]
counts = data["counts"]

# select one experiment and one sequence length
experiment = "standard"
N = 1000
group = (data["experiment"] == experiment) & (data["sequence_length"] == N)
split = data["split"]

train = np.where(group & (split == "train"))[0]
validation = np.where(group & (split == "validation"))[0]
test = np.where(group & (split == "test"))[0]

X_train, y_train = X[train], y[train]
X_validation, y_validation = X[validation], y[validation]
X_test, y_test = X[test], y[test]
```

For this example, `X_train` has 10,000 rows and 37 columns. The validation and test sets each have 2,000 rows and 37 columns. Use the same indices for the raw counts, as in `counts[train]`. Use the validation set to choose model settings and thresholds. Save the test set for the final comparison.

## How to change the training size

We used 100, 500, 1,000, 5,000 and 10,000 training sequences. Here we selected 500 sequences with 1,000 spins each.

```python
# find the saved training order for the group above
group_name = f"{experiment}_N{N}"
row = np.where(data["group_names"] == group_name)[0][0]
order = data["training_orders"][row]

# use the first 500 rows in that order
size = 500
subset = order[:size]
X_subset = X[subset]
y_subset = y[subset]
counts_subset = counts[subset]
```

The indices in `order` refer to the full dataset. Use them directly on `X`, `y` and `counts`. Change only `size` for this comparison. The first 100 sequences are included in the first 500, and the validation and test rows stay the same.

We split the biased sequences evenly across the eight conditions in each full split. The smaller training samples still have equal numbers of fair and biased sequences. When the biased half does not divide evenly by eight, the condition counts differ by one at most. For example, the first 100 sequences include 50 fair and 50 biased sequences. Two conditions have seven examples each and the other six have six each.

## What we saved

We kept the 37 observed frequencies in `X` and saved the raw counts separately. The other fields identify the rows and describe how we generated them. Keep the label and metadata out of the classifier features.

| Array | What it contains |
| --- | --- |
| `X` | Relative frequency of each number from 0 through 36 |
| `counts` | Number of times each number came up, in the same order as `X` |
| `y` | 0 for fair and 1 for biased |
| `sequence_id` | Unique ID for each sequence |
| `sequence_length` | Number of spins in the sequence |
| `experiment` | `standard` or `matched_tv` |
| `split` | `train`, `validation` or `test` |
| `bias_type` | `fair` or `biased` |
| `bias_strength` | Relative increase for each favored number, with 0 for a fair wheel |
| `favored_count` | 0, 1 or 5 favored numbers |
| `favored_numbers` | The selected numbers. Unused spots are set to negative one |
| `tv_distance` | True TV distance between the simulated wheel and a fair wheel |
| `condition_id` | 0 for fair or 1 through 8 within each experiment |
| `train_indices`, `validation_indices`, `test_indices` | Rows for each split across all ten groups |
| `group_names` | Experiment and length for each row of `training_orders` |
| `training_sizes` | The five training sizes |
| `training_orders` | One row of 10,000 training indices for each group |

## Figures

* [Probabilities for the fair wheel and the two biased wheels](output/figures/example_distributions.png)
* [Observed frequencies and true probabilities for 1,000 spins](output/figures/observed_frequencies.png)
* [The first fair training sequence at each length in the standard experiment](output/figures/fair_sequence_lengths.png)
* [Total variation distances for all four pairs of wheels](output/figures/matched_tv_conditions.png)
* [Analytical and empirical chi-square null distributions](output/figures/chi_square_null_distributions.png)
* [Dirichlet prior sensitivity](output/figures/dirichlet_prior_sensitivity.png)
* [Statistical baseline test performance](results/figures/statistical_baselines.png)

## Statistical and Bayesian baselines

The chi-square baseline measures global disagreement between the observed counts and the uniform expected counts. `Chi_square.py` verifies the manual statistic against `scipy.stats.chisquare`, compares analytical and empirical 5% thresholds and checks false-positive rates on independent fair-wheel simulations.

The Bayesian baseline compares the fixed uniform model with a symmetric Dirichlet alternative. `Dirichlet_bayes.py` calculates the posterior and log Bayes factors with `scipy.special.gammaln`. It compares five prior values using validation data and selects `alpha = 10` within that prespecified grid.

`Evaluate_baselines.py` pools the fair validation sequences at each length to set a common 5% false-positive threshold. It then scores the test split once, calculates accuracy, precision, recall, F1, false-positive rate and ROC-AUC, and writes 40,000 prediction rows in the team's common format. Both baselines use `train_size = 0` because they do not estimate parameters from labeled training sequences.

Run the baseline workflow from the repository root in this order:

```bash
python Chi_square.py
python Dirichlet_bayes.py
python Evaluate_baselines.py
```

The first two commands create calibration tables and figures under `output/`. The final command creates common-format predictions, condition-level performance results and the test comparison figure under `results/`. Thresholds and the Dirichlet prior are selected with validation data before the test data are scored.

## How to reproduce the project outputs

We generated the original dataset with Python 3.12. Install the pinned dependencies and run the scripts from the project folder:

```bash
python -m pip install -r requirements.txt
python Generate_data.py
python Chi_square.py
python Dirichlet_bayes.py
python Evaluate_baselines.py
```

`Generate_data.py` replaces the shared dataset and its four exploratory figures. We set seed 42 once during data generation, and the script checks the probabilities, counts, frequencies, labels, IDs, splits and training subsets. The baseline scripts then reproduce the calibration tables, statistical figures, test predictions and performance results from that saved dataset.
