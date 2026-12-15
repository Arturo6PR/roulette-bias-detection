# Random Forest and Common Evaluation

This part of the project trains the random forest, gives every method the same evaluation
code, and builds the combined results table and comparison figures. The method and results
are described in the Random Forest Methodology and Experimental Results sections of the
[report](Report.md).

## How to run

Run the scripts from the project folder. They use the dataset in
`output/data/roulette_dataset.npz`.

```bash
python -m pip install -r requirements.txt
python Random_forest.py         # about 6 minutes, writes results/predictions/random_forest.csv
python Evaluation.py            # checks every prediction file, writes the tables and figures
```

## Random forest

`Random_forest.py` trains two versions on the 37 relative frequencies:

* `rf_raw` uses the frequencies in wheel order.
* `rf_sorted` sorts the same 37 frequencies from largest to smallest. The favored numbers
  change in every biased sequence, so the useful signal is how high the top frequencies are,
  not which number they belong to.

For every experiment, sequence length and training size, the script tries 24 settings
(number of trees, maximum depth, features per split, minimum samples per leaf), keeps the
one with the best validation ROC AUC and chooses the decision threshold on validation data.
The test set is scored once at the end. The chosen settings are in `results/rf_selected.csv`
and every setting that was tried is in `results/rf_tuning.csv`.

## Adding a method to the common evaluation

Save one CSV per method file in `results/predictions/` with these columns. `Evaluation.py`
reads every CSV in that folder.

| Column | What it contains |
| --- | --- |
| `method` | Short name, for example `chi_square`, `dirichlet_tv`, `dirichlet_kl`, `gnb`, `logreg_raw`, `logreg_lifted` |
| `experiment` | `standard` or `matched_tv` |
| `seq_length` | 50, 100, 500, 1000 or 5000 |
| `train_size` | 100, 500, 1000, 5000 or 10000, or 0 for a method that does not train |
| `sequence_id` | `sequence_id` from the dataset, one row for **every** test sequence of that group |
| `y_true` | 0 for fair, 1 for biased |
| `score` | Continuous score where higher means more likely biased |
| `y_pred` | 0 or 1, using the threshold chosen on the validation set |
| `threshold` | The threshold that was used |

The shared loader returns the right rows, including the nested training subsets:

```python
from Evaluation import load_split, choose_threshold

X_tr, counts_tr, y_tr, meta_tr = load_split("standard", 1000, "train", train_size=500)
X_va, counts_va, y_va, meta_va = load_split("standard", 1000, "validation")
X_te, counts_te, y_te, meta_te = load_split("standard", 1000, "test")
# meta_te.sequence_id gives the ids for the CSV
```

`choose_threshold(y_validation, score_validation)` picks the threshold with the best
validation accuracy, which equals balanced accuracy here because the classes are balanced.
Using it keeps the threshold rule the same for every method. `dev/chi2_reference.py` is a
short, complete example of the export. It is only an example, so delete the CSV it writes
before the final run.

## Outputs

| File | What it contains |
| --- | --- |
| `results/performance.csv` | One row per method, experiment, length, training size and condition: accuracy, precision, recall, F1, false positive rate, ROC AUC, confusion matrix counts and threshold |
| `results/summary_tables.md` | Tables used in the report, including 95% bootstrap intervals for ROC AUC |
| `results/figures/perf_vs_length.png` | Accuracy, ROC AUC and false positive rate against sequence length |
| `results/figures/recall_vs_strength.png` | Detection rate against bias strength for one and five favored numbers |
| `results/figures/auc_vs_train_size.png` | ROC AUC against training size |
| `results/figures/roc_L500.png`, `confusion_L500.png` | ROC curves and confusion matrices at 500 spins |
| `results/figures/matched_tv.png` | Matched TV experiment |
| `results/figures/rf_feature_importance.png` | Which inputs the random forest relies on |

A condition such as `k5_b0.25` means five favored numbers with a 25% increase. Its row uses
all fair test sequences plus the biased sequences of that condition, so recall and ROC AUC
are the meaningful numbers there. The false positive rate is the same as in the `all` row.
