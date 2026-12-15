"""
Random forest classifier for roulette bias detection (Esteban).

Two feature sets, both built only from the 37 relative frequencies:
  rf_raw     the 37 frequencies in wheel order (the assigned shared features)
  rf_sorted  the same 37 frequencies sorted from largest to smallest

Why the second one: the favored numbers are re-drawn for every biased sequence,
so "number 17 is high" means nothing across sequences. Sorting removes WHICH
number is high and keeps HOW high the top numbers are, which is the actual signal.
Raw is the required model; sorted is an extension that tests this idea.

For every (experiment, sequence length, training size):
  1. train each grid configuration on the nested training subset
  2. pick the configuration with the best VALIDATION ROC AUC
  3. pick the decision threshold on VALIDATION data (Evaluation.choose_threshold)
  4. score the TEST set once and save predictions in the common format

Outputs:
  results/predictions/random_forest.csv   test predictions (common format)
  results/rf_tuning.csv                   validation AUC for every configuration
  results/rf_selected.csv                 chosen hyperparameters and thresholds
  figures/rf_feature_importance.png
"""
import itertools
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from Evaluation import (FIG_DIR, LENGTHS, PRED_DIR, ROOT, TRAIN_SIZES,
                        choose_threshold, load_split)

SEED = 42
GRID = dict(
    n_estimators=[100, 300],
    max_depth=[None, 8, 16],
    max_features=["sqrt", 0.5],
    min_samples_leaf=[1, 5],
)
FEATURES = {
    "rf_raw": lambda X: X,
    "rf_sorted": lambda X: -np.sort(-X, axis=1),
}
# matched_tv is a side experiment, so only the largest training size
RUNS = [("standard", ts) for ts in TRAIN_SIZES] + [("matched_tv", 10000)]


def grid_configs():
    keys = list(GRID)
    for values in itertools.product(*GRID.values()):
        yield dict(zip(keys, values))


def complexity(cfg):
    """Used to break validation ties toward the simpler forest."""
    depth = cfg["max_depth"] or 1000
    return (cfg["n_estimators"], depth, -cfg["min_samples_leaf"])


def tune_and_fit(Xtr, ytr, Xva, yva):
    results = []
    for cfg in grid_configs():
        model = RandomForestClassifier(**cfg, random_state=SEED, n_jobs=-1)
        model.fit(Xtr, ytr)
        auc = roc_auc_score(yva, model.predict_proba(Xva)[:, 1])
        results.append((round(auc, 4), cfg, model))
    best_auc = max(r[0] for r in results)
    tied = [r for r in results if r[0] == best_auc]
    _, cfg, model = min(tied, key=lambda r: complexity(r[1]))
    return model, cfg, results


def main():
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pred_rows, tuning_rows, selected_rows = [], [], []
    importances = {}
    t0 = time.time()

    for experiment, L in itertools.product(["standard", "matched_tv"], LENGTHS):
        Xva_raw, _, yva, _ = load_split(experiment, L, "validation")
        Xte_raw, _, yte, mte = load_split(experiment, L, "test")
        for exp_run, ts in RUNS:
            if exp_run != experiment:
                continue
            Xtr_raw, _, ytr, _ = load_split(experiment, L, "train", train_size=ts)
            for name, feat in FEATURES.items():
                Xtr, Xva, Xte = feat(Xtr_raw), feat(Xva_raw), feat(Xte_raw)
                model, cfg, results = tune_and_fit(Xtr, ytr, Xva, yva)

                for auc, c, _ in results:
                    tuning_rows.append(dict(method=name, experiment=experiment, seq_length=L,
                                            train_size=ts, val_auc=auc, **c))

                s_val = model.predict_proba(Xva)[:, 1]
                thr = choose_threshold(yva, s_val)
                s_test = model.predict_proba(Xte)[:, 1]   # test touched once, here

                pred_rows.append(pd.DataFrame(dict(
                    method=name, experiment=experiment, seq_length=L, train_size=ts,
                    sequence_id=mte.sequence_id, y_true=yte, score=s_test,
                    y_pred=(s_test >= thr).astype(int), threshold=thr)))
                selected_rows.append(dict(method=name, experiment=experiment, seq_length=L,
                                          train_size=ts, threshold=thr,
                                          val_auc=roc_auc_score(yva, s_val), **cfg))
                if experiment == "standard" and ts == max(TRAIN_SIZES):
                    importances[(name, L)] = model.feature_importances_

                print(f"[{time.time() - t0:6.0f}s] {name:9s} {experiment:10s} N={L:5d} "
                      f"train={ts:5d}  val AUC={selected_rows[-1]['val_auc']:.3f}  "
                      f"test AUC={roc_auc_score(yte, s_test):.3f}  {cfg}")

    pd.concat(pred_rows).to_csv(PRED_DIR / "random_forest.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(ROOT / "results" / "rf_tuning.csv", index=False)
    pd.DataFrame(selected_rows).to_csv(ROOT / "results" / "rf_selected.csv", index=False)
    plot_importances(importances)
    print("done")


def plot_importances(importances, L=1000):
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
    for ax, name in zip(axes, FEATURES):
        imp = importances[(name, L)]
        ax.bar(np.arange(37), imp)
        ax.axhline(1 / 37, color="red", ls="--", lw=1, label="uniform importance")
        ax.set_xlabel("Roulette number" if name == "rf_raw" else "Rank (1 = most frequent)")
        ax.set_xticks(range(0, 37, 4), range(0, 37, 4) if name == "rf_raw" else range(1, 38, 4))
        ax.set_title(f"{name}, N = {L}"); ax.legend(fontsize=8)
    axes[0].set_ylabel("Mean decrease in impurity")
    fig.tight_layout(); fig.savefig(FIG_DIR / "rf_feature_importance.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    main()
