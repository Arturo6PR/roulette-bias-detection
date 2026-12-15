"""
Common evaluation for the roulette bias project (Esteban).

Every method (John's baselines, Anis's classical models, the random forest)
writes ONE predictions CSV into results/predictions/ with these columns:

    method        name of the method, e.g. "chi_square", "logreg_lifted", "rf_raw"
    experiment    "standard" or "matched_tv"
    seq_length    50, 100, 500, 1000 or 5000
    train_size    100 ... 10000, or 0 for methods that do not train (chi-square etc.)
    sequence_id   id from Arturo's metadata (test split only)
    y_true        0 fair, 1 biased
    score         continuous score, higher = more likely biased (probability, statistic, ...)
    y_pred        0/1 label after the threshold chosen on VALIDATION data
    threshold     the threshold used (same value on every row of a group)

Running `python Evaluation.py` then:
  1. checks every file (columns, labels, same test examples as the official split)
  2. computes the same metrics for everyone -> results/performance.csv
  3. draws the comparison figures -> results/figures/
  4. writes markdown tables -> results/summary_tables.md

Positive class is biased = 1 everywhere.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "output" / "data" / "roulette_dataset.npz"   # made by Arturo's Generate_data.py
PRED_DIR = ROOT / "results" / "predictions"
FIG_DIR = ROOT / "results" / "figures"
PERF_CSV = ROOT / "results" / "performance.csv"

K = 37
LENGTHS = [50, 100, 500, 1000, 5000]
TRAIN_SIZES = [100, 500, 1000, 5000, 10000]
PRED_COLUMNS = ["method", "experiment", "seq_length", "train_size", "sequence_id",
                "y_true", "score", "y_pred", "threshold"]


# ----------------------------------------------------------------------------
# 1. Data loading (the ONLY place that knows Arturo's file format)
# ----------------------------------------------------------------------------
_CACHE = {}


def _dataset():
    """Load Arturo's roulette_dataset.npz once and build a metadata table."""
    if not _CACHE:
        if not DATA_FILE.exists():
            raise SystemExit(f"{DATA_FILE} not found. Run `python Generate_data.py` first.")
        d = np.load(DATA_FILE)
        k = d["favored_count"].astype(int)
        meta = pd.DataFrame(dict(
            sequence_id=d["sequence_id"], experiment=d["experiment"],
            length=d["sequence_length"], split=d["split"], label=d["y"].astype(int),
            # "fair", "k1" or "k5" (number of favored outcomes), used to group results
            bias_type=np.where(k == 0, "fair", np.char.add("k", k.astype(str))),
            strength=d["bias_strength"].astype(float).round(4),
            tv_distance=d["tv_distance"].astype(float),
        ))
        orders = {str(g): o for g, o in zip(d["group_names"], d["training_orders"])}
        _CACHE.update(X=d["X"].astype(float), counts=d["counts"].astype(int),
                      y=d["y"].astype(int), meta=meta, orders=orders)
    return _CACHE


def load_split(experiment, length, split, train_size=None):
    """Return (X, counts, y, meta) for one split.

    experiment  "standard" or "matched_tv"
    split       "train", "validation" or "test"
    X       (n, 37) relative frequencies
    counts  (n, 37) raw counts
    y       (n,) labels, 1 = biased
    meta    DataFrame with sequence_id and bias info (NEVER use as features)

    For split="train" the rows follow Arturo's training_orders, so train_size
    takes the nested, balanced subset of that size (100 is inside 500, etc.).
    """
    d = _dataset()
    m = d["meta"]
    if split == "train":
        idx = d["orders"][f"{experiment}_N{length}"]
        if train_size is not None:
            idx = idx[:train_size]
    else:
        idx = np.flatnonzero((m.experiment == experiment).values & (m.length == length).values
                             & (m.split == split).values)
    return d["X"][idx], d["counts"][idx], d["y"][idx], m.iloc[idx].reset_index(drop=True)


# ----------------------------------------------------------------------------
# 2. Metrics
# ----------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, score=None):
    """All metrics with biased = 1 as positive class. Safe on edge cases."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    auc = np.nan
    if score is not None and len(np.unique(y_true)) == 2:
        auc = roc_auc_score(y_true, score)
    return dict(n=len(y_true), accuracy=(tp + tn) / len(y_true), precision=precision,
                recall=recall, f1=f1, fpr=fpr, roc_auc=auc,
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def choose_threshold(y_val, score_val):
    """Threshold that maximizes validation accuracy (classes are balanced, so this
    equals maximizing balanced accuracy / Youden's J). Ties -> the middle candidate.
    Shared so every method can use the same rule."""
    s = np.unique(score_val)
    cands = np.concatenate([[s[0] - 1e-12], (s[:-1] + s[1:]) / 2, [s[-1] + 1e-12]])
    if len(cands) > 2000:  # keep it fast; quantiles are enough
        cands = np.quantile(score_val, np.linspace(0, 1, 2001))
    accs = np.array([((score_val >= t).astype(int) == y_val).mean() for t in cands])
    best = np.flatnonzero(accs == accs.max())
    return float(cands[best[len(best) // 2]])


# ----------------------------------------------------------------------------
# 3. Collect and validate predictions from all methods
# ----------------------------------------------------------------------------
def load_predictions():
    files = sorted(PRED_DIR.glob("*.csv"))
    if not files:
        raise SystemExit(f"No prediction files in {PRED_DIR}")
    frames = []
    for f in files:
        df = pd.read_csv(f)
        missing = set(PRED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"{f.name}: missing columns {sorted(missing)}")
        frames.append(df[PRED_COLUMNS])
        print(f"loaded {f.name}: {df.method.unique().tolist()}  ({len(df)} rows)")
    return pd.concat(frames, ignore_index=True)


def validate(preds, test_meta):
    """Every (method, experiment, length, train_size) group must cover exactly the
    official test ids, with the official labels."""
    problems = []
    for key, g in preds.groupby(["method", "experiment", "seq_length", "train_size"]):
        method, exp, L, _ = key
        ref = test_meta[(test_meta.experiment == exp) & (test_meta.length == L)]
        if set(g.sequence_id) != set(ref.sequence_id) or g.sequence_id.duplicated().any():
            problems.append(f"{key}: test ids differ from official split")
            continue
        merged = g.merge(ref[["sequence_id", "label"]], on="sequence_id")
        if (merged.y_true != merged.label).any():
            problems.append(f"{key}: y_true disagrees with metadata labels")
        if not g.y_pred.isin([0, 1]).all():
            problems.append(f"{key}: y_pred must be 0/1")
    if problems:
        raise ValueError("Prediction checks failed:\n  " + "\n  ".join(problems))
    print("validation passed: all methods use the same test examples and labels")


def all_test_meta():
    m = _dataset()["meta"]
    return m[m.split == "test"].reset_index(drop=True)


# ----------------------------------------------------------------------------
# 4. performance.csv
# ----------------------------------------------------------------------------
def build_performance(preds, test_meta):
    """One row per (method, experiment, length, train_size, condition).

    condition = "all" is the whole test set.
    condition = e.g. "k1_b0.25" is all fair test sequences + biased ones of that
    condition only. FPR is therefore the same as "all"; recall and ROC AUC are the
    meaningful per condition numbers (precision there reflects a 8:1 class ratio).
    """
    df = preds.merge(test_meta[["sequence_id", "bias_type", "strength", "tv_distance"]],
                     on="sequence_id")
    df["condition"] = np.where(df.bias_type == "fair", "fair",
                               df.bias_type + "_b" + df.strength.round(3).astype(str))
    rows = []
    for key, g in df.groupby(["method", "experiment", "seq_length", "train_size"]):
        base = dict(zip(["method", "experiment", "seq_length", "train_size"], key))
        base["threshold"] = g.threshold.iloc[0]
        rows.append({**base, "condition": "all", "bias_type": "all", "strength": np.nan,
                     "tv_distance": np.nan, **compute_metrics(g.y_true, g.y_pred, g.score)})
        fair = g[g.bias_type == "fair"]
        for cond, gc in g[g.bias_type != "fair"].groupby("condition"):
            sub = pd.concat([fair, gc])
            rows.append({**base, "condition": cond, "bias_type": gc.bias_type.iloc[0],
                         "strength": gc.strength.iloc[0], "tv_distance": gc.tv_distance.iloc[0],
                         **compute_metrics(sub.y_true, sub.y_pred, sub.score)})
    perf = pd.DataFrame(rows)
    perf.to_csv(PERF_CSV, index=False, float_format="%.4f")
    print(f"wrote {PERF_CSV} ({len(perf)} rows)")
    return perf


# ----------------------------------------------------------------------------
# 5. Figures
# ----------------------------------------------------------------------------
def _best_train_size(perf):
    """For trained methods use the largest training size; untrained (0) stay as is."""
    out = []
    for m, g in perf.groupby("method"):
        out.append(g[g.train_size == g.train_size.max()])
    return pd.concat(out)


def _style(methods):
    cmap = plt.get_cmap("tab10")
    return {m: cmap(i % 10) for i, m in enumerate(sorted(methods))}


def fig_vs_length(perf, colors):
    p = _best_train_size(perf[(perf.experiment == "standard") & (perf.condition == "all")])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, metric in zip(axes, ["accuracy", "roc_auc", "fpr"]):
        for m, g in p.groupby("method"):
            g = g.sort_values("seq_length")
            ax.plot(g.seq_length, g[metric], "o-", color=colors[m], label=m)
        ax.set_xscale("log"); ax.set_xticks(LENGTHS); ax.set_xticklabels(LENGTHS)
        ax.set_xlabel("Spins per sequence"); ax.set_title(metric.replace("_", " ").upper())
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Performance vs sequence length (standard experiment, largest training size)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "perf_vs_length.png", dpi=150); plt.close(fig)


def fig_vs_strength(perf, colors):
    p = _best_train_size(perf[(perf.experiment == "standard") & (perf.condition != "all")])
    fig, axes = plt.subplots(2, len(LENGTHS), figsize=(18, 7), sharey=True)
    for r, btype in enumerate(["k1", "k5"]):
        for c, L in enumerate(LENGTHS):
            ax = axes[r, c]
            for m, g in p[(p.bias_type == btype) & (p.seq_length == L)].groupby("method"):
                g = g.sort_values("strength")
                ax.plot(g.strength * 100, g.recall, "o-", color=colors[m], label=m)
            ax.set_title(f"{btype.replace('k', 'k = ')}, N = {L}", fontsize=10)
            ax.set_ylim(-0.02, 1.02); ax.grid(alpha=.3)
            if r == 1: ax.set_xlabel("Relative increase (%)")
            if c == 0: ax.set_ylabel("Recall (detection rate)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Detection rate vs bias strength (rows: number of favored outcomes)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "recall_vs_strength.png", dpi=150); plt.close(fig)


def fig_vs_train_size(perf, colors):
    p = perf[(perf.experiment == "standard") & (perf.condition == "all")]
    fig, axes = plt.subplots(1, len(LENGTHS), figsize=(18, 3.8), sharey=True)
    for ax, L in zip(axes, LENGTHS):
        for m, g in p[p.seq_length == L].groupby("method"):
            g = g.sort_values("train_size")
            if (g.train_size == 0).all():  # untrained method: horizontal reference
                ax.axhline(g.roc_auc.iloc[0], color=colors[m], ls="--", label=f"{m} (no training)")
            else:
                ax.plot(g.train_size, g.roc_auc, "o-", color=colors[m], label=m)
        ax.set_xscale("log"); ax.set_title(f"N = {L}"); ax.set_xlabel("Training sequences")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("ROC AUC"); axes[0].legend(fontsize=7)
    fig.suptitle("ROC AUC vs training size (standard experiment)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "auc_vs_train_size.png", dpi=150); plt.close(fig)


def fig_roc(preds, colors, L=500):
    p = preds[(preds.experiment == "standard") & (preds.seq_length == L)]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for m, g in p.groupby("method"):
        g = g[g.train_size == g.train_size.max()]
        fpr, tpr, _ = roc_curve(g.y_true, g.score)
        ax.plot(fpr, tpr, color=colors[m], label=f"{m} (AUC {roc_auc_score(g.y_true, g.score):.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curves, N = {L}, largest training size"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / f"roc_L{L}.png", dpi=150); plt.close(fig)


def fig_confusion(perf, L=500):
    p = _best_train_size(perf[(perf.experiment == "standard") & (perf.condition == "all")
                              & (perf.seq_length == L)])
    methods = sorted(p.method.unique())
    fig, axes = plt.subplots(1, len(methods), figsize=(3.2 * len(methods), 3.2), squeeze=False)
    for ax, m in zip(axes[0], methods):
        r = p[p.method == m].iloc[0]
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["pred fair", "pred biased"]); ax.set_yticks([0, 1], ["fair", "biased"])
        ax.set_title(m, fontsize=9)
    fig.suptitle(f"Confusion matrices, N = {L}")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"confusion_L{L}.png", dpi=150); plt.close(fig)


def fig_matched_tv(perf, colors):
    p = _best_train_size(perf[(perf.experiment == "matched_tv") & (perf.condition != "all")])
    if p.empty:
        return
    fig, axes = plt.subplots(1, len(LENGTHS), figsize=(18, 3.8), sharey=True)
    for ax, L in zip(axes, LENGTHS):
        for m, g in p[p.seq_length == L].groupby("method"):
            for btype, ls in [("k1", "-"), ("k5", "--")]:
                gb = g[g.bias_type == btype].sort_values("tv_distance")
                ax.plot(gb.tv_distance, gb.recall, "o" + ls, color=colors[m],
                        label=f"{m} {btype}" if L == LENGTHS[0] else None)
        ax.set_title(f"N = {L}"); ax.set_xlabel("True TV distance"); ax.grid(alpha=.3)
    axes[0].set_ylabel("Recall"); axes[0].legend(fontsize=6)
    fig.suptitle("Matched TV experiment: same total variation, 1 vs 5 favored outcomes (solid k=1, dashed k=5)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "matched_tv.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------
# 6. Markdown tables for the report
# ----------------------------------------------------------------------------
def bootstrap_auc_ci(y, score, n_boot=1000, seed=42):
    """95% percentile bootstrap interval for ROC AUC, resampling test sequences."""
    rng = np.random.default_rng(seed)
    y, score = np.asarray(y), np.asarray(score)
    aucs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            aucs.append(roc_auc_score(y[i], score[i]))
    return np.percentile(aucs, [2.5, 97.5])


def write_tables(perf, preds):
    out = ["# Summary tables (generated by Evaluation.py)\n"]
    p = _best_train_size(perf[(perf.experiment == "standard") & (perf.condition == "all")])
    for metric in ["accuracy", "roc_auc", "f1", "fpr"]:
        t = p.pivot_table(index="method", columns="seq_length", values=metric)
        out += [f"\n## {metric} by sequence length (standard experiment, largest training size)\n",
                t.to_markdown(floatfmt=".3f")]

    # ROC AUC with 95% bootstrap intervals, so differences can be judged against noise
    cells = {}
    s = preds[preds.experiment == "standard"]
    for (m, L), g in s.groupby(["method", "seq_length"]):
        g = g[g.train_size == g.train_size.max()]
        lo, hi = bootstrap_auc_ci(g.y_true, g.score)
        cells.setdefault(m, {})[L] = f"{roc_auc_score(g.y_true, g.score):.3f} [{lo:.3f}, {hi:.3f}]"
    out += ["\n## ROC AUC with 95% bootstrap interval (standard experiment, largest training size)\n",
            pd.DataFrame(cells).T.to_markdown()]

    for L in [500, 5000]:
        q = _best_train_size(perf[(perf.experiment == "standard") & (perf.condition != "all")
                                  & (perf.seq_length == L)])
        t = q.pivot_table(index="method", columns="condition", values="recall")
        out += [f"\n## Recall per bias condition, N = {L} (125 biased test sequences per condition)\n",
                t.to_markdown(floatfmt=".3f")]
    for L in [500, 1000]:
        r = perf[(perf.experiment == "standard") & (perf.condition == "all") & (perf.seq_length == L)]
        t = r.pivot_table(index="method", columns="train_size", values="roc_auc")
        out += [f"\n## ROC AUC by training size, N = {L} (0 = method without training)\n",
                t.to_markdown(floatfmt=".3f")]
    mt = _best_train_size(perf[(perf.experiment == "matched_tv") & (perf.condition != "all")])
    if not mt.empty:
        mt = mt.assign(col=mt.bias_type + " TV " + mt.tv_distance.round(4).astype(str))
        for L in [1000, 5000]:
            t = mt[mt.seq_length == L].pivot_table(index="method", columns="col", values="recall")
            out += [f"\n## Matched TV experiment, recall, N = {L}\n", t.to_markdown(floatfmt=".3f")]
        t = _best_train_size(perf[(perf.experiment == "matched_tv") & (perf.condition == "all")]) \
            .pivot_table(index="method", columns="seq_length", values="roc_auc")
        out += ["\n## Matched TV experiment, ROC AUC by sequence length\n", t.to_markdown(floatfmt=".3f")]
    (ROOT / "results" / "summary_tables.md").write_text("\n".join(out) + "\n")
    print("wrote results/summary_tables.md")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    preds = load_predictions()
    test_meta = all_test_meta()
    validate(preds, test_meta)
    perf = build_performance(preds, test_meta)
    colors = _style(preds.method.unique())
    fig_vs_length(perf, colors)
    fig_vs_strength(perf, colors)
    fig_vs_train_size(perf, colors)
    fig_roc(preds, colors)
    fig_confusion(perf)
    fig_matched_tv(perf, colors)
    write_tables(perf, preds)
    print(f"figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
