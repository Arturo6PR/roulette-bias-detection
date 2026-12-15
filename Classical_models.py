import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
from Evaluation import (ROOT, PRED_DIR, FIG_DIR, LENGTHS, TRAIN_SIZES,
                        PRED_COLUMNS, load_split, choose_threshold, compute_metrics)

K = 37
EXPERIMENTS = ['standard', 'matched_tv']
GRIDS = {
    'gaussian_nb': [10.0**i for i in range(-9, 1)],
    'logreg_raw': [0.001, 0.01, 0.1, 1, 10, 100, 1000],
    'logreg_lifted': [0.001, 0.01, 0.1, 1, 10, 100, 1000]
}


# Feature preparation

def prepare_features(X_train, X_val, X_test):
    # Keep the original frequency precision.
    X_train = X_train.astype(np.float32)
    X_val = X_val.astype(np.float32)
    X_test = X_test.astype(np.float32)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    p_uniform = 1 / K
    X_train_lifted = (X_train - p_uniform) ** 2
    X_val_lifted = (X_val - p_uniform) ** 2
    X_test_lifted = (X_test - p_uniform) ** 2

    scaler_lifted = StandardScaler()
    X_train_lifted = scaler_lifted.fit_transform(X_train_lifted)
    X_val_lifted = scaler_lifted.transform(X_val_lifted)
    X_test_lifted = scaler_lifted.transform(X_test_lifted)

    return (X_train, X_val, X_test,
            X_train_scaled, X_val_scaled, X_test_scaled,
            X_train_lifted, X_val_lifted, X_test_lifted)


# Gaussian Naive Bayes hyperparameter tuning

def tune_gnb(X_train, y_train, X_val, y_val):
    best_auc = -1
    best_model = None
    best_value = None
    scores = []

    for value in GRIDS['gaussian_nb']:
        model = GaussianNB(var_smoothing=value)
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, probabilities)
        scores.append(auc)

        if auc > best_auc:
            best_auc = auc
            best_model = model
            best_value = value

    return best_model, best_value, best_auc, scores


# Logistic regression hyperparameter tuning

def tune_logistic_regression(X_train, y_train, X_val, y_val):
    best_auc = -1
    best_model = None
    best_value = None
    scores = []

    for value in GRIDS['logreg_raw']:
        model = LogisticRegression(C=value, max_iter=1000)
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, probabilities)
        scores.append(auc)

        if auc > best_auc:
            best_auc = auc
            best_model = model
            best_value = value

    return best_model, best_value, best_auc, scores


# Test evaluation and result storage

def evaluate_model(method, model, X_val, y_val, X_test, y_test,
                   test_metadata, experiment, N, size, parameter,
                   best_value, best_auc, scores,
                   predictions, tuning, selected):
   
    for i in range(len(scores)):
        tuning.append({
            'method': method,
            'experiment': experiment,
            'seq_length': N,
            'train_size': size,
            'hyperparameter': parameter,
            'hyperparameter_value': GRIDS[method][i],
            'val_auc': scores[i]
        })

    validation_scores = model.predict_proba(X_val)[:, 1]
    threshold = choose_threshold(y_val, validation_scores)

    test_scores = model.predict_proba(X_test)[:, 1]
    y_pred = (test_scores >= threshold).astype(int)
    metrics = compute_metrics(y_test, y_pred, test_scores)

    summary = {
        'method': method,
        'experiment': experiment,
        'seq_length': N,
        'train_size': size,
        'hyperparameter': parameter,
        'hyperparameter_value': best_value,
        'threshold': threshold,
        'val_auc': best_auc
    }
    summary.update(metrics)
    selected.append(summary)

    prediction_table = pd.DataFrame({
        'method': method,
        'experiment': experiment,
        'seq_length': N,
        'train_size': size,
        'sequence_id': test_metadata.sequence_id,
        'y_true': y_test,
        'score': test_scores,
        'y_pred': y_pred,
        'threshold': threshold
    })
    predictions.append(prediction_table)

    print(f"{method} | Val AUC={best_auc:.4f} | "
          f"Test AUC={metrics['roc_auc']:.4f} | "
          f"Accuracy={metrics['accuracy']:.4f}")
    return test_scores


def plot_tuning(curves, methods, xlabel, filename):
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in methods:
        scores, best_value, best_auc = curves[method]
        ax.plot(GRIDS[method], scores, 'o-', label=method)
        ax.scatter(best_value, best_auc, color='red', zorder=3)
    ax.set_xscale('log')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Validation ROC AUC')
    ax.set_title('Hyperparameter tuning\nStandard, N=1000, training=10000')
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=300)
    plt.close(fig)


def plot_roc(scores, y):
    fig, ax = plt.subplots(figsize=(7, 6))
    for method, score in scores.items():
        fpr, tpr, _ = roc_curve(y, score)
        ax.plot(fpr, tpr, label=f'{method} (AUC={roc_auc_score(y, score):.4f})')
    ax.plot([0, 1], [0, 1], 'k--', label='Random classifier')
    ax.set_xlabel('False positive rate')
    ax.set_ylabel('True positive rate')
    ax.set_title('Test ROC curves\nStandard, N=1000, training=10000')
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'classical_test_roc.png', dpi=300)
    plt.close(fig)

# Main experimental loop

def main():
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    start = time.time()
    predictions = []
    tuning = []
    selected = []
    number = 0

    for experiment in EXPERIMENTS:
        for N in LENGTHS:
            X_val, _, y_val, _ = load_split(experiment, N, 'validation')
            X_test, _, y_test, test_metadata = load_split(experiment, N, 'test')

            for size in TRAIN_SIZES:
                X_train, _, y_train, _ = load_split(experiment, N, 'train', train_size=size)
                number += 1
                print(f'\n[{number}/50] {experiment} | N={N} | Training={size}')

                (X_train_raw, X_val_raw, X_test_raw,
                 X_train_scaled, X_val_scaled, X_test_scaled,
                 X_train_lifted, X_val_lifted, X_test_lifted) = prepare_features(
                    X_train, X_val, X_test)

                # Gaussian Naive Bayes
                gnb, gnb_value, gnb_auc, gnb_curve = tune_gnb(
                    X_train_raw, y_train, X_val_raw, y_val)
                gnb_scores = evaluate_model(
                    'gaussian_nb', gnb, X_val_raw, y_val, X_test_raw, y_test,
                    test_metadata, experiment, N, size, 'var_smoothing',
                    gnb_value, gnb_auc, gnb_curve, predictions, tuning, selected)

                # Logistic regression on standardized frequencies
                lr, lr_value, lr_auc, lr_curve = tune_logistic_regression(
                    X_train_scaled, y_train, X_val_scaled, y_val)
                lr_scores = evaluate_model(
                    'logreg_raw', lr, X_val_scaled, y_val, X_test_scaled, y_test,
                    test_metadata, experiment, N, size, 'C',
                    lr_value, lr_auc, lr_curve, predictions, tuning, selected)

                # Logistic regression on lifted features
                lifted, lifted_value, lifted_auc, lifted_curve = tune_logistic_regression(
                    X_train_lifted, y_train, X_val_lifted, y_val)
                lifted_scores = evaluate_model(
                    'logreg_lifted', lifted, X_val_lifted, y_val, X_test_lifted, y_test,
                    test_metadata, experiment, N, size, 'C',
                    lifted_value, lifted_auc, lifted_curve, predictions, tuning, selected)

                if experiment == 'standard' and N == 1000 and size == 10000:
                    curves = {
                        'gaussian_nb': (gnb_curve, gnb_value, gnb_auc),
                        'logreg_raw': (lr_curve, lr_value, lr_auc),
                        'logreg_lifted': (lifted_curve, lifted_value, lifted_auc)
                    }
                    test_scores = {
                        'gaussian_nb': gnb_scores,
                        'logreg_raw': lr_scores,
                        'logreg_lifted': lifted_scores
                    }
                    plot_tuning(curves, ['gaussian_nb'], 'var_smoothing', 'classical_gnb_tuning.png')
                    plot_tuning(curves, ['logreg_raw', 'logreg_lifted'], 'C', 'classical_lr_tuning.png')
                    plot_roc(test_scores, y_test)

    pred = pd.concat(predictions, ignore_index=True)[PRED_COLUMNS]
    assert len(pred) == 300000
    assert len(selected) == 150
    assert len(tuning) == 1200
    pred.to_csv(PRED_DIR / 'classical_models.csv', index=False)
    pd.DataFrame(tuning).to_csv(ROOT / 'results' / 'classical_tuning.csv', index=False)
    pd.DataFrame(selected).to_csv(ROOT / 'results' / 'classical_selected.csv', index=False)
    print('\nALL CLASSICAL EXPERIMENTS COMPLETED')
    print('Configurations:', number)
    print('Model results:', len(selected))
    print('Test predictions:', len(pred))
    print('Figures generated: 3')
    print('Predictions saved to:', PRED_DIR / 'classical_models.csv')
    print('Execution time (seconds):', round(time.time() - start, 2))


if __name__ == '__main__':
    main()
