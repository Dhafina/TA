# -*- coding: utf-8 -*-
"""Gaussian Naive Bayes with var_smoothing tuning + bootstrap confidence intervals."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


RANDOM_STATE = 42
VAR_SMOOTHING_GRID = [1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6]
N_BOOTSTRAP = 1000
ALPHA = 0.05


def bootstrap_ci(y_true, y_pred, metric_fn, n_bootstrap=1000, alpha=0.05, random_state=42):
    """Hitung bootstrap confidence interval untuk suatu metrik."""
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)

    bootstrap_scores = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        bootstrap_scores[i] = metric_fn(y_true[idx], y_pred[idx])

    lower = np.percentile(bootstrap_scores, 100 * (alpha / 2))
    upper = np.percentile(bootstrap_scores, 100 * (1 - alpha / 2))
    return bootstrap_scores.mean(), lower, upper


def prepare_data(path='data fix.xlsx'):
    df = pd.read_excel(path)

    df.columns = df.columns.str.strip()
    df['Ekskul Wajib'] = df['Ekskul Wajib'].notna().astype(int)

    df = pd.get_dummies(df, columns=['Ekskul Pilihan'])
    exkul_cols = df.filter(like='Ekskul Pilihan_').columns
    df[exkul_cols] = df[exkul_cols].astype(int)

    df['Jumlah Ekskul Pilihan'] = df[exkul_cols].sum(axis=1)
    df.drop(columns=exkul_cols, inplace=True)

    le = LabelEncoder()
    df['Labeling'] = le.fit_transform(df['Labeling'])

    df.drop(
        columns=['Kode Siswa', 'Nama', 'SEMESTER 1', 'SEMESTER 2', 'Sakit', 'Ijin', 'Alpa', 'Total'],
        inplace=True,
    )

    X = df.drop(columns=['Labeling'])
    y = df['Labeling']
    return X, y


def evaluate_hyperparameters(X, y):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results = []
    for i, var_smoothing in enumerate(VAR_SMOOTHING_GRID):
        fold_acc, fold_prec, fold_rec, fold_f1 = [], [], [], []
        all_y_true, all_y_pred = [], []

        for train_index, test_index in skf.split(X, y):
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]

            model = GaussianNB(var_smoothing=var_smoothing)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            fold_acc.append(accuracy_score(y_test, y_pred))
            fold_prec.append(precision_score(y_test, y_pred, zero_division=0))
            fold_rec.append(recall_score(y_test, y_pred, zero_division=0))
            fold_f1.append(f1_score(y_test, y_pred, zero_division=0))

            all_y_true.extend(y_test)
            all_y_pred.extend(y_pred)

        metric_fns = {
            'accuracy': accuracy_score,
            'precision': lambda yt, yp: precision_score(yt, yp, zero_division=0),
            'recall': lambda yt, yp: recall_score(yt, yp, zero_division=0),
            'f1': lambda yt, yp: f1_score(yt, yp, zero_division=0),
        }

        bootstrap_stats = {}
        for metric_name, metric_fn in metric_fns.items():
            bootstrap_stats[metric_name] = bootstrap_ci(
                all_y_true,
                all_y_pred,
                metric_fn,
                n_bootstrap=N_BOOTSTRAP,
                alpha=ALPHA,
                random_state=RANDOM_STATE + i,
            )

        results.append(
            {
                'var_smoothing': var_smoothing,
                'accuracy_mean': np.mean(fold_acc),
                'accuracy_std': np.std(fold_acc),
                'precision_mean': np.mean(fold_prec),
                'precision_std': np.std(fold_prec),
                'recall_mean': np.mean(fold_rec),
                'recall_std': np.std(fold_rec),
                'f1_mean': np.mean(fold_f1),
                'f1_std': np.std(fold_f1),
                'accuracy_ci': bootstrap_stats['accuracy'][1:],
                'precision_ci': bootstrap_stats['precision'][1:],
                'recall_ci': bootstrap_stats['recall'][1:],
                'f1_ci': bootstrap_stats['f1'][1:],
            }
        )

    return pd.DataFrame(results)


def print_results_table(results_df):
    table_df = pd.DataFrame(
        {
            'var_smoothing': results_df['var_smoothing'],
            'accuracy (mean ± std)': results_df.apply(
                lambda r: f"{r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f}", axis=1
            ),
            'precision (mean ± std)': results_df.apply(
                lambda r: f"{r['precision_mean']:.4f} ± {r['precision_std']:.4f}", axis=1
            ),
            'recall (mean ± std)': results_df.apply(
                lambda r: f"{r['recall_mean']:.4f} ± {r['recall_std']:.4f}", axis=1
            ),
            'f1 (mean ± std)': results_df.apply(
                lambda r: f"{r['f1_mean']:.4f} ± {r['f1_std']:.4f}", axis=1
            ),
            'accuracy CI 95%': results_df['accuracy_ci'].apply(lambda ci: f"[{ci[0]:.4f}, {ci[1]:.4f}]"),
        }
    )

    print("\n=== Tabel Perbandingan Hyperparameter GaussianNB ===")
    print(table_df.to_string(index=False))


def plot_accuracy_ci(results_df):
    x = results_df['var_smoothing'].values
    y = results_df['accuracy_mean'].values
    lower = np.array([ci[0] for ci in results_df['accuracy_ci']])
    upper = np.array([ci[1] for ci in results_df['accuracy_ci']])
    yerr = np.vstack((y - lower, upper - y))

    plt.figure(figsize=(10, 5))
    plt.errorbar(x, y, yerr=yerr, fmt='o-', capsize=5)
    plt.xscale('log')
    plt.xlabel('var_smoothing (log scale)')
    plt.ylabel('Accuracy')
    plt.title('Perbandingan Akurasi antar Hyperparameter (Bootstrap CI 95%)')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_best_metric_ci(best_row):
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    means = [best_row[f'{m}_mean'] for m in metrics]
    lowers = np.array([best_row[f'{m}_ci'][0] for m in metrics])
    uppers = np.array([best_row[f'{m}_ci'][1] for m in metrics])
    yerr = np.vstack((np.array(means) - lowers, uppers - np.array(means)))

    plt.figure(figsize=(8, 5))
    plt.bar(metrics, means, yerr=yerr, capsize=6)
    plt.ylim(0, 1.0)
    plt.title(f"Bootstrap CI 95% - Hyperparameter Optimal (var_smoothing={best_row['var_smoothing']})")
    plt.ylabel('Score')
    plt.tight_layout()
    plt.show()


def plot_metric_comparison(results_df):
    x = results_df['var_smoothing'].values
    metric_labels = ['accuracy', 'precision', 'recall', 'f1']

    plt.figure(figsize=(11, 6))
    for metric in metric_labels:
        y = results_df[f'{metric}_mean'].values
        lower = np.array([ci[0] for ci in results_df[f'{metric}_ci']])
        upper = np.array([ci[1] for ci in results_df[f'{metric}_ci']])
        yerr = np.vstack((y - lower, upper - y))
        plt.errorbar(x, y, yerr=yerr, fmt='o-', capsize=4, label=metric)

    plt.xscale('log')
    plt.xlabel('var_smoothing (log scale)')
    plt.ylabel('Score')
    plt.title('Comparison Plot Semua Metrik dengan Error Bars (Bootstrap CI 95%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def main():
    X, y = prepare_data('data fix.xlsx')
    results_df = evaluate_hyperparameters(X, y)

    print_results_table(results_df)

    best_idx = results_df['accuracy_mean'].idxmax()
    best_row = results_df.loc[best_idx]

    print("\n=== Hyperparameter Optimal ===")
    print(f"var_smoothing terbaik: {best_row['var_smoothing']}")
    print(
        f"Accuracy: {best_row['accuracy_mean']:.4f} ± {best_row['accuracy_std']:.4f} "
        f"| CI95% [{best_row['accuracy_ci'][0]:.4f}, {best_row['accuracy_ci'][1]:.4f}]"
    )
    print(
        f"Precision: {best_row['precision_mean']:.4f} ± {best_row['precision_std']:.4f} "
        f"| CI95% [{best_row['precision_ci'][0]:.4f}, {best_row['precision_ci'][1]:.4f}]"
    )
    print(
        f"Recall: {best_row['recall_mean']:.4f} ± {best_row['recall_std']:.4f} "
        f"| CI95% [{best_row['recall_ci'][0]:.4f}, {best_row['recall_ci'][1]:.4f}]"
    )
    print(
        f"F1-score: {best_row['f1_mean']:.4f} ± {best_row['f1_std']:.4f} "
        f"| CI95% [{best_row['f1_ci'][0]:.4f}, {best_row['f1_ci'][1]:.4f}]"
    )

    plot_accuracy_ci(results_df)
    plot_best_metric_ci(best_row)
    plot_metric_comparison(results_df)


if __name__ == '__main__':
    main()
