"""Task 5: cross-validation of the network, corrected confidence intervals, and comparison with LogReg (6.1)."""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from deep_learning_course._plots import floats, save
from ._shared import SEED, budget, load_cancer, set_seed
from .task01 import DEVICE, MLP, TabularDataset, fit, predict_proba, train_cancer_mlp

HYPOTHESIS = "MLP ma wyższe ROC-AUC niż regresja logistyczna na zbiorze Breast Cancer."


def fit_network(x, y, hidden=(64, 32), dropout=0.2, learning_rate=1e-3, weight_decay=1e-4, batch_size=32,
                max_epochs=300, patience=20, val_fraction=0.15, seed=SEED):
    """Train on standardized data; early stopping uses an inner split of the given training data."""
    set_seed(seed)
    x_train, x_stop, y_train, y_stop = train_test_split(x, y, test_size=val_fraction, stratify=y, random_state=seed)
    model = MLP(x.shape[1], hidden, dropout).to(DEVICE)
    return fit(model, DataLoader(TabularDataset(x_train, y_train), batch_size=batch_size, shuffle=True),
               DataLoader(TabularDataset(x_stop, y_stop), batch_size=1024), nn.BCEWithLogitsLoss(),
               learning_rate, weight_decay, max_epochs, patience)


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """The PyTorch MLP as a scikit-learn estimator for Pipeline, cross-validation, and permutation importance."""

    def __init__(self, hidden=(64, 32), dropout=0.2, learning_rate=1e-3, weight_decay=1e-4, batch_size=32,
                 max_epochs=300, patience=20, val_fraction=0.15, random_state=SEED):
        # scikit-learn's clone() requires __init__ to only store its arguments.
        self.hidden = hidden
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.random_state = random_state

    def fit(self, x, y):
        x, y = np.asarray(x, dtype=np.float32), np.asarray(y)
        self.classes_, encoded = np.unique(y, return_inverse=True)
        self.model_, self.history_ = fit_network(
            x, encoded, self.hidden, self.dropout, self.learning_rate, self.weight_decay, self.batch_size,
            self.max_epochs, self.patience, self.val_fraction, self.random_state)
        return self

    def predict_proba(self, x):
        p = predict_proba(self.model_, x)
        return np.column_stack([1 - p, p])

    def predict(self, x):
        return self.classes_[(self.predict_proba(x)[:, 1] >= 0.5).astype(int)]


def network_pipeline(fast: bool, **parameters):
    limits = budget(fast)
    return make_pipeline(StandardScaler(), TorchMLPClassifier(max_epochs=limits.max_epochs, patience=limits.patience,
                                                              **parameters))


def bootstrap_ci(y, p, metric, repeats: int, seed: int = SEED):
    """Percentile 95% interval of a metric over resampled test observations."""
    rng, y, values = np.random.default_rng(seed), np.asarray(y), []
    for _ in range(repeats):
        index = rng.integers(0, len(y), len(y))
        if len(np.unique(y[index])) == 2:  # AUC needs both classes
            values.append(metric(y[index], p[index]))
    low, high = np.percentile(values, [2.5, 97.5])
    return (float(low), float(high)), np.array(values)


def fold_intervals(scores, n_test: float, n_train: float, level: float = 0.95) -> dict:
    """Mean of fold scores with the naive and the Nadeau-Bengio corrected t intervals."""
    scores = np.asarray(scores, dtype=float)
    count, variance, mean = len(scores), scores.var(ddof=1), float(scores.mean())
    quantile = stats.t.ppf(0.5 + level / 2, count - 1)
    naive = quantile * math.sqrt(variance / count)
    corrected = quantile * math.sqrt((1 / count + n_test / n_train) * variance)
    return {"mean": mean, "naive": [mean - naive, mean + naive], "corrected": [mean - corrected, mean + corrected]}


def manual_cv(data, fast: bool) -> list[dict]:
    """Cross-validation without Pipeline: scaling, early stopping, and both models inside every fold."""
    limits, rows = budget(fast), []
    folds = StratifiedKFold(limits.folds, shuffle=True, random_state=SEED)
    for number, (train, test) in enumerate(folds.split(data.x_dev, data.y_dev), start=1):
        x_train, y_train, y_test = data.x_dev[train], data.y_dev[train], data.y_dev[test]
        scaler = StandardScaler().fit(x_train)
        network, _ = fit_network(scaler.transform(x_train), y_train, max_epochs=limits.max_epochs,
                                 patience=limits.patience)
        p_network = predict_proba(network, scaler.transform(data.x_dev[test]))
        logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(x_train, y_train)
        p_logistic = logistic.predict_proba(data.x_dev[test])[:, 1]
        rows.append({"fold": number, "n_train": len(train), "n_test": len(test),
                     "MLP": float(roc_auc_score(y_test, p_network)),
                     "LogReg": float(roc_auc_score(y_test, p_logistic))})
    return rows


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data, limits = load_cancer(), budget(fast)
    print("Powtórzona CV sieci w pipeline...", flush=True)
    folds = RepeatedStratifiedKFold(n_splits=limits.folds, n_repeats=limits.repeats, random_state=SEED)
    scoring = ["roc_auc", "average_precision", "balanced_accuracy"]
    scores = cross_validate(network_pipeline(fast), data.x_dev, data.y_dev, cv=folds, scoring=scoring)
    repeated = {name: {"mean": float(scores[f"test_{name}"].mean()),
                       "std": float(scores[f"test_{name}"].std(ddof=1))}
                for name in scoring}
    for name, row in repeated.items():
        print(f"{name:<18} {row['mean']:.4f} ± {row['std']:.4f} (SD)")

    network, _ = train_cancer_mlp(data, fast)
    p_test = predict_proba(network, data.scaled("test"))
    test_auc = float(roc_auc_score(data.y_test, p_test))
    interval, samples = bootstrap_ci(data.y_test, p_test, roc_auc_score, limits.bootstrap)
    print(f"MLP test ROC-AUC {test_auc:.4f}, 95% CI bootstrap [{interval[0]:.4f}, {interval[1]:.4f}]")
    plt.figure(figsize=(6, 3.5))
    plt.hist(samples, bins=40, color="slategray")
    for value, label in zip(interval, ["2.5%", "97.5%"]):
        plt.axvline(value, color="r", ls="--", label=label)
    plt.xlabel("ROC-AUC w próbie bootstrap")
    plt.ylabel("liczność")
    plt.title("Rozkład bootstrap ROC-AUC (test)")
    plt.legend()
    save(output, "bootstrap_auc", show)

    print(f"Hipoteza: {HYPOTHESIS}")
    rows = manual_cv(data, fast)
    print(f"{'fold':>4}{'MLP':>9}{'LogReg':>9}{'różnica':>10}")
    for row in rows:
        print(f"{row['fold']:>4}{row['MLP']:>9.4f}{row['LogReg']:>9.4f}{row['MLP'] - row['LogReg']:>+10.4f}")
    n_test, n_train = (float(np.mean([row[key] for row in rows])) for key in ("n_test", "n_train"))
    network_ci = fold_intervals([row["MLP"] for row in rows], n_test, n_train)
    difference = fold_intervals([row["MLP"] - row["LogReg"] for row in rows], n_test, n_train)
    clipped = floats(np.clip(network_ci["corrected"], 0, 1))
    low, high = difference["corrected"]
    contains_zero = low <= 0 <= high
    print(f"MLP: średnia {network_ci['mean']:.4f}, CI naiwny {np.round(network_ci['naive'], 4)}, "
          f"skorygowany {np.round(network_ci['corrected'], 4)}")
    print(f"MLP - LogReg: {difference['mean']:+.4f}, CI skorygowany [{low:+.4f}, {high:+.4f}]")
    if contains_zero:
        conclusion = "Przedział różnicy zawiera 0 - dane nie potwierdzają hipotezy, że MLP jest lepszy od LogReg."
    elif low > 0:
        conclusion = "Cały przedział różnicy leży powyżej 0 - dane wspierają hipotezę, że MLP jest lepszy od LogReg."
    else:
        conclusion = "Cały przedział różnicy leży poniżej 0 - MLP jest gorszy od LogReg, hipoteza odrzucona."
    print(conclusion)

    numbers = [row["fold"] for row in rows]
    plt.figure(figsize=(6.5, 4))
    for name, style in [("MLP", "o-"), ("LogReg", "s-")]:
        plt.plot(numbers, [row[name] for row in rows], style, label=name)
    plt.xticks(numbers)
    plt.xlabel("fold")
    plt.ylabel("ROC-AUC")
    plt.title("MLP i regresja logistyczna na tych samych foldach")
    plt.legend()
    plt.grid(alpha=0.3)
    save(output, "paired_folds", show)
    return {
        "repeated_cv": repeated, "repeated_cv_fits": len(scores["test_roc_auc"]),
        "test_auc": test_auc, "test_auc_bootstrap_ci": list(interval),
        "folds": rows, "mlp_auc": network_ci, "mlp_auc_corrected_clipped": clipped,
        "interval_exceeds_one": network_ci["corrected"][1] > 1,
        "difference": difference, "difference_interval_contains_zero": contains_zero,
        "hypothesis": HYPOTHESIS, "conclusion": conclusion,
    }
