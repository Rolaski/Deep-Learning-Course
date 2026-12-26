"""Datasets, computation budgets, and table printing shared by Lab 05 tasks."""

import random
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from sklearn.datasets import fetch_california_housing, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from deep_learning_course._paths import DATA_DIR

SEED = 42


@dataclass(frozen=True)
class Budget:
    max_epochs: int
    patience: int
    demo_epochs: int
    regression_epochs: int
    folds: int
    repeats: int
    search_iterations: int
    bootstrap: int
    permutations: int
    trees: int


def budget(fast: bool) -> Budget:
    if fast:
        return Budget(max_epochs=30, patience=5, demo_epochs=15, regression_epochs=15, folds=3, repeats=1,
                      search_iterations=3, bootstrap=200, permutations=3, trees=50)
    return Budget(max_epochs=300, patience=20, demo_epochs=150, regression_epochs=200, folds=5, repeats=3,
                  search_iterations=15, bootstrap=2000, permutations=20, trees=300)


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class Tabular:
    """Raw 60/20/20 split; dev = train + val and the scaler is fitted on the training part only."""
    x_dev: np.ndarray
    y_dev: np.ndarray
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    feature_names: list

    def scaled(self, part: str) -> np.ndarray:
        return self.scaler.transform(getattr(self, f"x_{part}"))


def _split(x, y, names, stratify: bool) -> Tabular:
    x_dev, x_test, y_dev, y_test = train_test_split(x, y, test_size=0.2, random_state=SEED,
                                                    stratify=y if stratify else None)
    x_train, x_val, y_train, y_val = train_test_split(x_dev, y_dev, test_size=0.25, random_state=SEED,
                                                      stratify=y_dev if stratify else None)
    return Tabular(x_dev, y_dev, x_train, y_train, x_val, y_val, x_test, y_test,
                   StandardScaler().fit(x_train), [str(n) for n in names])


@lru_cache(maxsize=1)
def load_cancer() -> Tabular:
    """Breast Cancer Wisconsin recoded so that 1 = malignant (sklearn uses 0 = malignant)."""
    data = load_breast_cancer()
    return _split(data.data, 1 - data.target, data.feature_names, stratify=True)


@lru_cache(maxsize=2)
def load_housing(fast: bool = False) -> Tabular:
    data = fetch_california_housing(data_home=str(DATA_DIR))
    x, y = data.data, data.target
    if fast:
        index = np.random.default_rng(SEED).choice(len(x), 2000, replace=False)
        x, y = x[index], y[index]
    return _split(x, y, data.feature_names, stratify=False)


def print_table(table: dict, digits: int = 4):
    """Print {row name: {column: value}} with aligned columns."""
    columns = list(next(iter(table.values())))
    width = max(len(str(name)) for name in table) + 2
    print(" " * width + "".join(f"{c:>{max(len(c), digits + 4) + 2}}" for c in columns))
    for name, row in table.items():
        print(f"{name:<{width}}" + "".join(f"{row[c]:>{max(len(c), digits + 4) + 2}.{digits}f}" for c in columns))
