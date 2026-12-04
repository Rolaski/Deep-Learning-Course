"""Datasets and models shared by Lab 03 tasks."""

from dataclasses import dataclass
from functools import lru_cache

import keras
import numpy as np
from keras import layers
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from deep_learning_course._paths import DATA_DIR

SEED = 42
CLASS_NAMES = ["T-shirt/top", "Spodnie", "Sweter", "Sukienka", "Płaszcz",
               "Sandał", "Koszula", "Sneaker", "Torba", "Botek"]


@dataclass
class Fashion:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


@lru_cache(maxsize=2)
def load_fashion(fast: bool = False) -> Fashion:
    """Fashion-MNIST scaled to [0, 1]; the last 1/6 of the training part is validation."""
    (x_full, y_full), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    if fast:
        x_full, y_full, x_test, y_test = x_full[:2000], y_full[:2000], x_test[:500], y_test[:500]
    x_full, x_test = x_full.astype("float32") / 255.0, x_test.astype("float32") / 255.0
    n_val = len(x_full) // 6
    return Fashion(x_full[:-n_val], y_full[:-n_val], x_full[-n_val:], y_full[-n_val:], x_test, y_test)


@dataclass
class Housing:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    feature_names: list


@lru_cache(maxsize=2)
def load_housing(fast: bool = False) -> Housing:
    """60/20/20 split; StandardScaler is fitted on the training part only."""
    data = fetch_california_housing(data_home=str(DATA_DIR))
    x, y = data.data.astype("float32"), data.target.astype("float32")
    if fast:
        x, y = x[:2000], y[:2000]
    x_tmp, x_test, y_tmp, y_test = train_test_split(x, y, test_size=0.2, random_state=SEED)
    x_train, x_val, y_train, y_val = train_test_split(x_tmp, y_tmp, test_size=0.25, random_state=SEED)
    scaler = StandardScaler().fit(x_train)
    return Housing(scaler.transform(x_train), y_train, scaler.transform(x_val), y_val,
                   scaler.transform(x_test), y_test, list(data.feature_names))


def fashion_mlp(hidden: list[int], name: str | None = None) -> keras.Sequential:
    keras.utils.set_random_seed(SEED)
    model = keras.Sequential([keras.Input(shape=(28, 28)), layers.Flatten()], name=name)
    for width in hidden:
        model.add(layers.Dense(width, activation="relu"))
    model.add(layers.Dense(10, activation="softmax"))
    return model


def regression_mlp() -> keras.Sequential:
    keras.utils.set_random_seed(SEED)
    return keras.Sequential([keras.Input(shape=(8,)), layers.Dense(64, activation="relu"),
                             layers.Dense(64, activation="relu"), layers.Dense(1)])


def compile_classifier(model, optimizer=None):
    model.compile(optimizer=optimizer or keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def dense_parameters(sizes: list[int]) -> int:
    return sum((n_in + 1) * n_out for n_in, n_out in zip(sizes[:-1], sizes[1:]))


def best_epoch(history: dict, key: str = "val_loss", mode: str = "min") -> int:
    values = np.asarray(history[key], dtype=float)
    return int((np.nanargmin(values) if mode == "min" else np.nanargmax(values)) + 1)
