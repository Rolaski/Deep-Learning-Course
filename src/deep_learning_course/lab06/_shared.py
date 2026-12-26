"""MNIST, reconstruction errors, and plots shared by Lab 06 tasks."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np

from deep_learning_course._plots import save

SEED, BATCH = 42, 256


def main_epochs(fast: bool) -> int:
    return 2 if fast else 20


def short_epochs(fast: bool) -> int:
    """Epochs for loops that train many models."""
    return 1 if fast else 10


@dataclass
class Digits:
    """MNIST in [0, 1] flattened to 784 features; labels are used only for LDA, evaluation, and plots."""
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    n_plot: int  # test points used in 2D plots and clustering

    @property
    def x_plot(self):
        return self.x_test[:self.n_plot]

    @property
    def y_plot(self):
        return self.y_test[:self.n_plot]


@lru_cache(maxsize=2)
def load_digits(fast: bool = False) -> Digits:
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    if fast:
        x_train, y_train, x_test, y_test = x_train[:2000], y_train[:2000], x_test[:500], y_test[:500]
    x_train, x_test = (x.reshape(len(x), -1).astype("float32") / 255.0 for x in (x_train, x_test))
    return Digits(x_train, y_train, x_test, y_test, 500 if fast else 5000)


def mse_per_sample(x, reconstruction) -> np.ndarray:
    x, reconstruction = (np.asarray(a).reshape(len(a), -1) for a in (x, reconstruction))
    return np.mean((x - reconstruction)**2, axis=1)


def mean_mse(x, reconstruction) -> float:
    return float(mse_per_sample(x, reconstruction).mean())


def early_stopping():
    return [keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]


def plot_images(rows: dict, output: Path, name: str, show: bool, title: str, count: int = 10):
    """One labelled row of 28x28 images for every {row title: images} entry."""
    _, axes = plt.subplots(len(rows), count, figsize=(1.2 * count, 1.4 * len(rows)), squeeze=False)
    for axis_row, (label, images) in zip(axes, rows.items()):
        for ax, image in zip(axis_row, images):
            ax.imshow(np.asarray(image).reshape(28, 28), cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
        axis_row[0].set_title(label, fontsize=8, loc="left")
    plt.suptitle(title)
    save(output, name, show)


def scatter_2d(z, y, title, ax):
    points = ax.scatter(z[:, 0], z[:, 1], c=y, cmap="tab10", s=4, alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel("wymiar 1")
    ax.set_ylabel("wymiar 2")
    ax.legend(*points.legend_elements(), title="cyfra", fontsize=7, loc="best")


def plot_losses(history: dict, output: Path, name: str, show: bool, title: str, ylabel: str = "BCE"):
    epochs = np.arange(1, len(history["loss"]) + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, history["loss"], "o-", ms=3, label="train")
    plt.plot(epochs, history["val_loss"], "s-", ms=3, label="walidacja")
    plt.xlabel("epoka")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    save(output, name, show)
