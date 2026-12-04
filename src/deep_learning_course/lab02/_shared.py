"""Datasets, activation functions, and decision-boundary plots shared by Lab 02 tasks."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

SEED = 42
X_XOR = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y_XOR = np.array([0, 1, 1, 0])


def noisy_xor(seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return np.repeat(X_XOR, 100, axis=0) + rng.normal(scale=0.15, size=(400, 2)), np.repeat(Y_XOR, 100)


def moons_split(fast: bool):
    """make_moons (noise 0.2) with a stratified 75/25 train/validation split."""
    x, y = make_moons(n_samples=300 if fast else 1000, noise=0.2, random_state=SEED)
    return train_test_split(x.astype(np.float32), y, test_size=0.25, random_state=SEED, stratify=y)


def keras_epochs(fast: bool) -> int:
    return 5 if fast else 150


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def relu(z):
    return np.maximum(0.0, z)


def leaky_relu(z, alpha=0.1):
    return np.where(z > 0, z, alpha * z)


def gelu(z):
    return 0.5 * z * (1.0 + erf(z / np.sqrt(2.0)))


ACTIVATIONS = {"sigmoid": sigmoid, "tanh": np.tanh, "ReLU": relu, "LeakyReLU (0.1)": leaky_relu, "GELU": gelu}


def plot_boundary(predict_fn, x, y, ax=None, title="", resolution=200, multiclass=False):
    """Decision boundary of a 2D classifier; predict_fn returns p(class 1) or class labels."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.5))
    margin = 0.5
    x_min, x_max = x[:, 0].min() - margin, x[:, 0].max() + margin
    y_min, y_max = x[:, 1].min() - margin, x[:, 1].max() + margin
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution), np.linspace(y_min, y_max, resolution))
    grid = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)
    z = np.asarray(predict_fn(grid), dtype=float).reshape(xx.shape)
    if multiclass:
        k = int(max(z.max(), y.max())) + 1
        ax.contourf(xx, yy, z, levels=np.arange(k + 1) - 0.5, cmap="tab10", vmin=0, vmax=9, alpha=0.3)
        colors = plt.cm.tab10(np.arange(k))
    else:
        ax.contourf(xx, yy, z, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.45)
        if z.min() < 0.5 < z.max():
            ax.contour(xx, yy, z, levels=[0.5], colors="k", linewidths=1.5)
        colors = ["tab:blue", "tab:red"]
    for label in np.unique(y):
        mask = y == label
        ax.scatter(x[mask, 0], x[mask, 1], color=colors[int(label)], edgecolors="k", s=18,
                   label=f"klasa {int(label)}")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_title(title)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.legend(fontsize=8, loc="best")
    return ax
