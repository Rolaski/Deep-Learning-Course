"""Datasets, training budgets, and image grids shared by Lab 07 tasks."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np

from deep_learning_course._plots import save

SEED = 42
FASHION_NAMES = ["T-shirt/top", "Spodnie", "Sweter", "Sukienka", "Płaszcz",
                 "Sandał", "Koszula", "Sneaker", "Torba", "Botek"]


@dataclass(frozen=True)
class Budget:
    vae_epochs: int
    short_epochs: int
    gan_epochs: int
    torch_epochs: int
    gan_latent: int
    gan_batch: int
    generated: int


def budget(fast: bool) -> Budget:
    if fast:
        return Budget(vae_epochs=2, short_epochs=1, gan_epochs=2, torch_epochs=1, gan_latent=64, gan_batch=64,
                      generated=1000)
    return Budget(vae_epochs=30, short_epochs=10, gan_epochs=30, torch_epochs=10, gan_latent=128, gan_batch=128,
                  generated=5000)


@dataclass
class Images:
    """Images shaped (n, 28, 28, 1) with labels."""
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def _prepare(dataset, fast, scale) -> Images:
    (x_train, y_train), (x_test, y_test) = dataset.load_data()
    if fast:
        x_train, y_train, x_test, y_test = x_train[:2000], y_train[:2000], x_test[:2000], y_test[:2000]
    return Images(scale(x_train.astype("float32"))[..., None], y_train,
                  scale(x_test.astype("float32"))[..., None], y_test)


@lru_cache(maxsize=2)
def load_mnist(fast: bool = False) -> Images:
    """MNIST in [0, 1] for the sigmoid output of the VAE."""
    return _prepare(keras.datasets.mnist, fast, lambda x: x / 255.0)


@lru_cache(maxsize=2)
def load_fashion(fast: bool = False) -> Images:
    """Fashion-MNIST in [-1, 1] for the tanh output of the GAN generators."""
    return _prepare(keras.datasets.fashion_mnist, fast, lambda x: x / 127.5 - 1.0)


def noise(count: int, dim: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(count, dim)).astype("float32")


def plot_grid(images, rows, columns, output: Path, name: str, show: bool, title: str, limits=(0, 1),
              row_titles=None):
    images = np.asarray(images).reshape(-1, 28, 28)
    _, axes = plt.subplots(rows, columns, figsize=(1.1 * columns, 1.15 * rows + 0.5), squeeze=False)
    for ax, image in zip(axes.flat, images):
        ax.imshow(image, cmap="gray", vmin=limits[0], vmax=limits[1])
        ax.axis("off")
    for ax, label in zip(axes[:, 0], row_titles or []):
        ax.set_title(label, fontsize=8, loc="left")
    plt.suptitle(title)
    save(output, name, show)
