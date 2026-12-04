"""Datasets, augmentation, and training helpers shared by Lab 04 tasks."""

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import keras
import numpy as np
from keras import layers

SEED = 42
FASHION_NAMES = ["T-shirt/top", "Spodnie", "Sweter", "Sukienka", "Płaszcz",
                 "Sandał", "Koszula", "Sneaker", "Torba", "Botek"]
CIFAR_NAMES = ["samolot", "samochód", "ptak", "kot", "jeleń", "pies", "żaba", "koń", "statek", "ciężarówka"]


@dataclass
class Split:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


@lru_cache(maxsize=2)
def load_fashion(fast: bool = False) -> Split:
    """Fashion-MNIST in [0, 1] with a channel axis; the last 1/6 of training data is validation."""
    (x_full, y_full), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    if fast:
        x_full, y_full, x_test, y_test = x_full[:2000], y_full[:2000], x_test[:500], y_test[:500]
    x_full = (x_full.astype("float32") / 255.0)[..., None]
    x_test = (x_test.astype("float32") / 255.0)[..., None]
    n_val = len(x_full) // 6
    return Split(x_full[:-n_val], y_full[:-n_val], x_full[-n_val:], y_full[-n_val:], x_test, y_test)


@lru_cache(maxsize=2)
def load_cifar_raw(fast: bool = False):
    """Raw uint8 CIFAR-10 (kept for transfer learning) with flattened labels."""
    (x_full, y_full), (x_test, y_test) = keras.datasets.cifar10.load_data()
    y_full, y_test = y_full.ravel(), y_test.ravel()
    if fast:
        x_full, y_full, x_test, y_test = x_full[:2000], y_full[:2000], x_test[:500], y_test[:500]
    return x_full, y_full, x_test, y_test


@lru_cache(maxsize=2)
def load_cifar(fast: bool = False) -> Split:
    """CIFAR-10 in [0, 1]; the last 1/10 of training data is validation."""
    x_full, y_full, x_test, y_test = load_cifar_raw(fast)
    x_full, x_test = x_full.astype("float32") / 255.0, x_test.astype("float32") / 255.0
    n_val = len(x_full) // 10
    return Split(x_full[:-n_val], y_full[:-n_val], x_full[-n_val:], y_full[-n_val:], x_test, y_test)


def augmentation() -> keras.Sequential:
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
    ], name="augmentacja")


def cifar_callbacks():
    return [keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)]


def compile_and_fit(model, data: Split, epochs: int, batch_size: int = 128, callbacks=None, learning_rate=1e-3):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    start = perf_counter()
    history = model.fit(data.x_train, data.y_train, epochs=epochs, batch_size=batch_size,
                        validation_data=(data.x_val, data.y_val), callbacks=callbacks or [], verbose=2)
    seconds = perf_counter() - start
    test_accuracy = model.evaluate(data.x_test, data.y_test, verbose=0)[1]
    return history.history, seconds, test_accuracy
