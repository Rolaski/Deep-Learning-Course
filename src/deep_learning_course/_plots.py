"""Plot saving, learning curves, and confusion matrices shared by Lab 02 and later labs."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix


def save(output: Path, name: str, show: bool):
    plt.tight_layout()
    plt.savefig(output / f"{name}.png", dpi=140)
    if show:
        plt.show()
    plt.close("all")


def history_dict(history) -> dict:
    return history.history if hasattr(history, "history") else history


def plot_history(history, output: Path, name: str, show: bool, metric="accuracy", title=""):
    """Training vs validation loss and one metric, as in the course notebooks."""
    h = history_dict(history)
    epochs = np.arange(1, len(h["loss"]) + 1)
    _, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key in zip(axes, ["loss", metric]):
        if key not in h:
            ax.axis("off")
            continue
        ax.plot(epochs, h[key], "o-", ms=3, label="train")
        if f"val_{key}" in h:
            ax.plot(epochs, h[f"val_{key}"], "s-", ms=3, label="walidacja")
        ax.set_xlabel("epoka")
        ax.set_ylabel(key)
        ax.set_title(f"{title} - {key}")
        ax.legend()
        ax.grid(alpha=0.3)
    save(output, name, show)


def plot_confusion(y_true, y_pred, names, output: Path, name: str, show: bool, title: str) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred, labels=range(len(names)))
    _, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("klasa przewidziana")
    ax.set_ylabel("klasa prawdziwa")
    ax.set_title(title)
    plt.colorbar(image, ax=ax, label="liczba próbek")
    save(output, name, show)
    return cm


def most_confused(cm: np.ndarray, names, count: int = 1) -> list[dict]:
    """Largest off-diagonal entries of a confusion matrix."""
    off = cm.copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(off, axis=None)[::-1][:count]
    pairs = []
    for flat in order:
        i, j = np.unravel_index(flat, off.shape)
        pairs.append({"true": names[i], "predicted": names[j], "count": int(off[i, j])})
    return pairs


def floats(values) -> list[float]:
    return [float(v) for v in values]
