"""Task 4: optimizer comparison (4.1) and the Adam learning rate (4.2)."""

from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np

from deep_learning_course._plots import floats, save
from ._shared import compile_classifier, fashion_mlp, load_fashion

OPTIMIZERS = {
    "SGD lr=0.01": lambda: keras.optimizers.SGD(learning_rate=0.01),
    "SGD+momentum 0.9": lambda: keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    "RMSprop lr=0.001": lambda: keras.optimizers.RMSprop(learning_rate=0.001),
    "Adam lr=0.001": lambda: keras.optimizers.Adam(learning_rate=0.001),
}
LEARNING_RATES = [1e-4, 1e-3, 1e-2, 1e-1]


def train_with(optimizer, data, epochs) -> dict:
    """A fresh, identically initialized 784-128-10 model; a new optimizer instance every time."""
    model = compile_classifier(fashion_mlp([128]), optimizer)
    return model.fit(data.x_train, data.y_train, epochs=epochs, batch_size=128,
                     validation_data=(data.x_val, data.y_val), verbose=0).history


def explain_optimizers(table: dict) -> str:
    ranking = sorted(table, key=lambda name: table[name]["best_val_accuracy"])
    text = (f"Najwolniej uczy się {ranking[0]} (val_accuracy {table[ranking[0]]['best_val_accuracy']:.3f}), "
            f"a najwyższą dokładność ma {ranking[-1]} ({table[ranking[-1]]['best_val_accuracy']:.3f}). ")
    if ranking[0] == "SGD lr=0.01":
        text += ("SGD bez momentum robi mały krok zależny tylko od bieżącego gradientu. Momentum 0.9 sumuje zgodne "
                 "gradienty (krok do 10 razy dłuższy), a RMSprop i Adam skalują krok osobno dla każdej wagi.")
    return text.strip()


def explain_learning_rates(losses: dict[float, list[float]]) -> str:
    """Which Adam learning rate is too small or too large, judged by the training loss (4.2)."""
    best = min(losses, key=lambda rate: losses[rate][-1] if np.isfinite(losses[rate][-1]) else np.inf)
    text = f"Najniższą stratę treningową daje lr = {best:g} ({losses[best][-1]:.3f}). "
    smallest, largest = min(losses), max(losses)
    if smallest < best:
        text += (f"Za mały jest lr = {smallest:g}: strata maleje równo, ale wolno, i po {len(losses[smallest])} epokach "
                 f"wynosi jeszcze {losses[smallest][-1]:.3f}. ")
    if largest > best:
        increases = int(np.sum(~(np.diff(losses[largest]) <= 0)))
        text += (f"Za duży jest lr = {largest:g}: strata zatrzymuje się wysoko ({losses[largest][-1]:.3f})"
                 + (f" i jest niestabilna, bo rośnie w {increases} z {len(losses[largest]) - 1} kolejnych epok." if increases
                    else "."))
    return text.strip()


def _plot(histories, key, ylabel, title, ax):
    for name, history in histories.items():
        ax.plot(np.arange(1, len(history[key]) + 1), history[key], "o-", ms=3, label=name)
    ax.set_xlabel("epoka")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_fashion(fast)
    epochs = 2 if fast else 10
    histories = {}
    for name, factory in OPTIMIZERS.items():
        print(f"Optymalizator {name}...", flush=True)
        histories[name] = train_with(factory(), data, epochs)
    _, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    _plot(histories, "val_loss", "val_loss", "Optymalizatory - strata walidacyjna", ax[0])
    _plot(histories, "val_accuracy", "val_accuracy", "Optymalizatory - dokładność walidacyjna", ax[1])
    save(output, "optimizers", show)
    table = {name: {"best_val_accuracy": max(h["val_accuracy"]),
                    "best_epoch": int(np.argmax(h["val_accuracy"]) + 1),
                    "final_val_loss": h["val_loss"][-1]} for name, h in histories.items()}
    for name, row in table.items():
        print(f"{name:<18} best val_acc {row['best_val_accuracy']:.4f} (epoka {row['best_epoch']})")
    slowest = min(table, key=lambda n: table[n]["best_val_accuracy"])

    rate_histories = {}
    for rate in LEARNING_RATES:
        print(f"Adam lr={rate:g}...", flush=True)
        rate_histories[f"Adam lr={rate:g}"] = train_with(keras.optimizers.Adam(learning_rate=rate), data, epochs)
    _, ax = plt.subplots(figsize=(8, 4.5))
    _plot(rate_histories, "loss", "strata treningowa", "Adam: wpływ learning rate (strata treningowa)", ax)
    ax.set_yscale("log")
    save(output, "learning_rates", show)
    rate_table = {name: {"final_train_loss": h["loss"][-1], "min_train_loss": float(np.nanmin(h["loss"])),
                         "final_val_accuracy": h["val_accuracy"][-1],
                         "diverged": not np.all(np.isfinite(h["loss"]))} for name, h in rate_histories.items()}
    optimizer_conclusion = explain_optimizers(table)
    rate_conclusion = explain_learning_rates({rate: rate_histories[f"Adam lr={rate:g}"]["loss"] for rate in LEARNING_RATES})
    print(optimizer_conclusion)
    print(rate_conclusion)
    return {
        "optimizer_conclusion": optimizer_conclusion, "learning_rate_conclusion": rate_conclusion,
        "optimizers": table, "slowest_optimizer": slowest, "sgd_slowest": slowest == "SGD lr=0.01",
        "learning_rates": rate_table,
        "best_learning_rate": min(rate_table, key=lambda n: rate_table[n]["final_train_loss"]),
        "histories": {name: {k: floats(v) for k, v in h.items()} for name, h in histories.items()},
        "learning_rate_histories": {name: floats(h["loss"]) for name, h in rate_histories.items()},
    }
