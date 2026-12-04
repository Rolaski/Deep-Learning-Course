"""Task 5: deliberate overfitting and its treatment - Dropout, L2 (5.1), BatchNorm (5.2)."""

from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
from keras import layers

from deep_learning_course._plots import floats, plot_history, save
from ._shared import SEED, load_fashion

HYPOTHESIS = ("BatchNorm przyspieszy trening, ale słabiej ograniczy przeuczenie (lukę train-val) "
              "niż Dropout; Dropout i L2 zmniejszą rosnącą część val_loss względem modelu bez regularyzacji.")


def build_regularized(dropout: float = 0.0, l2: float = 0.0, batchnorm: bool = False) -> keras.Sequential:
    """784 -> 3 x 512 -> 10 with optional Dense -> BatchNorm -> ReLU -> Dropout blocks."""
    keras.utils.set_random_seed(SEED)
    model = keras.Sequential([keras.Input(shape=(28, 28)), layers.Flatten()])
    regularizer = keras.regularizers.l2(l2) if l2 > 0 else None
    for _ in range(3):
        if batchnorm:
            model.add(layers.Dense(512, kernel_regularizer=regularizer))
            model.add(layers.BatchNormalization())
            model.add(layers.Activation("relu"))
        else:
            model.add(layers.Dense(512, activation="relu", kernel_regularizer=regularizer))
        if dropout > 0:
            model.add(layers.Dropout(dropout))
    model.add(layers.Dense(10, activation="softmax"))
    return model


def small_training_set(fast: bool):
    data = load_fashion(fast)
    n = 500 if fast else 1000
    return data, data.x_train[:n], data.y_train[:n]


def train_regularized(model, fast: bool, epochs: int | None = None) -> dict:
    data, x_small, y_small = small_training_set(fast)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model.fit(x_small, y_small, epochs=epochs or (3 if fast else 60), batch_size=64,
                     validation_data=(data.x_val, data.y_val), verbose=0).history


def summary(history: dict) -> dict:
    val_loss = np.asarray(history["val_loss"])
    return {
        "best_val_accuracy": max(history["val_accuracy"]),
        "final_val_accuracy": history["val_accuracy"][-1],
        "final_gap": history["accuracy"][-1] - history["val_accuracy"][-1],
        "min_val_loss": float(val_loss.min()), "min_val_loss_epoch": int(val_loss.argmin() + 1),
        "val_loss_rise": float(val_loss[-1] - val_loss.min()),
    }


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    variants = {
        "bez regularyzacji": {},
        "Dropout 0.5": {"dropout": 0.5},
        "L2 1e-3": {"l2": 1e-3},
        "BatchNorm": {"batchnorm": True},
        "BatchNorm + Dropout 0.3": {"batchnorm": True, "dropout": 0.3},
    }
    print(f"Hipoteza: {HYPOTHESIS}")
    histories = {}
    for name, options in variants.items():
        model = build_regularized(**options)
        print(f"Wariant {name} ({model.count_params()} parametrów)...", flush=True)
        histories[name] = train_regularized(model, fast)
    plot_history(histories["bez regularyzacji"], output, "overfit_history", show,
                 title="Bez regularyzacji (mały zbiór)")

    plt.figure(figsize=(9, 5))
    for name, history in histories.items():
        plt.plot(np.arange(1, len(history["val_loss"]) + 1), history["val_loss"], label=name)
    plt.xlabel("epoka")
    plt.ylabel("val_loss")
    plt.title("Regularyzacja - strata walidacyjna")
    plt.legend()
    plt.grid(alpha=0.3)
    save(output, "regularization_val_loss", show)

    table = {name: summary(history) for name, history in histories.items()}
    print(f"{'wariant':<26}{'best val':>10}{'last val':>10}{'luka':>8}{'wzrost val_loss':>17}")
    for name, row in table.items():
        print(f"{name:<26}{row['best_val_accuracy']:>10.4f}{row['final_val_accuracy']:>10.4f}"
              f"{row['final_gap']:>8.3f}{row['val_loss_rise']:>17.3f}")
    base = table["bez regularyzacji"]
    return {
        "hypothesis": HYPOTHESIS, "table": table,
        "dropout_and_l2_reduce_val_loss_rise": all(
            table[n]["val_loss_rise"] < base["val_loss_rise"] for n in ["Dropout 0.5", "L2 1e-3"]),
        "dropout_and_l2_reduce_gap": all(table[n]["final_gap"] < base["final_gap"] for n in ["Dropout 0.5", "L2 1e-3"]),
        "batchnorm_gap_larger_than_dropout": table["BatchNorm"]["final_gap"] > table["Dropout 0.5"]["final_gap"],
        "histories": {name: {k: floats(v) for k, v in h.items()} for name, h in histories.items()},
    }
