"""Task 4: Keras MLP with Sequential API, parameter counting (4.1), and Functional API (4.2)."""

from pathlib import Path
from time import perf_counter

import keras
import matplotlib.pyplot as plt
import numpy as np
from keras import layers
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split

from deep_learning_course._plots import floats, save
from ._shared import SEED, keras_epochs, moons_split, plot_boundary


def parameter_count(sizes: list[int]) -> tuple[list[int], int]:
    """Parameters of consecutive dense layers: (n_in + 1) * n_out each."""
    per_layer = [(n_in + 1) * n_out for n_in, n_out in zip(sizes[:-1], sizes[1:])]
    return per_layer, sum(per_layer)


def sequential_mlp(sizes: list[int], name: str) -> keras.Sequential:
    model = keras.Sequential([keras.Input(shape=(sizes[0],))], name=name)
    for index, width in enumerate(sizes[1:-1], start=1):
        model.add(layers.Dense(width, activation="relu", name=f"ukryta_{index}"))
    model.add(layers.Dense(sizes[-1], activation="sigmoid", name="wyjscie"))
    return model


def train_moons_sequential(fast: bool):
    """The notebook's 2-16-16-1 Sequential model on make_moons (also the PyTorch reference)."""
    x_tr, x_va, y_tr, y_va = moons_split(fast)
    keras.utils.set_random_seed(SEED)
    model = sequential_mlp([2, 16, 16, 1], "mlp_sequential")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.01), loss="binary_crossentropy",
                  metrics=["accuracy"])
    start = perf_counter()
    history = model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=keras_epochs(fast),
                        batch_size=32, verbose=0)
    return model, history.history, perf_counter() - start


def functional_skip_demo() -> keras.Model:
    inputs = keras.Input(shape=(2,), name="wejscie")
    h1 = layers.Dense(32, activation="relu", name="ukryta_1")(inputs)
    h2 = layers.Dense(32, activation="relu", name="ukryta_2")(h1)
    merged = layers.Concatenate(name="skip")([inputs, h2])
    outputs = layers.Dense(1, activation="sigmoid", name="wyjscie")(merged)
    return keras.Model(inputs=inputs, outputs=outputs, name="mlp_functional_skip")


def functional_circles_model() -> keras.Model:
    inputs = keras.Input(shape=(2,))
    x = layers.Dense(16, activation="tanh")(inputs)
    x = layers.Dense(8, activation="tanh")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs, name="mlp_circles")


def _curves(ax, history, key, title, ylabel):
    ax.plot(history[key], label="train")
    ax.plot(history[f"val_{key}"], label="walidacja")
    ax.set_title(title)
    ax.set_xlabel("epoka")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.3)


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    x_tr, x_va, y_tr, y_va = moons_split(fast)
    model, history, seconds = train_moons_sequential(fast)
    val_loss, val_acc = model.evaluate(x_va, y_va, verbose=0)
    print(f"Sequential make_moons: val loss {val_loss:.4f}, val acc {val_acc:.4f}, czas {seconds:.1f} s")
    _, ax = plt.subplots(1, 3, figsize=(17, 4.3))
    _curves(ax[0], history, "loss", "Krzywe uczenia - strata BCE", "BCE")
    _curves(ax[1], history, "accuracy", "Krzywe uczenia - dokładność", "accuracy")
    plot_boundary(lambda p: model.predict(p, verbose=0, batch_size=4096).ravel(), x_va, y_va, ax=ax[2],
                  title=f"Keras Sequential (val acc = {val_acc:.3f})")
    save(output, "keras_sequential_moons", show)

    large = sequential_mlp([2, 64, 32, 8, 1], "mlp_duzy")
    counts = {
        "mlp_sequential": {"manual": parameter_count([2, 16, 16, 1]),
                           "keras": [[layer.count_params() for layer in model.layers], model.count_params()]},
        "mlp_duzy": {"manual": parameter_count([2, 64, 32, 8, 1]),
                     "keras": [[layer.count_params() for layer in large.layers], large.count_params()]},
    }
    counts_match = all(list(c["manual"][0]) == c["keras"][0] and c["manual"][1] == c["keras"][1]
                       for c in counts.values())
    dense_512_on_28x28 = parameter_count([28 * 28, 512])[1]
    skip = functional_skip_demo()

    x_c, y_c = make_circles(n_samples=300 if fast else 1000, noise=0.1, factor=0.5, random_state=SEED)
    xc_tr, xc_va, yc_tr, yc_va = train_test_split(x_c.astype(np.float32), y_c, test_size=0.25,
                                                  random_state=SEED, stratify=y_c)
    keras.utils.set_random_seed(SEED)
    circles = functional_circles_model()
    circles.compile(optimizer=keras.optimizers.Adam(learning_rate=0.01), loss="binary_crossentropy",
                    metrics=["accuracy"])
    history_c = circles.fit(xc_tr, yc_tr, validation_data=(xc_va, yc_va), epochs=keras_epochs(fast),
                            batch_size=32, verbose=0).history
    acc_c = circles.evaluate(xc_va, yc_va, verbose=0)[1]
    print(f"Functional make_circles: val acc {acc_c:.4f}")
    _, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    _curves(ax[0], history_c, "loss", "make_circles: krzywe uczenia", "BCE")
    plot_boundary(lambda p: circles.predict(p, verbose=0, batch_size=4096).ravel(), xc_va, yc_va, ax=ax[1],
                  title=f"Functional API, make_circles (val acc = {acc_c:.3f})")
    save(output, "keras_functional_circles", show)

    return {
        "moons_val_loss": val_loss, "moons_val_accuracy": val_acc, "moons_training_seconds": seconds,
        "moons_history": {k: floats(v) for k, v in history.items()},
        "parameter_counts": counts, "parameter_counts_match": counts_match,
        "dense_512_on_flattened_28x28": dense_512_on_28x28,
        "skip_demo_output_layer_parameters": skip.get_layer("wyjscie").count_params(),
        "circles_val_accuracy": acc_c, "circles_target_reached": acc_c >= 0.97,
        "circles_linear_feature": "Cecha x1^2 + x2^2 (kwadrat promienia) czyni klasy liniowo separowalnymi.",
    }
