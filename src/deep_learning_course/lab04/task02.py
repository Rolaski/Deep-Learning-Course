"""Task 2: a first CNN on Fashion-MNIST compared with the Lab 03 MLP (2.1)."""

from pathlib import Path

import keras
from keras import layers

from deep_learning_course._plots import floats, plot_history
from ._shared import SEED, compile_and_fit, load_fashion

HYPOTHESIS = ("CNN osiągnie wyższą dokładność testową niż MLP 256-128, choć będzie mieć więcej parametrów: "
              "większość z nich to Dense(128) po Flatten (7*7*64*128 + 128 = 401 536).")


def mlp() -> keras.Sequential:
    keras.utils.set_random_seed(SEED)
    return keras.Sequential([keras.Input(shape=(28, 28, 1)), layers.Flatten(),
                             layers.Dense(256, activation="relu"), layers.Dense(128, activation="relu"),
                             layers.Dense(10, activation="softmax")], name="mlp_L3")


def cnn() -> keras.Sequential:
    keras.utils.set_random_seed(SEED)
    return keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, padding="same", activation="relu"), layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, padding="same", activation="relu"), layers.MaxPooling2D(2),
        layers.Flatten(), layers.Dense(128, activation="relu"), layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ], name="cnn_fashion")


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_fashion(fast)
    epochs = 2 if fast else 12
    print(f"Hipoteza: {HYPOTHESIS}")
    table, histories = {}, {}
    for name, model in [("MLP 256-128", mlp()), ("CNN", cnn())]:
        print(f"Trening {name}...", flush=True)
        history, seconds, test_acc = compile_and_fit(model, data, epochs)
        histories[name] = history
        table[name] = {"parameters": model.count_params(), "test_accuracy": test_acc, "seconds": seconds}
        print(f"{name}: parametry {model.count_params():,}, test acc {test_acc:.4f}, czas {seconds:.1f} s")
    plot_history(histories["CNN"], output, "cnn_history", show, title="CNN Fashion-MNIST")
    plot_history(histories["MLP 256-128"], output, "mlp_history", show, title="MLP Fashion-MNIST")
    better = table["CNN"]["test_accuracy"] > table["MLP 256-128"]["test_accuracy"]
    more = table["CNN"]["parameters"] > table["MLP 256-128"]["parameters"]
    return {
        "hypothesis": HYPOTHESIS, "table": table,
        "cnn_more_accurate": better, "cnn_more_parameters": more, "hypothesis_confirmed": better and more,
        "cnn_target_reached": table["CNN"]["test_accuracy"] >= 0.91,
        "histories": {name: {k: floats(v) for k, v in h.items()} for name, h in histories.items()},
    }
