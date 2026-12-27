"""Task 1: multiclass Fashion-MNIST MLP (1.1) and error analysis (1.2)."""

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from deep_learning_course._plots import floats, most_confused, plot_confusion, plot_history, save
from ._shared import CLASS_NAMES, compile_classifier, dense_parameters, fashion_mlp, load_fashion


def train(model, data, epochs):
    start = perf_counter()
    history = model.fit(data.x_train, data.y_train, epochs=epochs, batch_size=128,
                        validation_data=(data.x_val, data.y_val), verbose=2)
    return history.history, perf_counter() - start


def per_class_accuracy(cm: np.ndarray) -> np.ndarray:
    return np.diag(cm) / np.maximum(cm.sum(axis=1), 1)


UPPER_BODY = {"T-shirt/top", "Sweter", "Sukienka", "Płaszcz", "Koszula"}


def explain_errors(pairs: list[dict], minimum_epoch: int, epochs: int) -> str:
    """Written answer to 1.2 with a short diagnosis of the learning curves."""
    names = ", ".join(f"{p['true']} → {p['predicted']} ({p['count']})" for p in pairs)
    text = f"Najczęstsze pomyłki (prawda → predykcja): {names}. "
    if all({p["true"], p["predicted"]} <= UPPER_BODY for p in pairs):
        text += ("To ubrania na górną część ciała o podobnym zarysie: w obrazie 28x28 w odcieniach szarości prawie nie widać "
                 "kołnierza, guzików ani materiału, które je odróżniają. Spodnie, torba i buty mają własny kształt, "
                 "więc są rozpoznawane znacznie lepiej. ")
    if minimum_epoch < epochs:
        text += (f"Strata walidacyjna jest najmniejsza w epoce {minimum_epoch} z {epochs}; później spada już tylko "
                 f"strata treningowa, czyli zaczyna się przeuczenie.")
    return text.strip()


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_fashion(fast)
    _, axes = plt.subplots(2, 8, figsize=(14, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(data.x_train[i], cmap="gray")
        ax.set_title(CLASS_NAMES[data.y_train[i]], fontsize=9)
        ax.axis("off")
    plt.suptitle("Przykładowe obrazy Fashion-MNIST (zbiór treningowy)")
    save(output, "samples", show)

    print("Model demonstracyjny 784-128-10:", flush=True)
    demo = compile_classifier(fashion_mlp([128], "mlp_demo"))
    demo_history, _ = train(demo, data, 2 if fast else 10)
    plot_history(demo_history, output, "demo_history", show, title="MLP demo")
    demo_proba = demo.predict(data.x_test, verbose=0)
    plot_confusion(data.y_test, demo_proba.argmax(axis=1), CLASS_NAMES, output, "demo_confusion", show,
                   "Macierz pomyłek - MLP demo (test)")

    print("Zadanie 1.1: MLP 784-256-128-10:", flush=True)
    model = compile_classifier(fashion_mlp([256, 128], "mlp_256_128"))
    history, seconds = train(model, data, 2 if fast else 15)
    plot_history(history, output, "mlp_history", show, title="MLP 256-128")
    test_loss, test_acc = model.evaluate(data.x_test, data.y_test, verbose=0)
    manual = dense_parameters([784, 256, 128, 10])

    proba = model.predict(data.x_test, verbose=0)
    y_pred = proba.argmax(axis=1)
    cm = plot_confusion(data.y_test, y_pred, CLASS_NAMES, output, "mlp_confusion", show,
                        "Macierz pomyłek - MLP 256-128 (test)")
    class_acc = per_class_accuracy(cm)
    plt.figure(figsize=(9, 4))
    plt.bar(CLASS_NAMES, class_acc, color="tab:blue")
    plt.ylim(0, 1)
    plt.xticks(rotation=45, ha="right")
    plt.xlabel("klasa")
    plt.ylabel("dokładność w klasie")
    plt.title("Dokładność per klasa - MLP 256-128 (test)")
    plt.grid(axis="y", alpha=0.3)
    save(output, "per_class_accuracy", show)

    wrong = np.flatnonzero(y_pred != data.y_test)[:10]
    _, axes = plt.subplots(2, 5, figsize=(13, 6))
    for ax, index in zip(axes.flat, wrong):
        ax.imshow(data.x_test[index], cmap="gray")
        ax.set_title(f"{CLASS_NAMES[data.y_test[index]]} /\n{CLASS_NAMES[y_pred[index]]} "
                     f"({proba[index, y_pred[index]]:.2f})", fontsize=9)
        ax.axis("off")
    plt.suptitle("Błędy: prawda / predykcja (prawdopodobieństwo)")
    save(output, "misclassified", show)

    pair = most_confused(cm, CLASS_NAMES, 3)
    print(f"Test acc {test_acc:.4f}; najczęściej mylone: {pair[0]}")
    conclusion = explain_errors(pair, int(np.argmin(history["val_loss"]) + 1), len(history["val_loss"]))
    print(conclusion)
    return {
        "conclusion": conclusion,
        "demo_parameters": demo.count_params(),
        "demo_final_val_accuracy": demo_history["val_accuracy"][-1],
        "mlp_parameters_keras": model.count_params(), "mlp_parameters_manual": manual,
        "parameter_count_matches": model.count_params() == manual,
        "mlp_training_seconds": seconds,
        "mlp_best_val_accuracy": max(history["val_accuracy"]),
        "mlp_final_val_accuracy": history["val_accuracy"][-1],
        "mlp_val_loss_minimum_epoch": int(np.argmin(history["val_loss"]) + 1),
        "test_loss": test_loss, "test_accuracy": test_acc,
        "targets_reached": history["val_accuracy"][-1] >= 0.87 and test_acc >= 0.86,
        "per_class_accuracy": dict(zip(CLASS_NAMES, floats(class_acc))),
        "most_confused_pairs": pair,
        "history": {k: floats(v) for k, v in history.items()},
    }
