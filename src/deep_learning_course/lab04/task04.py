"""Task 4: residual blocks with projection shortcuts and a mini-ResNet with global average pooling (4.1)."""

import json
from pathlib import Path

import keras
from keras import layers

from deep_learning_course._plots import floats, plot_history
from ._shared import SEED, augmentation, cifar_callbacks, compile_and_fit, load_cifar
from .task03 import regularized_epochs


def identity_block(x, filters):
    shortcut = x
    y = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)
    y = layers.Conv2D(filters, 3, padding="same", use_bias=False)(y)
    y = layers.BatchNormalization()(y)
    return layers.Activation("relu")(layers.Add()([y, shortcut]))


def residual_block(x, filters, stride=1):
    """y = ReLU(F(x) + shortcut); the shortcut is a 1x1 projection when the shape changes."""
    shortcut = x
    y = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)
    y = layers.Conv2D(filters, 3, padding="same", use_bias=False)(y)
    y = layers.BatchNormalization()(y)
    if stride != 1 or x.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride, use_bias=False)(x)
        shortcut = layers.BatchNormalization()(shortcut)
    return layers.Activation("relu")(layers.Add()([y, shortcut]))


def mini_resnet() -> keras.Model:
    keras.utils.set_random_seed(SEED)
    inputs = keras.Input(shape=(32, 32, 3))
    x = augmentation()(inputs)
    x = layers.Conv2D(32, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = residual_block(x, 32)
    x = residual_block(x, 64, stride=2)
    x = residual_block(x, 128, stride=2)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="mini_resnet")


def task03_results(output: Path) -> dict | None:
    path = output.parent / "task03" / "results.json"
    return json.loads(path.read_text(encoding="utf-8"))["results"] if path.exists() else None


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    inputs = keras.Input(shape=(32, 32, 3))
    demo = keras.Model(inputs, layers.GlobalAveragePooling2D()(
        identity_block(layers.Conv2D(32, 3, padding="same", activation="relu")(inputs), 32)))
    model = mini_resnet()
    print(f"Mini-ResNet: {model.count_params():,} parametrów", flush=True)
    history, seconds, acc = compile_and_fit(model, load_cifar(fast), regularized_epochs(fast),
                                            callbacks=cifar_callbacks())
    model.save(output / "mini_resnet.keras")
    plot_history(history, output, "mini_resnet_history", show, title="Mini-ResNet (CIFAR-10)")

    table = {}
    previous = task03_results(output)
    if previous:
        table["CNN baseline"] = previous["baseline"]["parameters"], previous["baseline"]["test_accuracy"]
        table["CNN BN + aug (3.1)"] = previous["model_cifar"]["parameters"], previous["model_cifar"]["test_accuracy"]
    else:
        print("Brak wyników zadania 3 - tabela zawiera tylko mini-ResNet.")
    table["mini-ResNet"] = model.count_params(), acc
    for name, (params, accuracy) in table.items():
        print(f"{name:<22}{params:>12,}{accuracy:>10.4f}")
    ratio = (previous["model_cifar"]["parameters"] / model.count_params()) if previous else None
    return {
        "identity_demo_parameters": demo.count_params(),
        "head_parameters_flatten_vs_gap": {"flatten": 8 * 8 * 128 * 10 + 10, "gap": 128 * 10 + 10},
        "parameters": model.count_params(), "test_accuracy": acc, "seconds": seconds,
        "epochs_run": len(history["loss"]), "target_reached": acc >= 0.80,
        "model_cifar_to_resnet_parameter_ratio": ratio,
        "table": {name: {"parameters": p, "test_accuracy": a} for name, (p, a) in table.items()},
        "history": {k: floats(v) for k, v in history.items()},
    }
