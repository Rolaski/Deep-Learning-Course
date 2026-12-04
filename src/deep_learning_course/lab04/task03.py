"""Task 3: CIFAR-10 baseline CNN and a CNN with BatchNorm, Dropout, and augmentation (3.1)."""

from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
from keras import layers

from deep_learning_course._plots import floats, plot_history, save
from ._shared import CIFAR_NAMES, SEED, augmentation, cifar_callbacks, compile_and_fit, load_cifar


def baseline_cnn() -> keras.Model:
    keras.utils.set_random_seed(SEED)
    inputs = keras.Input(shape=(32, 32, 3))
    x = inputs
    for index, filters in enumerate([32, 64, 128], start=1):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu", name=f"conv{index}")(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="cnn_baseline")


def regularized_cnn() -> keras.Model:
    """Augmentation + three (Conv-BN-ReLU) x 2 blocks with pooling and growing Dropout."""
    keras.utils.set_random_seed(SEED)
    inputs = keras.Input(shape=(32, 32, 3))
    x = augmentation()(inputs)
    for i, filters in enumerate([32, 64, 128]):
        for j in (1, 2):
            name = "ostatni_conv" if (i == 2 and j == 2) else f"conv_b{i + 1}_{j}"
            x = layers.Conv2D(filters, 3, padding="same", name=name)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.2 + 0.1 * i)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="model_cifar")


def baseline_epochs(fast):
    return 2 if fast else 15


def regularized_epochs(fast):
    return 2 if fast else 40


def trained_models(task_dir: Path, fast: bool) -> tuple[keras.Model, keras.Model]:
    """Load the task 3 models saved in task_dir, training and saving them when missing."""
    models = []
    for name, build, epochs, callbacks in [("cnn_baseline", baseline_cnn, baseline_epochs(fast), None),
                                           ("model_cifar", regularized_cnn, regularized_epochs(fast), "cifar")]:
        path = task_dir / f"{name}.keras"
        if path.exists():
            models.append(keras.models.load_model(path))
            continue
        print(f"Brak {path.name} - trening modelu z zadania 3...", flush=True)
        task_dir.mkdir(parents=True, exist_ok=True)
        model = build()
        compile_and_fit(model, load_cifar(fast), epochs, callbacks=cifar_callbacks() if callbacks else None)
        model.save(path)
        models.append(model)
    return tuple(models)


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_cifar(fast)
    _, axes = plt.subplots(2, 8, figsize=(14, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(data.x_train[i])
        ax.set_title(CIFAR_NAMES[data.y_train[i]], fontsize=9)
        ax.axis("off")
    plt.suptitle("Przykładowe obrazy CIFAR-10")
    save(output, "samples", show)

    pipeline = augmentation()
    _, axes = plt.subplots(1, 9, figsize=(16, 2.4))
    axes[0].imshow(data.x_train[0])
    axes[0].set_title("oryginał")
    for ax in axes[1:]:
        ax.imshow(np.clip(keras.ops.convert_to_numpy(pipeline(data.x_train[:1], training=True))[0], 0, 1))
        ax.set_title("augmentacja")
    for ax in axes:
        ax.axis("off")
    plt.suptitle(f"Augmentacja obrazu klasy '{CIFAR_NAMES[data.y_train[0]]}'")
    save(output, "augmentation", show)

    print("CNN baseline...", flush=True)
    baseline = baseline_cnn()
    history_base, seconds_base, acc_base = compile_and_fit(baseline, data, baseline_epochs(fast))
    baseline.save(output / "cnn_baseline.keras")
    plot_history(history_base, output, "baseline_history", show, title="CNN baseline (CIFAR-10)")

    print("CNN z BatchNorm, Dropout i augmentacją...", flush=True)
    model = regularized_cnn()
    history, seconds, acc = compile_and_fit(model, data, regularized_epochs(fast), callbacks=cifar_callbacks())
    model.save(output / "model_cifar.keras")
    plot_history(history, output, "model_cifar_history", show, title="CNN BN + Dropout + augmentacja")

    def gap(h):
        best = int(np.argmax(h["val_accuracy"]))
        return h["accuracy"][best] - h["val_accuracy"][best]

    print(f"Baseline test acc {acc_base:.4f}, model_cifar test acc {acc:.4f}")
    return {
        "baseline": {"parameters": baseline.count_params(), "test_accuracy": acc_base, "seconds": seconds_base,
                     "val_loss_minimum_epoch": int(np.argmin(history_base["val_loss"]) + 1),
                     "final_train_val_accuracy_gap": history_base["accuracy"][-1] - history_base["val_accuracy"][-1]},
        "model_cifar": {"parameters": model.count_params(), "test_accuracy": acc, "seconds": seconds,
                        "epochs_run": len(history["loss"]),
                        "best_epoch_train_val_accuracy_gap": gap(history)},
        "baseline_test_accuracy": acc_base, "model_cifar_test_accuracy": acc,
        "target_reached": acc >= 0.80,
        "smaller_gap_than_baseline": gap(history) < gap(history_base),
        "histories": {"baseline": {k: floats(v) for k, v in history_base.items()},
                      "model_cifar": {k: floats(v) for k, v in history.items()}},
    }
