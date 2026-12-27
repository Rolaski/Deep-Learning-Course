"""Task 6: transfer learning with MobileNetV2 - feature extraction (6.1), fine-tuning (6.2), evaluation (6.3)."""

import json
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras import layers
from sklearn.metrics import classification_report

from deep_learning_course._plots import floats, most_confused, plot_confusion, save
from ._shared import CIFAR_NAMES, SEED, load_cifar_raw

SIZE, BATCH, UNFROZEN = 96, 64, 30
preprocess_input = keras.applications.mobilenet_v2.preprocess_input


def prepare(x, y):
    """uint8 32x32 -> float32 96x96 -> [-1, 1] as expected by MobileNetV2."""
    return preprocess_input(tf.image.resize(tf.cast(x, tf.float32), (SIZE, SIZE))), y


def make_dataset(x, y, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(len(x), seed=SEED)
    return ds.batch(BATCH).map(prepare, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def subsets(fast: bool):
    x_raw, y_raw, x_test_raw, y_test_raw = load_cifar_raw(fast)
    n_train, n_test = (300, 100) if fast else (10000, 2000)
    rng = np.random.default_rng(SEED)
    idx_tr = rng.permutation(len(x_raw))[:n_train]
    idx_te = rng.permutation(len(x_test_raw))[:n_test]
    x, y = x_raw[idx_tr], y_raw[idx_tr]
    n_val = len(x) // 10
    return (x[:-n_val], y[:-n_val]), (x[-n_val:], y[-n_val:]), (x_test_raw[idx_te], y_test_raw[idx_te])


def trainable_count(model) -> int:
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))


def build_transfer_model():
    base = keras.applications.MobileNetV2(input_shape=(SIZE, SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    keras.utils.set_random_seed(SEED)
    inputs = keras.Input(shape=(SIZE, SIZE, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = base(x, training=False)  # BatchNorm always uses ImageNet statistics
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="mobilenetv2_transfer"), base


ANIMALS = {"ptak", "kot", "jeleń", "pies", "żaba", "koń"}


def explain_confusions(pairs: list[dict]) -> str:
    """Interpretation of the most confused CIFAR-10 pairs (6.3)."""
    groups = {}
    for pair in pairs:
        animals = [pair[key] in ANIMALS for key in ("true", "predicted")]
        if all(animals):
            reason = "to zwierzęta o zbliżonych kolorach i tle, a ich poza zmienia się bardziej niż cechy gatunku"
        elif not any(animals):
            reason = "to pojazdy o podobnych kształtach, kolorach i tle"
        else:
            reason = "te klasy łączy głównie tło i ogólny zarys, a nie sam obiekt"
        groups.setdefault(reason, []).append(f"{pair['true']} → {pair['predicted']} ({pair['count']})")
    text = " ".join(f"{', '.join(names)}: {reason}." for reason, names in groups.items())
    return text + (" Obrazy mają 32x32 piksele i przed siecią są tylko powiększane do 96x96, więc drobnych "
                   "szczegółów odróżniających te klasy nie ma już w danych.")


def _earlier_results(output: Path) -> dict:
    found = {}
    for task in ["task03", "task04"]:
        path = output.parent / task / "results.json"
        if path.exists():
            found[task] = json.loads(path.read_text(encoding="utf-8"))["results"]
    return found


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = subsets(fast)
    ds_tr, ds_va, ds_te = make_dataset(x_tr, y_tr, shuffle=True), make_dataset(x_va, y_va), make_dataset(x_te, y_te)
    xb, _ = next(iter(ds_tr))
    value_range = [float(tf.reduce_min(xb)), float(tf.reduce_max(xb))]

    model, base = build_transfer_model()
    print(f"Baza: {len(base.layers)} warstw, wyjście {tuple(base.output.shape)}, "
          f"{base.count_params():,} parametrów", flush=True)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    trainable_frozen = trainable_count(model)
    epochs1 = 1 if fast else 6
    history1 = model.fit(ds_tr, validation_data=ds_va, epochs=epochs1, verbose=2).history
    acc_frozen = model.evaluate(ds_te, verbose=0)[1]
    print(f"Etap 1: trenowalne {trainable_frozen:,}, test acc {acc_frozen:.4f}")

    base.trainable = True
    for layer in base.layers[:-UNFROZEN]:
        layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    trainable_fine = trainable_count(model)
    epochs2 = 1 if fast else 6
    history2 = model.fit(ds_tr, validation_data=ds_va, epochs=epochs1 + epochs2,
                         initial_epoch=len(history1["loss"]), verbose=2).history
    acc_fine = model.evaluate(ds_te, verbose=0)[1]
    print(f"Etap 2: trenowalne {trainable_fine:,}, test acc {acc_fine:.4f}")

    plt.figure(figsize=(8, 4.5))
    epochs = np.arange(1, len(history1["loss"]) + len(history2["loss"]) + 1)
    plt.plot(epochs, history1["accuracy"] + history2["accuracy"], "o-", label="train")
    plt.plot(epochs, history1["val_accuracy"] + history2["val_accuracy"], "s-", label="walidacja")
    plt.axvline(len(history1["loss"]) + 0.5, color="gray", ls="--", label="początek fine-tuningu")
    plt.xlabel("epoka")
    plt.ylabel("accuracy")
    plt.title("MobileNetV2: ekstrakcja cech -> fine-tuning")
    plt.legend()
    plt.grid(alpha=0.3)
    save(output, "transfer_history", show)

    y_pred = model.predict(ds_te, verbose=0).argmax(axis=1)
    cm = plot_confusion(y_te, y_pred, CIFAR_NAMES, output, "transfer_confusion", show,
                        "Macierz pomyłek - MobileNetV2 fine-tuning")
    report = classification_report(y_te, y_pred, labels=range(10), target_names=CIFAR_NAMES,
                                   zero_division=0, output_dict=True)
    print(classification_report(y_te, y_pred, labels=range(10), target_names=CIFAR_NAMES, zero_division=0))
    pairs = most_confused(cm, CIFAR_NAMES, 2)
    interpretation = explain_confusions(pairs)
    print(f"Najczęściej mylone pary: {interpretation}")

    earlier = _earlier_results(output)
    n_cifar, n_test = len(load_cifar_raw(fast)[0]) * 9 // 10, len(load_cifar_raw(fast)[2])
    table = {}
    if "task03" in earlier:
        for key, name in [("baseline", "CNN baseline"), ("model_cifar", "CNN BN + aug")]:
            table[name] = {"parameters": earlier["task03"][key]["parameters"],
                           "test_accuracy": earlier["task03"][key]["test_accuracy"],
                           "train_images": n_cifar, "test_images": n_test}
    if "task04" in earlier:
        table["mini-ResNet"] = {"parameters": earlier["task04"]["parameters"],
                                "test_accuracy": earlier["task04"]["test_accuracy"],
                                "train_images": n_cifar, "test_images": n_test}
    params = model.count_params()
    table["MobileNetV2 zamrożona"] = {"parameters": params, "test_accuracy": acc_frozen,
                                      "train_images": len(x_tr), "test_images": len(x_te)}
    table["MobileNetV2 fine-tuning"] = {"parameters": params, "test_accuracy": acc_fine,
                                        "train_images": len(x_tr), "test_images": len(x_te)}
    print(f"{'model':<26}{'parametry':>12}{'test acc':>10}{'train':>8}{'test':>7}")
    for name, row in table.items():
        print(f"{name:<26}{row['parameters']:>12,}{row['test_accuracy']:>10.4f}"
              f"{row['train_images']:>8}{row['test_images']:>7}")
    return {
        "preprocessed_range": value_range, "base_output_shape": list(base.output.shape[1:]),
        "base_parameters": base.count_params(),
        "trainable_frozen": trainable_frozen, "trainable_frozen_expected": 1280 * 10 + 10,
        "trainable_fine_tuning": trainable_fine,
        "frozen_test_accuracy": acc_frozen, "fine_tuned_test_accuracy": acc_fine,
        "fine_tuning_improved": acc_fine > acc_frozen,
        "frozen_val_accuracy_target_reached": max(history1["val_accuracy"]) >= 0.75,
        "most_confused_pairs": pairs, "confusion_interpretation": interpretation,
        "classification_report": report,
        "final_table": table,
        "table_note": "Modele CIFAR z zadań 3-4 oceniano na pełnym zbiorze testowym, a model transferowy "
                      "na losowym podzbiorze testowym i trenowano na mniejszym podzbiorze treningowym.",
        "history_stage1": {k: floats(v) for k, v in history1.items()},
        "history_stage2": {k: floats(v) for k, v in history2.items()},
    }
