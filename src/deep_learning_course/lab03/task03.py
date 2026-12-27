"""Task 3: callbacks - EarlyStopping demo and three callbacks on regression (3.1)."""

import json
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np

from deep_learning_course._plots import floats, plot_history, save
from ._shared import best_epoch, compile_classifier, fashion_mlp, load_fashion, load_housing, regression_mlp
from .task02 import compile_regression, scores


class LearningRateLogger(keras.callbacks.Callback):
    """Records the optimizer learning rate at the end of every epoch."""

    def __init__(self):
        super().__init__()
        self.rates = []

    def on_epoch_end(self, epoch, logs=None):
        self.rates.append(float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate)))


def _previous_nn_mae(output: Path):
    path = output.parent / "task02" / "results.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["results"]["nn_mae"]
    return None


def explain_stopping(val_loss: list[float], max_epochs: int, reductions: int) -> str:
    """Why the training stopped early or used the whole epoch budget."""
    epochs, best = len(val_loss), int(np.argmin(val_loss)) + 1
    if epochs < max_epochs:
        return (f"EarlyStopping zatrzymał trening po {epochs} z {max_epochs} epok; najlepsza była epoka {best}, "
                f"a learning rate zmalał {reductions} razy.")
    middle = max(epochs // 2, 1)
    gain = min(val_loss[:middle]) - min(val_loss)
    return (f"Trening wykorzystał wszystkie {max_epochs} epok (najlepsza: {best}). ReduceLROnPlateau zmniejszył learning rate "
            f"{reductions} razy, więc strata walidacyjna prawie przestała się wahać i malała bardzo powoli: w drugiej "
            f"połowie treningu tylko o {gain:.4f}. EarlyStopping ma domyślnie min_delta=0 i każdą taką poprawę uznaje "
            f"za postęp; zatrzymałby trening wcześniej np. z min_delta=1e-3.")


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    fashion = load_fashion(fast)
    max_demo = 3 if fast else 50
    model_es = compile_classifier(fashion_mlp([256]))
    history_es = model_es.fit(
        fashion.x_train, fashion.y_train, epochs=max_demo, batch_size=128,
        validation_data=(fashion.x_val, fashion.y_val), verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True,
                                                 verbose=1)]).history
    print(f"EarlyStopping: {len(history_es['loss'])} z {max_demo} epok, najlepsza {best_epoch(history_es)}")
    plot_history(history_es, output, "early_stopping_demo", show, title="EarlyStopping")

    data = load_housing(fast)
    max_epochs = 3 if fast else 200
    checkpoint = output / "najlepszy_reg.keras"
    lr_logger = LearningRateLogger()
    model = compile_regression(regression_mlp())
    history = model.fit(
        data.x_train, data.y_train, epochs=max_epochs, batch_size=64, verbose=0,
        validation_data=(data.x_val, data.y_val),
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss", save_best_only=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
            lr_logger,
        ]).history
    epochs_run, best = len(history["loss"]), best_epoch(history)
    plot_history(history, output, "callbacks_history", show, metric="mae", title="Regresja z callbackami")
    plt.figure(figsize=(7, 4))
    plt.plot(np.arange(1, epochs_run + 1), lr_logger.rates, "o-", ms=3)
    plt.yscale("log")
    plt.xlabel("epoka")
    plt.ylabel("learning rate")
    plt.title("ReduceLROnPlateau: learning rate w kolejnych epokach")
    plt.grid(alpha=0.3, which="both")
    save(output, "learning_rate", show)

    loaded = keras.models.load_model(checkpoint)
    loaded_scores = scores(data.y_test, loaded.predict(data.x_test, verbose=0).ravel())
    previous = _previous_nn_mae(output)
    print(f"Callbacki: {epochs_run} epok, najlepsza {best}, MAE test wczytanego modelu "
          f"{loaded_scores['MAE']:.4f} (zadanie 2.2: {previous})")
    conclusion = explain_stopping(history["val_loss"], max_epochs, int(np.sum(np.diff(lr_logger.rates) < 0)))
    print(conclusion)
    return {
        "conclusion": conclusion,
        "early_stopping_demo_epochs": len(history_es["loss"]), "early_stopping_demo_max_epochs": max_demo,
        "early_stopping_demo_best_epoch": best_epoch(history_es),
        "epochs_run": epochs_run, "max_epochs": max_epochs, "best_epoch": best,
        "stopped_early": epochs_run < max_epochs,
        "learning_rate_reductions": int(np.sum(np.diff(lr_logger.rates) < 0)),
        "final_learning_rate": lr_logger.rates[-1],
        "checkpoint_exists": checkpoint.exists(),
        "loaded_test_scores": loaded_scores, "task02_nn_mae": previous,
        "learning_rates": lr_logger.rates, "history": {k: floats(v) for k, v in history.items()},
    }
