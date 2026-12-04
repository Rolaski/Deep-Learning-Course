"""Extra task: custom accuracy-threshold callback with a CosineDecay learning-rate schedule."""

import math
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np

from deep_learning_course._plots import floats, save
from ._shared import fashion_mlp, load_fashion


class StopAtAccuracy(keras.callbacks.Callback):
    def __init__(self, threshold: float):
        super().__init__()
        self.threshold = threshold
        self.rates = []
        self.stopped_epoch = None

    def on_epoch_end(self, epoch, logs=None):
        self.rates.append(float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate)))
        if logs and logs.get("val_accuracy", 0.0) > self.threshold:
            self.stopped_epoch = epoch + 1
            self.model.stop_training = True
            print(f"val_accuracy {logs['val_accuracy']:.4f} > {self.threshold} - zatrzymanie po epoce {epoch + 1}")


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_fashion(fast)
    epochs, batch_size = (2 if fast else 20), 128
    steps = epochs * math.ceil(len(data.x_train) / batch_size)
    schedule = keras.optimizers.schedules.CosineDecay(initial_learning_rate=1e-3, decay_steps=steps)
    model = fashion_mlp([256, 128])
    model.compile(optimizer=keras.optimizers.Adam(schedule), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    callback = StopAtAccuracy(0.89)
    history = model.fit(data.x_train, data.y_train, epochs=epochs, batch_size=batch_size, verbose=0,
                        validation_data=(data.x_val, data.y_val), callbacks=[callback]).history
    plt.figure(figsize=(7, 4))
    plt.plot(np.arange(1, len(callback.rates) + 1), callback.rates, "o-")
    plt.xlabel("epoka")
    plt.ylabel("learning rate (koniec epoki)")
    plt.title("CosineDecay - learning rate zapisany przez callback")
    plt.grid(alpha=0.3)
    save(output, "cosine_learning_rate", show)
    return {"decay_steps": steps, "epochs_run": len(history["loss"]), "stopped_epoch": callback.stopped_epoch,
            "threshold_reached": callback.stopped_epoch is not None,
            "final_val_accuracy": history["val_accuracy"][-1], "learning_rates": floats(callback.rates)}
