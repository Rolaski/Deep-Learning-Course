"""Task 6: saving and loading - full model, weights only, and resumed training (6.1)."""

from pathlib import Path

import keras
import numpy as np

from ._shared import compile_classifier, fashion_mlp, load_fashion
from .task05 import build_regularized, small_training_set, train_regularized


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_fashion(fast)
    demo = compile_classifier(fashion_mlp([128], "mlp_demo"))
    demo.fit(data.x_train, data.y_train, epochs=2, batch_size=128, verbose=0)
    demo_path = output / "model_demo.keras"
    demo.save(demo_path)
    loaded_demo = keras.models.load_model(demo_path)
    demo_identical = np.allclose(demo.predict(data.x_test[:100], verbose=0),
                                 loaded_demo.predict(data.x_test[:100], verbose=0), atol=1e-6)
    print(f"model_demo.keras: {demo_path.stat().st_size / 1024:.1f} kB, predykcje identyczne: {demo_identical}")

    model = build_regularized(dropout=0.5)
    history = train_regularized(model, fast, epochs=2)
    weights_path = output / "wagi_dropout.weights.h5"
    model.save_weights(weights_path)
    fresh = build_regularized(dropout=0.5)
    fresh.load_weights(weights_path)
    weights_identical = np.allclose(model.predict(data.x_test[:100], verbose=0),
                                    fresh.predict(data.x_test[:100], verbose=0), atol=1e-6)

    full_path = output / "model_dropout.keras"
    model.save(full_path)
    resumed = keras.models.load_model(full_path)
    full_identical = np.allclose(model.predict(data.x_test[:100], verbose=0),
                                 resumed.predict(data.x_test[:100], verbose=0), atol=1e-6)
    _, x_small, y_small = small_training_set(fast)
    continued = resumed.fit(x_small, y_small, epochs=4, initial_epoch=2, batch_size=64,
                            validation_data=(data.x_val, data.y_val), verbose=0).history
    print(f"Wagi identyczne: {weights_identical}, pełny model identyczny: {full_identical}; "
          f"val_acc przed {history['val_accuracy'][-1]:.4f}, po {continued['val_accuracy'][-1]:.4f}")
    return {
        "demo_file_kb": demo_path.stat().st_size / 1024, "demo_predictions_identical": demo_identical,
        "loaded_optimizer": type(loaded_demo.optimizer).__name__,
        "weights_predictions_identical": weights_identical, "full_model_predictions_identical": full_identical,
        "val_accuracy_before_resume": history["val_accuracy"][-1],
        "val_accuracy_after_resume": continued["val_accuracy"][-1],
        "resumed_optimizer_iterations": int(keras.ops.convert_to_numpy(resumed.optimizer.iterations)),
    }
