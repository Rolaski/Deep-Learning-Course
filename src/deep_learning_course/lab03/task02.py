"""Task 2: California Housing regression - linear baseline (2.1) and neural network (2.2)."""

from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from deep_learning_course._plots import floats, plot_history, save
from ._shared import load_housing, regression_mlp


def scores(y_true, y_pred) -> dict:
    return {"MAE": float(mean_absolute_error(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred)))}


def compile_regression(model):
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return model


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_housing(fast)
    mean_baseline = scores(data.y_test, np.full_like(data.y_test, data.y_train.mean()))
    linear = scores(data.y_test, LinearRegression().fit(data.x_train, data.y_train).predict(data.x_test))

    model = compile_regression(regression_mlp())
    history = model.fit(data.x_train, data.y_train, epochs=3 if fast else 60, batch_size=64,
                        validation_data=(data.x_val, data.y_val), verbose=0).history
    plot_history(history, output, "regression_history", show, metric="mae", title="MLP regresja")
    y_pred = model.predict(data.x_test, verbose=0).ravel()  # (n, 1) -> (n,)
    network = scores(data.y_test, y_pred)

    table = {"średnia (baseline)": mean_baseline, "regresja liniowa": linear, "MLP 64-64": network}
    print(f"{'model':<20}{'MAE':>8}{'RMSE':>8}")
    for name, row in table.items():
        print(f"{name:<20}{row['MAE']:>8.3f}{row['RMSE']:>8.3f}")

    plt.figure(figsize=(5.5, 5.5))
    plt.scatter(data.y_test, y_pred, s=4, alpha=0.3)
    limits = [0, max(data.y_test.max(), y_pred.max())]
    plt.plot(limits, limits, "r--", label="y = x")
    plt.xlabel("wartość prawdziwa [100 tys. $]")
    plt.ylabel("predykcja [100 tys. $]")
    plt.title(f"MLP: prawda vs predykcja (test, MAE = {network['MAE']:.3f})")
    plt.legend()
    plt.grid(alpha=0.3)
    save(output, "regression_scatter", show)
    return {
        "test_scores": table, "nn_mae": network["MAE"],
        "linear_better_than_mean": linear["MAE"] < mean_baseline["MAE"],
        "nn_target_reached": network["MAE"] < 0.42,
        "censored_target_share": float(np.mean(data.y_test >= 5.0)),
        "scatter_note": "Wartości celu są obcięte na 5.0 (500 tys. $) - na wykresie widać pionową kolumnę "
                        "punktów przy x = 5, których model nie przewiduje dobrze.",
        "history": {k: floats(v) for k, v in history.items()},
    }
