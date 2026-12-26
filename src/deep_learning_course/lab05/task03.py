"""Task 3: California Housing regression with an MLP and residual analysis (4.1)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from deep_learning_course._plots import save
from ._shared import SEED, budget, load_housing, print_table, set_seed
from .task01 import DEVICE, MLP, fit, make_loaders, predict

CEILING = 5.0


def regression_metrics(y, prediction) -> dict:
    return {"MAE": float(mean_absolute_error(y, prediction)),
            "RMSE": float(np.sqrt(mean_squared_error(y, prediction))), "R2": float(r2_score(y, prediction))}


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data, limits = load_housing(fast), budget(fast)
    plt.figure(figsize=(6, 3.5))
    plt.hist(data.y_train, bins=50, color="steelblue")
    plt.xlabel("mediana wartości domu [100 tys. USD]")
    plt.ylabel("liczba dzielnic")
    plt.title("Rozkład celu (train) - pik przy 5.0")
    save(output, "target_distribution", show)

    models = {"Dummy (średnia)": DummyRegressor(), "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
              "HistGB": HistGradientBoostingRegressor(random_state=SEED)}
    predictions = {name: model.fit(data.x_train, data.y_train).predict(data.x_test)
                   for name, model in models.items()}
    print("Trening MLP 128-64...", flush=True)
    set_seed()
    train_loader, val_loader, _ = make_loaders(data, batch_size=64)
    network = MLP(8, hidden=(128, 64), dropout=0.1).to(DEVICE)
    network, history = fit(network, train_loader, val_loader, nn.MSELoss(), max_epochs=limits.regression_epochs,
                           patience=limits.patience)
    predictions["MLP"] = predict(network, data.scaled("test"))
    table = {name: regression_metrics(data.y_test, p) for name, p in predictions.items()}
    print_table(table)

    fitted, residuals = predictions["MLP"], data.y_test - predictions["MLP"]
    _, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].scatter(fitted, data.y_test, s=4, alpha=0.3)
    limit = [0, max(data.y_test.max(), fitted.max())]
    ax[0].plot(limit, limit, "r--", label="y = ŷ")
    ax[0].set_xlabel("predykcja ŷ")
    ax[0].set_ylabel("wartość prawdziwa y")
    ax[0].set_title(f"MLP: y vs ŷ (test, R² = {table['MLP']['R2']:.3f})")
    ax[1].scatter(fitted, residuals, s=4, alpha=0.3)
    ax[1].axhline(0, color="r", ls="--", label="reszta = 0")
    ax[1].set_xlabel("predykcja ŷ")
    ax[1].set_ylabel("reszta y - ŷ")
    ax[1].set_title("Reszty vs predykcja")
    ax[2].hist(residuals, bins=60, color="slategray")
    ax[2].axvline(0, color="r", ls="--", label="reszta = 0")
    ax[2].set_xlabel("reszta y - ŷ")
    ax[2].set_ylabel("liczba dzielnic")
    ax[2].set_title("Histogram reszt")
    for axis in ax:
        axis.legend()
        axis.grid(alpha=0.3)
    save(output, "residuals", show)

    capped = data.y_test >= CEILING
    thirds = np.array_split(np.argsort(fitted), 3)
    spread = {name: float(residuals[index].std()) for name, index in zip(["niskie ŷ", "średnie ŷ", "wysokie ŷ"], thirds)}
    print(f"Średnia reszta dla y >= 5: {residuals[capped].mean():+.3f}, dla pozostałych {residuals[~capped].mean():+.3f}")
    return {
        "test_metrics": table, "epochs_run": len(history["loss"]), "best_epoch": history["best_epoch"],
        "mlp_r2": table["MLP"]["R2"],
        "mlp_better_than_ridge": table["MLP"]["R2"] > table["Ridge"]["R2"],
        "mlp_better_than_histgb": table["MLP"]["R2"] > table["HistGB"]["R2"],
        "capped_target_share": float(capped.mean()),
        "mean_residual_capped": float(residuals[capped].mean()),
        "mean_residual_not_capped": float(residuals[~capped].mean()),
        "residual_std_by_prediction": spread,
        "residual_note": "Cel jest ucięty na 5.0 (500 tys. USD): na wykresie y vs ŷ te dzielnice tworzą poziomą linię, "
                         "a ich prawdziwe ceny są nieznane, więc metryki opisują tylko dane po ucięciu.",
        "history": history,
    }
