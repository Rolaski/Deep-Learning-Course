"""Task 3: reconstruction error vs latent size (5.1) and the linear autoencoder vs PCA (6.1)."""

from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
from keras import layers
from scipy.linalg import subspace_angles

from deep_learning_course._plots import floats, save
from ._shared import BATCH, SEED, load_digits, mean_mse, short_epochs
from .task01 import fit_pca, pca_reconstruct
from .task02 import dense_autoencoder, fit_autoencoder

HYPOTHESIS = ("Nieliniowy autoenkoder ma mniejszy błąd rekonstrukcji niż PCA przy każdym wymiarze d, "
              "a przewaga jest największa dla małych d.")
LINEAR_DIM = 16


def linear_autoencoder(latent_dim: int = LINEAR_DIM) -> keras.Sequential:
    keras.utils.set_random_seed(SEED)
    model = keras.Sequential([keras.Input(shape=(784,)), layers.Dense(latent_dim), layers.Dense(784)])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return model


def principal_angles(decoder_weights, components) -> np.ndarray:
    """Angles in degrees (descending) between the row spaces of two k x 784 matrices."""
    return np.degrees(subspace_angles(np.asarray(decoder_weights, dtype=float).T,
                                      np.asarray(components, dtype=float).T))


class AngleMonitor(keras.callbacks.Callback):
    """Record principal angles to the PCA subspace after every epoch."""

    def __init__(self, components):
        super().__init__()
        self.components, self.angles = components, []

    def on_epoch_end(self, epoch, logs=None):
        self.angles.append(principal_angles(self.model.layers[-1].get_weights()[0], self.components))


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_digits(fast)
    print(f"Hipoteza: {HYPOTHESIS}")
    rows = []
    for d in [2, 8, 32] if fast else [2, 4, 8, 16, 32, 64]:
        keras.backend.clear_session()
        model, _, _ = dense_autoencoder(d)
        fit_autoencoder(model, data.x_train, data.x_train, short_epochs(fast))
        mse_ae = mean_mse(data.x_test, model.predict(data.x_test, verbose=0))
        mse_pca = mean_mse(data.x_test, pca_reconstruct(fit_pca(data.x_train, d), data.x_test))
        rows.append({"d": d, "mse_pca": mse_pca, "mse_ae": mse_ae, "ratio": mse_pca / mse_ae,
                     "difference": mse_pca - mse_ae})
        print(f"d = {d:2d}: PCA {mse_pca:.4f}, AE {mse_ae:.4f}, PCA/AE {mse_pca / mse_ae:.2f}", flush=True)
    dims, ratios, differences = ([row[key] for row in rows] for key in ("d", "ratio", "difference"))
    plt.figure(figsize=(6.5, 4.3))
    plt.plot(dims, [row["mse_pca"] for row in rows], "o-", label="PCA")
    plt.plot(dims, [row["mse_ae"] for row in rows], "s-", label="autoenkoder")
    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xlabel("wymiar przestrzeni ukrytej d")
    plt.ylabel("MSE rekonstrukcji (test, log)")
    plt.title("Błąd rekonstrukcji: AE vs PCA")
    plt.legend()
    plt.grid(alpha=0.3)
    save(output, "mse_vs_dimension", show)
    always_better = min(ratios) > 1
    largest_absolute, largest_relative = dims[int(np.argmax(differences))], dims[int(np.argmax(ratios))]
    verdict = ("odrzucona" if not always_better else "potwierdzona" if largest_relative == dims[0]
               else "potwierdzona częściowo (przewaga nie jest największa dla najmniejszego d)")
    conclusion = (f"Hipoteza {verdict}. AE {'ma mniejszy błąd niż PCA dla każdego d' if always_better else 'nie zawsze ma mniejszy błąd niż PCA'}; "
                  f"największa różnica bezwzględna MSE "
                  f"jest przy d = {largest_absolute}, a największa przewaga względna przy d = {largest_relative}.")
    print(conclusion)

    keras.backend.clear_session()
    pca = fit_pca(data.x_train, LINEAR_DIM)
    model, monitor = linear_autoencoder(), AngleMonitor(pca.components_)
    history = model.fit(data.x_train, data.x_train, epochs=2 if fast else 30, batch_size=BATCH, verbose=0,
                        callbacks=[monitor]).history
    mse_linear = mean_mse(data.x_test, model.predict(data.x_test, verbose=0))
    mse_pca = mean_mse(data.x_test, pca_reconstruct(pca, data.x_test))
    angles = np.array(monitor.angles)
    print(f"Liniowy AE({LINEAR_DIM}): MSE {mse_linear:.5f}, PCA({LINEAR_DIM}): {mse_pca:.5f}")
    print(f"Największy kąt główny: epoka 1 {angles[0].max():.1f}°, epoka {len(angles)} {angles[-1].max():.1f}°")
    epochs = np.arange(1, len(angles) + 1)
    plt.figure(figsize=(6.5, 4))
    plt.plot(epochs, angles.max(axis=1), "o-", ms=3, label="największy kąt")
    plt.plot(epochs, np.median(angles, axis=1), "s-", ms=3, label="mediana kątów")
    plt.xlabel("epoka")
    plt.ylabel("kąt główny [°]")
    plt.title(f"Liniowy AE({LINEAR_DIM}) zbliża się do podprzestrzeni PCA")
    plt.legend()
    plt.grid(alpha=0.3)
    save(output, "principal_angles", show)
    return {
        "hypothesis": HYPOTHESIS, "mse_by_dimension": rows, "ae_better_for_every_d": always_better,
        "largest_absolute_gain_d": largest_absolute, "largest_relative_gain_d": largest_relative,
        "conclusion": conclusion,
        "mse_linear_ae": mse_linear, "mse_pca16": mse_pca,
        "linear_ae_excess_mse_percent": 100 * (mse_linear / mse_pca - 1),
        "largest_angle_first_epoch": float(angles[0].max()), "largest_angle_last_epoch": float(angles[-1].max()),
        "median_angle_last_epoch": float(np.median(angles[-1])), "final_angles": floats(angles[-1]),
        "linear_loss": floats(history["loss"]),
    }
