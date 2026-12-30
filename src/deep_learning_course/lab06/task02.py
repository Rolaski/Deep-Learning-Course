"""Task 2: dense autoencoders with 2 and 32 latent dimensions compared with PCA (4.1)."""

from pathlib import Path
from time import perf_counter

import keras
import matplotlib.pyplot as plt
import numpy as np
from keras import layers

from deep_learning_course._plots import floats, save
from ._shared import (BATCH, SEED, early_stopping, load_digits, main_epochs, mean_mse, plot_images, plot_losses,
                      scatter_2d)
from .task01 import fit_pca, pca_reconstruct


def dense_autoencoder(latent_dim, hidden=(512, 256), latent_activation=None, latent_regularizer=None, name="ae",
                      seed=SEED):
    """Return (autoencoder, encoder, decoder); the decoder mirrors the encoder."""
    keras.utils.set_random_seed(seed)
    inputs = keras.Input(shape=(784,))
    x = inputs
    for units in hidden:
        x = layers.Dense(units, activation="relu")(x)
    z = layers.Dense(latent_dim, activation=latent_activation, activity_regularizer=latent_regularizer, name="z")(x)
    encoder = keras.Model(inputs, z, name=f"{name}_encoder")

    latent = keras.Input(shape=(latent_dim,))
    x = latent
    for units in reversed(hidden):
        x = layers.Dense(units, activation="relu")(x)
    decoder = keras.Model(latent, layers.Dense(784, activation="sigmoid")(x), name=f"{name}_decoder")
    return compose(encoder, decoder, name), encoder, decoder


def compose(encoder, decoder, name="ae") -> keras.Model:
    inputs = keras.Input(shape=encoder.input_shape[1:])
    model = keras.Model(inputs, decoder(encoder(inputs)), name=name)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["mse"])
    return model


def fit_autoencoder(model, inputs, targets, epochs, verbose=0) -> dict:
    """The last 10% of the training data is used for early stopping, never the test set."""
    return model.fit(inputs, targets, epochs=epochs, batch_size=BATCH, validation_split=0.1,
                     callbacks=early_stopping(), verbose=verbose).history


def _model_paths(task_dir: Path, latent_dim: int):
    return task_dir / f"ae{latent_dim}_encoder.keras", task_dir / f"ae{latent_dim}_decoder.keras"


def train_and_save(task_dir: Path, latent_dim: int, fast: bool):
    data = load_digits(fast)
    model, encoder, decoder = dense_autoencoder(latent_dim, name=f"ae{latent_dim}")
    history = fit_autoencoder(model, data.x_train, data.x_train, main_epochs(fast), verbose=2)
    task_dir.mkdir(parents=True, exist_ok=True)
    for part, path in zip((encoder, decoder), _model_paths(task_dir, latent_dim)):
        part.save(path)
    return model, encoder, decoder, history


def trained_autoencoder(task_dir: Path, latent_dim: int, fast: bool):
    """Load the autoencoder saved by task 2 (trained when missing) as (autoencoder, encoder, decoder)."""
    paths = _model_paths(task_dir, latent_dim)
    if all(path.exists() for path in paths):
        encoder, decoder = (keras.models.load_model(path) for path in paths)
        return compose(encoder, decoder, f"ae{latent_dim}"), encoder, decoder
    print(f"Brak autoenkodera {latent_dim} z zadania 2 - trening...", flush=True)
    return train_and_save(task_dir, latent_dim, fast)[:3]


def decoder_grid(decoder, z, size=12) -> np.ndarray:
    """Images decoded from a regular grid spanning the 5th-95th percentiles of the 2D latent space."""
    first, second = (np.linspace(*np.percentile(z[:, j], [5, 95]), size) for j in range(2))
    grid = np.array([[a, b] for b in second[::-1] for a in first], dtype="float32")
    images = decoder.predict(grid, verbose=0).reshape(size, size, 28, 28)
    return images.transpose(0, 2, 1, 3).reshape(size * 28, size * 28)


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_digits(fast)
    print("Autoenkoder z latentem 2...", flush=True)
    ae2, encoder2, decoder2, history2 = train_and_save(output, 2, fast)
    plot_losses(history2, output, "ae2_history", show, "Autoenkoder (latent 2)")
    z = encoder2.predict(data.x_plot, verbose=0)
    _, ax = plt.subplots(1, 2, figsize=(13, 5))
    scatter_2d(fit_pca(data.x_train, 2).transform(data.x_plot), data.y_plot, "PCA 2D", ax[0])
    scatter_2d(z, data.y_plot, "Autoenkoder - latent 2D", ax[1])
    save(output, "latent_2d", show)
    plt.figure(figsize=(7, 7))
    plt.imshow(decoder_grid(decoder2, z), cmap="gray")
    plt.axis("off")
    plt.title("Dekoder AE: obrazy z siatki punktów latentnych")
    save(output, "decoder_grid", show)
    _, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for j, axis in enumerate(ax):
        axis.hist(z[:, j], bins=50, density=True, label=f"z{j + 1}")
        axis.set_xlabel(f"wartość z{j + 1}")
        axis.set_ylabel("gęstość")
        axis.set_title(f"Rozkład z{j + 1} (średnia {z[:, j].mean():.1f}, odch. std. {z[:, j].std():.1f})")
        axis.legend()
    save(output, "latent_distribution", show)

    print("Autoenkoder z latentem 32...", flush=True)
    start = perf_counter()
    ae32, _, _, history32 = train_and_save(output, 32, fast)
    seconds = perf_counter() - start
    plot_losses(history32, output, "ae32_history", show, "Autoenkoder (latent 32)")
    reconstructed = {"PCA 32": pca_reconstruct(fit_pca(data.x_train, 32), data.x_test),
                     "AE 32": ae32.predict(data.x_test, verbose=0),
                     "AE 2": ae2.predict(data.x_test, verbose=0)}
    errors = {name: mean_mse(data.x_test, images) for name, images in reconstructed.items()}
    for name, value in errors.items():
        print(f"{name}: MSE testowe {value:.4f}")
    plot_images({"oryginał": data.x_test, **reconstructed}, output, "reconstructions", show,
                "Rekonstrukcje: PCA 32, AE 32 i AE 2")
    ratio = errors["PCA 32"] / errors["AE 32"]
    return {
        "test_mse": errors, "mse_pca32": errors["PCA 32"], "mse_ae32": errors["AE 32"],
        "pca_to_ae_mse_ratio": ratio, "ae_better_than_pca": ratio > 1,
        "ae32_parameters": ae32.count_params(), "ae32_epochs": len(history32["loss"]), "ae32_seconds": seconds,
        "latent_mean": floats(z.mean(axis=0)), "latent_std": floats(z.std(axis=0)),
        "histories": {"ae2": {k: floats(v) for k, v in history2.items()},
                      "ae32": {k: floats(v) for k, v in history32.items()}},
    }
