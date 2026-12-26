"""Task 5: denoising autoencoder (8.1) and convolutional autoencoder with transposed convolutions (9.1)."""

from pathlib import Path

import keras
import numpy as np
from keras import layers

from deep_learning_course._plots import floats
from ._shared import SEED, load_digits, main_epochs, mean_mse, mse_per_sample, plot_images, plot_losses
from .task02 import compose, dense_autoencoder, fit_autoencoder, trained_autoencoder

SIGMA = 0.5


def add_noise(x, rng, sigma=SIGMA) -> np.ndarray:
    return np.clip(x + sigma * rng.standard_normal(x.shape, dtype=np.float32), 0, 1)


def psnr(x, reconstruction) -> float:
    """Mean PSNR in dB for images in [0, 1]."""
    return float(np.mean(10 * np.log10(1.0 / np.maximum(mse_per_sample(x, reconstruction), 1e-10))))


def conv_autoencoder(latent_dim=32):
    """28x28x1 -> 14x14x32 -> 7x7x64 -> latent and back with Conv2DTranspose."""
    keras.utils.set_random_seed(SEED)
    inputs = keras.Input(shape=(28, 28, 1))
    x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(inputs)
    x = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(x)
    encoder = keras.Model(inputs, layers.Dense(latent_dim, name="z")(layers.Flatten()(x)), name="cae_encoder")

    latent = keras.Input(shape=(latent_dim,))
    x = layers.Reshape((7, 7, 64))(layers.Dense(7 * 7 * 64, activation="relu")(latent))
    x = layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(x)
    decoder = keras.Model(latent, layers.Conv2D(1, 3, padding="same", activation="sigmoid")(x), name="cae_decoder")
    return compose(encoder, decoder, "cae"), encoder, decoder


def transposed_shapes() -> dict:
    """Output shapes and parameter counts of the two ways to double a 7x7x64 feature map."""
    inputs = keras.Input(shape=(7, 7, 64))
    variants = {
        "Conv2DTranspose same": layers.Conv2DTranspose(32, 3, strides=2, padding="same")(inputs),
        "Conv2DTranspose valid": layers.Conv2DTranspose(32, 3, strides=2, padding="valid")(inputs),
        "UpSampling2D + Conv2D": layers.Conv2D(32, 3, padding="same")(layers.UpSampling2D(2)(inputs)),
    }
    return {name: {"shape": list(outputs.shape[1:]), "parameters": keras.Model(inputs, outputs).count_params()}
            for name, outputs in variants.items()}


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_digits(fast)
    rng = np.random.default_rng(SEED)
    noisy_train, noisy_test = add_noise(data.x_train, rng), add_noise(data.x_test, rng)
    print("Autoenkoder odszumiający (latent 64)...", flush=True)
    denoiser, _, _ = dense_autoencoder(64, name="dae")
    history_dae = fit_autoencoder(denoiser, noisy_train, data.x_train, main_epochs(fast), verbose=2)
    plot_losses(history_dae, output, "dae_history", show, "Autoenkoder odszumiający")
    plain, _, _ = trained_autoencoder(output.parent / "task02", 32, fast)
    images = {"zaszumione": noisy_test, "zwykły AE 32": plain.predict(noisy_test, verbose=0),
              "DAE": denoiser.predict(noisy_test, verbose=0)}
    quality = {name: psnr(data.x_test, x) for name, x in images.items()}
    for name, value in quality.items():
        print(f"PSNR {name}: {value:.2f} dB")
    plot_images({**images, "czyste": data.x_test}, output, "denoising", show, f"Odszumianie (szum σ = {SIGMA})")

    shapes = transposed_shapes()
    print("Autoenkoder konwolucyjny (latent 32)...", flush=True)
    model, _, decoder = conv_autoencoder()
    x_train, x_test = (x.reshape(-1, 28, 28, 1) for x in (data.x_train, data.x_test))
    history_cae = fit_autoencoder(model, x_train, x_train, main_epochs(fast), verbose=2)
    plot_losses(history_cae, output, "cae_history", show, "Autoenkoder konwolucyjny")
    reconstructions = {"AE gęsty 32": plain.predict(data.x_test, verbose=0), "CAE 32": model.predict(x_test, verbose=0)}
    comparison = {name: {"test_mse": mean_mse(data.x_test, x), "parameters": network.count_params()}
                  for (name, x), network in zip(reconstructions.items(), (plain, model))}
    for name, row in comparison.items():
        print(f"{name}: MSE {row['test_mse']:.4f}, parametry {row['parameters']:,}")
    plot_images({"oryginał": data.x_test, **reconstructions}, output, "cae_reconstructions", show,
                "Rekonstrukcje: AE gęsty vs konwolucyjny")
    return {
        "sigma": SIGMA, "psnr_db": quality, "psnr_noisy": quality["zaszumione"], "psnr_dae": quality["DAE"],
        "psnr_plain_ae": quality["zwykły AE 32"],
        "dae_gain_over_input_db": quality["DAE"] - quality["zaszumione"],
        "dae_better_than_plain_ae": quality["DAE"] > quality["zwykły AE 32"],
        "upsampling_variants": shapes, "cae_decoder_output_shape": list(decoder.output_shape),
        "reconstruction": comparison,
        "cae_not_worse_with_fewer_parameters":
            comparison["CAE 32"]["test_mse"] <= comparison["AE gęsty 32"]["test_mse"]
            and comparison["CAE 32"]["parameters"] <= comparison["AE gęsty 32"]["parameters"],
        "histories": {"dae": {k: floats(v) for k, v in history_dae.items()},
                      "cae": {k: floats(v) for k, v in history_cae.items()}},
    }
