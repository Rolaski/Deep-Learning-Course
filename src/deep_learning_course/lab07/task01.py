"""Task 1: VAE - reparameterization trick (2.1), loss in a custom train_step (2.2), and the latent space."""

from pathlib import Path
from time import perf_counter

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras import layers, ops
from scipy.stats import norm

from deep_learning_course._plots import floats, save
from ._shared import SEED, Images, budget, load_mnist, noise, plot_grid

LATENT_DIM, BATCH = 2, 128


@keras.saving.register_keras_serializable("deep_learning_course")
class Sampling(layers.Layer):
    """z = mean + exp(0.5 * log_var) * eps, so gradients flow through the mean and the variance."""

    def __init__(self, seed=SEED, **kwargs):
        super().__init__(**kwargs)
        self.seed = seed
        self.seed_generator = keras.random.SeedGenerator(seed)

    def call(self, inputs):
        z_mean, z_log_var = inputs
        eps = keras.random.normal(ops.shape(z_mean), seed=self.seed_generator)
        return z_mean + ops.exp(0.5 * z_log_var) * eps

    def get_config(self):
        return {**super().get_config(), "seed": self.seed}


def vae_encoder(latent_dim=LATENT_DIM) -> keras.Model:
    inputs = keras.Input(shape=(28, 28, 1))
    x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(inputs)
    x = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Dense(16, activation="relu")(layers.Flatten()(x))
    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    return keras.Model(inputs, [z_mean, z_log_var, Sampling(name="z")([z_mean, z_log_var])], name="vae_encoder")


def vae_decoder(latent_dim=LATENT_DIM) -> keras.Model:
    inputs = keras.Input(shape=(latent_dim,))
    x = layers.Reshape((7, 7, 64))(layers.Dense(7 * 7 * 64, activation="relu")(inputs))
    x = layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(x)
    return keras.Model(inputs, layers.Conv2D(1, 3, padding="same", activation="sigmoid")(x), name="vae_decoder")


def reconstruction_loss(x, reconstruction):
    """BCE summed over pixels (not averaged, otherwise KL dominates) and averaged over the batch."""
    return ops.mean(ops.sum(keras.losses.binary_crossentropy(x, reconstruction), axis=(1, 2)))


def kl_divergence(z_mean, z_log_var):
    """KL(N(mean, var) || N(0, I)) summed over latent dimensions and averaged over the batch."""
    return ops.mean(ops.sum(-0.5 * (1 + z_log_var - ops.square(z_mean) - ops.exp(z_log_var)), axis=1))


class VAE(keras.Model):
    def __init__(self, encoder, decoder, beta=1.0, **kwargs):
        super().__init__(**kwargs)
        self.encoder, self.decoder, self.beta = encoder, decoder, beta
        self.trackers = [keras.metrics.Mean(name=name) for name in ("loss", "rec_loss", "kl_loss")]

    @property
    def metrics(self):
        return self.trackers  # Keras resets these at the start of every epoch

    def call(self, x, training=False):
        return self.decoder(self.encoder(x, training=training)[2], training=training)

    def losses_for(self, x, training):
        z_mean, z_log_var, z = self.encoder(x, training=training)
        reconstruction = reconstruction_loss(x, self.decoder(z, training=training))
        kl = kl_divergence(z_mean, z_log_var)
        return reconstruction + self.beta * kl, reconstruction, kl

    def _update(self, values):
        for tracker, value in zip(self.trackers, values):
            tracker.update_state(value)
        return {tracker.name: tracker.result() for tracker in self.trackers}

    def train_step(self, data):
        x = data[0] if isinstance(data, (tuple, list)) else data
        with tf.GradientTape() as tape:
            values = self.losses_for(x, training=True)
        gradients = tape.gradient(values[0], self.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_weights))
        return self._update(values)

    def test_step(self, data):
        x = data[0] if isinstance(data, (tuple, list)) else data
        return self._update(self.losses_for(x, training=False))


def train_vae(data: Images, epochs: int, beta: float = 1.0, verbose=0) -> tuple[VAE, dict]:
    keras.utils.set_random_seed(SEED)
    model = VAE(vae_encoder(), vae_decoder(), beta=beta)
    model.compile(optimizer=keras.optimizers.Adam(1e-3))
    # The test set is only monitored; no epoch or hyperparameter is selected with it.
    history = model.fit(data.x_train, epochs=epochs, batch_size=BATCH, validation_data=(data.x_test, data.x_test),
                        verbose=verbose).history
    return model, history


def train_and_save(task_dir: Path, fast: bool) -> tuple[VAE, dict]:
    model, history = train_vae(load_mnist(fast), budget(fast).vae_epochs, verbose=2)
    task_dir.mkdir(parents=True, exist_ok=True)
    model.encoder.save(task_dir / "vae_encoder.keras")
    model.decoder.save(task_dir / "vae_decoder.keras")
    return model, history


def trained_vae(task_dir: Path, fast: bool) -> VAE:
    """Load the VAE saved by task 1, training it when missing."""
    paths = [task_dir / f"vae_{part}.keras" for part in ("encoder", "decoder")]
    if all(path.exists() for path in paths):
        return VAE(*(keras.models.load_model(path) for path in paths))
    print("Brak VAE z zadania 1 - trening...", flush=True)
    return train_and_save(task_dir, fast)[0]


def latent_grid(decoder, size=15) -> np.ndarray:
    """Decode a grid of N(0, 1) quantiles, denser where the prior has more mass."""
    points = np.array([[norm.ppf(a), norm.ppf(b)] for b in np.linspace(0.95, 0.05, size)
                       for a in np.linspace(0.05, 0.95, size)], dtype="float32")
    images = decoder.predict(points, verbose=0).reshape(size, size, 28, 28)
    return images.transpose(0, 2, 1, 3).reshape(size * 28, size * 28)


def plot_latent(z_mean, labels, title, ax):
    points = ax.scatter(z_mean[:, 0], z_mean[:, 1], c=labels, cmap="tab10", s=3, alpha=0.7)
    ax.legend(*points.legend_elements(), title="cyfra", fontsize=7)
    ax.set_xlabel("$z_1$")
    ax.set_ylabel("$z_2$")
    ax.set_title(title)


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    shape = (20000, 2)
    sample = ops.convert_to_numpy(Sampling()([np.full(shape, 3.0, "float32"),
                                              np.full(shape, np.log(0.25), "float32")]))
    print(f"Test próbkowania: średnia {sample.mean():.3f} (3.0), odch. std. {sample.std():.3f} (0.5)")

    data = load_mnist(fast)
    start = perf_counter()
    model, history = train_and_save(output, fast)
    seconds = perf_counter() - start
    epochs = np.arange(1, len(history["loss"]) + 1)
    _, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for axis, key, title in zip(ax, ["loss", "rec_loss", "kl_loss"], ["strata całkowita", "rekonstrukcja (BCE)", "KL"]):
        axis.plot(epochs, history[key], "o-", ms=3, label="train")
        axis.plot(epochs, history[f"val_{key}"], "s--", ms=3, label="test (monitorowanie)")
        axis.set_title(f"VAE: {title}")
        axis.set_xlabel("epoka")
        axis.set_ylabel("wartość na obraz")
        axis.legend()
        axis.grid(alpha=0.3)
    save(output, "vae_history", show)

    z_mean, z_log_var, _ = model.encoder.predict(data.x_test, verbose=0)
    _, ax = plt.subplots(1, 2, figsize=(13, 5.8))
    plot_latent(z_mean, data.y_test, "VAE: z_mean obrazów testowych", ax[0])
    ax[1].imshow(latent_grid(model.decoder), cmap="gray")
    ax[1].set_title("Dekoder VAE: siatka kwantyli N(0, 1)")
    ax[1].axis("off")
    save(output, "latent_space", show)
    originals = data.x_test[:10]
    first, second = (model.predict(originals, verbose=0) for _ in range(2))
    plot_grid(np.concatenate([originals, first, second]), 3, 10, output, "reconstructions", show,
              "Rekonstrukcje VAE - każde wywołanie losuje inne z",
              row_titles=["oryginał", "losowanie 1", "losowanie 2"])
    plot_grid(model.decoder.predict(noise(32, LATENT_DIM, SEED), verbose=0), 4, 8, output, "random_samples", show,
              "VAE: 32 losowe próbki z N(0, I)")
    return {
        "sampling_mean": float(sample.mean()), "sampling_std": float(sample.std()),
        "epochs": len(epochs), "training_seconds": seconds,
        "final_loss": history["loss"][-1], "final_rec_loss": history["rec_loss"][-1],
        "final_kl_loss": history["kl_loss"][-1], "final_test_loss": history["val_loss"][-1],
        "loss_decreased": history["loss"][-1] < history["loss"][0], "kl_positive": min(history["kl_loss"]) > 0,
        "z_mean_average": floats(z_mean.mean(axis=0)), "z_mean_std": floats(z_mean.std(axis=0)),
        "average_sigma": floats(np.exp(0.5 * z_log_var).mean(axis=0)),
        "difference_between_two_draws": float(np.abs(first - second).mean()),
        "history": {k: floats(v) for k, v in history.items()},
    }
