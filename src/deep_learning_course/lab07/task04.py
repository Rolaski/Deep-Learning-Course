"""Task 4: DCGAN in Keras - generator (3.1), custom train_step (3.2), and training diagnostics."""

from pathlib import Path
from time import perf_counter

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras import layers, ops

from deep_learning_course._plots import floats, save
from ._shared import SEED, budget, load_fashion, noise, plot_grid


def build_discriminator() -> keras.Model:
    inputs = keras.Input(shape=(28, 28, 1))
    x = layers.LeakyReLU(negative_slope=0.2)(layers.Conv2D(64, 4, strides=2, padding="same")(inputs))
    x = layers.LeakyReLU(negative_slope=0.2)(layers.Conv2D(128, 4, strides=2, padding="same")(x))
    x = layers.Dropout(0.3)(layers.Flatten()(x))
    return keras.Model(inputs, layers.Dense(1)(x), name="discriminator")  # logit, no sigmoid


def build_generator(latent_dim: int) -> keras.Model:
    inputs = keras.Input(shape=(latent_dim,))
    x = layers.Dense(7 * 7 * 128, use_bias=False)(inputs)
    x = layers.LeakyReLU(negative_slope=0.2)(layers.BatchNormalization()(x))
    x = layers.Reshape((7, 7, 128))(x)
    x = layers.Conv2DTranspose(64, 4, strides=2, padding="same", use_bias=False)(x)
    x = layers.LeakyReLU(negative_slope=0.2)(layers.BatchNormalization()(x))
    outputs = layers.Conv2DTranspose(1, 4, strides=2, padding="same", activation="tanh")(x)
    return keras.Model(inputs, outputs, name="generator")


class GAN(keras.Model):
    def __init__(self, generator, discriminator, latent_dim, **kwargs):
        super().__init__(**kwargs)
        self.generator, self.discriminator, self.latent_dim = generator, discriminator, latent_dim
        self.seed_generator = keras.random.SeedGenerator(SEED)
        self.trackers = [keras.metrics.Mean(name=name) for name in ("d_loss", "g_loss", "D_real", "D_fake")]

    def compile(self, d_optimizer, g_optimizer, loss_fn):
        super().compile()
        self.d_optimizer, self.g_optimizer, self.loss_fn = d_optimizer, g_optimizer, loss_fn
        self.d_optimizer.build(self.discriminator.trainable_variables)
        self.g_optimizer.build(self.generator.trainable_variables)

    @property
    def metrics(self):
        return self.trackers

    def train_step(self, data):
        real = data[0] if isinstance(data, (tuple, list)) else data
        batch = ops.shape(real)[0]
        ones, zeros = ops.ones((batch, 1)), ops.zeros((batch, 1))

        z = keras.random.normal((batch, self.latent_dim), seed=self.seed_generator)
        with tf.GradientTape() as tape:
            fake = self.generator(z, training=True)
            real_logits = self.discriminator(real, training=True)
            fake_logits = self.discriminator(fake, training=True)
            # Label smoothing (0.9) keeps the discriminator from becoming overconfident.
            d_loss = self.loss_fn(0.9 * ones, real_logits) + self.loss_fn(zeros, fake_logits)
        weights = self.discriminator.trainable_weights
        self.d_optimizer.apply_gradients(zip(tape.gradient(d_loss, weights), weights))

        z = keras.random.normal((batch, self.latent_dim), seed=self.seed_generator)
        with tf.GradientTape() as tape:
            # Non-saturating loss: fakes labelled as real.
            g_loss = self.loss_fn(ones, self.discriminator(self.generator(z, training=True), training=True))
        weights = self.generator.trainable_weights
        self.g_optimizer.apply_gradients(zip(tape.gradient(g_loss, weights), weights))

        values = [d_loss, g_loss, ops.mean(ops.sigmoid(real_logits)), ops.mean(ops.sigmoid(fake_logits))]
        for tracker, value in zip(self.trackers, values):
            tracker.update_state(value)
        return {tracker.name: tracker.result() for tracker in self.trackers}


class SampleMonitor(keras.callbacks.Callback):
    """Images generated after every epoch from the same fixed noise."""

    def __init__(self, latent_dim, count=8):
        super().__init__()
        self.z, self.snapshots = noise(count, latent_dim, seed=123), []

    def on_epoch_end(self, epoch, logs=None):
        self.snapshots.append(ops.convert_to_numpy(self.model.generator(self.z, training=False)))


def build_gan(latent_dim: int) -> GAN:
    keras.utils.set_random_seed(SEED)
    model = GAN(build_generator(latent_dim), build_discriminator(), latent_dim)
    model.compile(d_optimizer=keras.optimizers.Adam(2e-4, beta_1=0.5),
                  g_optimizer=keras.optimizers.Adam(2e-4, beta_1=0.5),
                  loss_fn=keras.losses.BinaryCrossentropy(from_logits=True))
    return model


def train_and_save(task_dir: Path, fast: bool):
    limits, images = budget(fast), load_fashion(fast).x_train
    model, monitor = build_gan(limits.gan_latent), SampleMonitor(limits.gan_latent)
    dataset = (tf.data.Dataset.from_tensor_slices(images).shuffle(len(images), seed=SEED)
               .batch(limits.gan_batch, drop_remainder=True).prefetch(tf.data.AUTOTUNE))
    history = model.fit(dataset, epochs=limits.gan_epochs, callbacks=[monitor], shuffle=False, verbose=2).history
    task_dir.mkdir(parents=True, exist_ok=True)
    model.generator.save(task_dir / "generator.keras")
    return model, history, monitor


def trained_generator(task_dir: Path, fast: bool) -> keras.Model:
    """Load the generator saved by task 4, training the GAN when missing."""
    path = task_dir / "generator.keras"
    if path.exists():
        return keras.models.load_model(path)
    print("Brak generatora z zadania 4 - trening GAN...", flush=True)
    return train_and_save(task_dir, fast)[0].generator


def generate(generator, count: int, seed: int) -> np.ndarray:
    return generator.predict(noise(count, generator.input_shape[1], seed), batch_size=256, verbose=0)


def plot_diagnostics(history: dict, output: Path, show: bool):
    epochs = np.arange(1, len(history["d_loss"]) + 1)
    _, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(epochs, history["d_loss"], "o-", ms=3, label="strata D")
    ax[0].plot(epochs, history["g_loss"], "s-", ms=3, label="strata G")
    ax[0].set_ylabel("BCE")
    ax[0].set_title("Straty DCGAN")
    ax[1].plot(epochs, history["D_real"], "o-", ms=3, label="D(x) - prawdziwe")
    ax[1].plot(epochs, history["D_fake"], "s-", ms=3, label="D(G(z)) - fałszywe")
    ax[1].axhline(0.5, color="gray", ls="--", label="równowaga 0.5")
    ax[1].set_ylabel("średnie prawdopodobieństwo")
    ax[1].set_title("Wyjście dyskryminatora")
    for axis in ax:
        axis.set_xlabel("epoka")
        axis.legend()
        axis.grid(alpha=0.3)
    save(output, "gan_diagnostics", show)


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    limits = budget(fast)
    print(f"DCGAN: {limits.gan_epochs} epok, latent {limits.gan_latent}...", flush=True)
    start = perf_counter()
    model, history, monitor = train_and_save(output, fast)
    seconds = perf_counter() - start
    plot_diagnostics(history, output, show)
    shown = sorted(set(np.linspace(0, len(monitor.snapshots) - 1, 6).astype(int)))
    plot_grid(np.concatenate([monitor.snapshots[i] for i in shown]), len(shown), 8, output, "sample_evolution", show,
              "DCGAN: próbki z ustalonego szumu w kolejnych epokach", limits=(-1, 1),
              row_titles=[f"epoka {i + 1}" for i in shown])
    samples = generate(model.generator, 32, seed=7)
    plot_grid(samples, 4, 8, output, "samples", show, "DCGAN: 32 nowe próbki Fashion-MNIST", limits=(-1, 1))
    final = {key: values[-1] for key, values in history.items()}
    return {
        "generator_output_shape": list(model.generator.output_shape),
        "generator_parameters": model.generator.count_params(),
        "discriminator_parameters": model.discriminator.count_params(),
        "output_range": [float(samples.min()), float(samples.max())],
        "epochs": limits.gan_epochs, "training_seconds": seconds, "seconds_per_epoch": seconds / limits.gan_epochs,
        **{f"final_{key}": value for key, value in final.items()},
        "discriminator_won": final["d_loss"] < 0.3 and final["D_fake"] < 0.05,
        "loss_note": "Straty G i D opisują grę dwóch sieci, a nie jakość obrazów; jakość oceniają próbki z ustalonego "
                     "szumu, entropia klas (zadanie 5) i FID-lite (zadanie dodatkowe).",
        "history": {k: floats(v) for k, v in history.items()},
    }
