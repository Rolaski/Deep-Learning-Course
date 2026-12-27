"""Lab 07 checks of the VAE loss, GAN training steps, interpolation, and FID-lite (no dataset downloads)."""

import tempfile
import unittest
from pathlib import Path

import keras
import numpy as np
import torch
from keras import ops
from scipy.linalg import sqrtm

from deep_learning_course.lab07.extra import frechet_distance
from deep_learning_course.lab07.task01 import (VAE, Sampling, kl_divergence, reconstruction_loss, vae_decoder,
                                               vae_encoder)
from deep_learning_course.lab07.task02 import linear_path
from deep_learning_course.lab07.task04 import build_gan, build_generator
from deep_learning_course.lab07.task05 import normalized_entropy, slerp
from deep_learning_course.lab07.task06 import DEVICE, Discriminator, Generator, gan_step


def snapshot(model):
    return [np.array(w) for w in model.get_weights()]


class Lab07Tests(unittest.TestCase):
    def test_sampling(self):
        z = ops.convert_to_numpy(Sampling()([np.full((20000, 2), 3.0, "float32"),
                                             np.full((20000, 2), np.log(0.25), "float32")]))
        self.assertAlmostEqual(z.mean(), 3.0, delta=0.02)
        self.assertAlmostEqual(z.std(), 0.5, delta=0.02)

    def test_vae_losses(self):
        zeros = np.zeros((4, 2), "float32")
        self.assertAlmostEqual(float(kl_divergence(zeros, zeros)), 0, places=6)
        self.assertAlmostEqual(float(kl_divergence(zeros + 1, zeros)), 1.0, places=5)  # 2 dims * mean^2 / 2
        x, half = np.zeros((2, 28, 28, 1), "float32"), np.full((2, 28, 28, 1), 0.5, "float32")
        self.assertAlmostEqual(float(reconstruction_loss(x, half)), 784 * np.log(2), delta=0.1)  # summed over pixels

    def test_vae_trains_and_encoder_reloads(self):
        x = np.random.default_rng(0).random((32, 28, 28, 1)).astype("float32")
        model = VAE(vae_encoder(), vae_decoder(), beta=2.0)
        model.compile(optimizer=keras.optimizers.Adam(1e-3))
        history = model.fit(x, epochs=1, batch_size=16, validation_data=(x, x), verbose=0).history
        self.assertAlmostEqual(history["loss"][0], history["rec_loss"][0] + 2 * history["kl_loss"][0], places=1)
        self.assertIn("val_kl_loss", history)
        with tempfile.TemporaryDirectory() as folder:
            model.encoder.save(Path(folder) / "encoder.keras")
            loaded = keras.models.load_model(Path(folder) / "encoder.keras")
        np.testing.assert_allclose(loaded.predict(x, verbose=0)[0], model.encoder.predict(x, verbose=0)[0], atol=1e-5)

    def test_generator_and_gan_step(self):
        self.assertEqual(build_generator(64).output_shape, (None, 28, 28, 1))
        gan = build_gan(8)
        before = snapshot(gan.generator), snapshot(gan.discriminator)
        history = gan.fit(np.zeros((16, 28, 28, 1), "float32"), batch_size=8, epochs=1, verbose=0).history
        self.assertEqual(set(history), {"d_loss", "g_loss", "D_real", "D_fake"})
        for old, network in zip(before, (gan.generator, gan.discriminator)):
            self.assertTrue(any(not np.allclose(a, b) for a, b in zip(old, network.get_weights())))

    def test_interpolation(self):
        a, b = np.random.default_rng(0).normal(size=(2, 256))
        np.testing.assert_allclose(linear_path(a, b)[[0, -1]], [a, b])
        np.testing.assert_allclose(slerp(a, b, 0), a)
        np.testing.assert_allclose(slerp(a, b, 1), b)
        shell = np.sqrt(256)
        self.assertAlmostEqual(np.linalg.norm(slerp(a, b, 0.5)) / shell, 1, delta=0.1)
        self.assertLess(np.linalg.norm((a + b) / 2) / shell, 0.8)

    def test_entropy_and_frechet_distance(self):
        self.assertAlmostEqual(normalized_entropy(np.full(10, 0.1)), 1)
        self.assertAlmostEqual(normalized_entropy(np.eye(10)[0]), 0)
        rng = np.random.default_rng(0)
        x = rng.normal(size=(500, 4))
        self.assertAlmostEqual(frechet_distance(x, x), 0, places=5)
        self.assertAlmostEqual(frechet_distance(x, x + 2), 16, places=5)  # only the means differ: 4 * 2^2
        y = x @ rng.normal(size=(4, 4))
        root = np.real(sqrtm(np.cov(x, rowvar=False) @ np.cov(y, rowvar=False)))
        expected = (np.sum((x.mean(axis=0) - y.mean(axis=0))**2)
                    + np.trace(np.cov(x, rowvar=False) + np.cov(y, rowvar=False) - 2 * root))
        self.assertAlmostEqual(frechet_distance(x, y), expected, places=5)
        padded = [np.pad(features, ((0, 0), (0, 2))) for features in (x, y)]  # inactive features, singular covariance
        self.assertAlmostEqual(frechet_distance(*padded), expected, places=5)

    def test_pytorch_step(self):
        torch.manual_seed(0)
        generator, discriminator = Generator().to(DEVICE), Discriminator().to(DEVICE)
        optimizers = [torch.optim.Adam(m.parameters(), lr=2e-4) for m in (generator, discriminator)]
        before = [[p.detach().clone() for p in m.parameters()] for m in (generator, discriminator)]
        losses = gan_step(generator, discriminator, *optimizers, torch.zeros(8, 1, 28, 28, device=DEVICE),
                          torch.nn.BCEWithLogitsLoss())
        self.assertTrue(np.all(np.isfinite(losses)))
        for old, model in zip(before, (generator, discriminator)):
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(old, model.parameters())))


if __name__ == "__main__":
    unittest.main()
