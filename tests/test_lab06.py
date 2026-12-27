"""Lab 06 checks of PCA helpers, autoencoder shapes, and quality measures (no dataset downloads)."""

import tempfile
import unittest
from pathlib import Path

import keras
import numpy as np

from deep_learning_course.lab06._shared import mse_per_sample
from deep_learning_course.lab06.extra import sparse_autoencoder
from deep_learning_course.lab06.task01 import components_for, fit_pca, pca_reconstruct, svd_check
from deep_learning_course.lab06.task02 import dense_autoencoder, trained_autoencoder
from deep_learning_course.lab06.task03 import linear_autoencoder, principal_angles
from deep_learning_course.lab06.task04 import purity
from deep_learning_course.lab06.task05 import add_noise, conv_autoencoder, psnr, transposed_shapes


class Lab06Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_pca_matches_svd_and_reconstructs_low_rank_data(self):
        x = self.rng.normal(size=(60, 6)) @ np.diag([6, 5, 4, 3, 2, 1])
        self.assertTrue(svd_check(x)["matches"])
        low_rank = self.rng.normal(size=(50, 2)) @ self.rng.normal(size=(2, 8)) + 3
        np.testing.assert_allclose(pca_reconstruct(fit_pca(low_rank, 2), low_rank), low_rank, atol=1e-8)
        self.assertEqual(components_for(np.array([0.5, 0.8, 0.95, 1.0]), 0.8), 2)

    def test_mse_and_psnr(self):
        x, y = np.zeros((2, 4)), np.array([[0.1] * 4, [0.0] * 4])
        np.testing.assert_allclose(mse_per_sample(x, y), [0.01, 0])
        self.assertAlmostEqual(psnr(x[:1], y[:1]), 20)

    def test_dense_autoencoder(self):
        model, encoder, decoder = dense_autoencoder(32)
        self.assertEqual((encoder.output_shape, decoder.output_shape), ((None, 32), (None, 784)))
        self.assertEqual(encoder.count_params(), 785 * 512 + 513 * 256 + 257 * 32)
        x = self.rng.random((3, 784)).astype("float32")
        np.testing.assert_allclose(model.predict(x, verbose=0),
                                   decoder.predict(encoder.predict(x, verbose=0), verbose=0), atol=1e-5)

    def test_saved_autoencoder_is_loaded(self):
        with tempfile.TemporaryDirectory() as folder:
            _, encoder, decoder = dense_autoencoder(2)
            encoder.save(Path(folder) / "ae2_encoder.keras")
            decoder.save(Path(folder) / "ae2_decoder.keras")
            _, loaded, _ = trained_autoencoder(Path(folder), 2, fast=True)
            x = self.rng.random((2, 784)).astype("float32")
            np.testing.assert_allclose(loaded.predict(x, verbose=0), encoder.predict(x, verbose=0), atol=1e-6)

    def test_linear_autoencoder_and_angles(self):
        self.assertEqual(linear_autoencoder(16).count_params(), 785 * 16 + 17 * 784)
        basis = np.linalg.qr(self.rng.normal(size=(20, 3)))[0].T
        mixed = self.rng.normal(size=(3, 3)) @ basis  # another basis of the same subspace
        self.assertLess(principal_angles(mixed, basis).max(), 1e-4)
        np.testing.assert_allclose(principal_angles(np.eye(4)[:2], np.eye(4)[2:]), 90)

    def test_convolutional_autoencoder_shapes(self):
        _, encoder, decoder = conv_autoencoder(32)
        self.assertEqual((encoder.output_shape, decoder.output_shape), ((None, 32), (None, 28, 28, 1)))
        variants = transposed_shapes()
        self.assertEqual([v["shape"] for v in variants.values()], [[14, 14, 32], [15, 15, 32], [14, 14, 32]])
        self.assertEqual({v["parameters"] for v in variants.values()}, {(3 * 3 * 64 + 1) * 32})

    def test_noise_purity_and_sparsity_penalty(self):
        noisy = add_noise(np.full((4, 10), 0.5, "float32"), self.rng)
        self.assertTrue(noisy.dtype == np.float32 and 0 <= noisy.min() and noisy.max() <= 1)
        self.assertAlmostEqual(purity(np.array([[8, 1], [2, 9]])), 17 / 20)
        _, encoder, _ = sparse_autoencoder(1e-4)
        self.assertIsInstance(encoder.get_layer("z").activity_regularizer, keras.regularizers.L1)


if __name__ == "__main__":
    unittest.main()
