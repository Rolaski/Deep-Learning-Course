"""Lab 03 checks of model construction and parameter counts (no dataset downloads)."""

import unittest

import keras

from deep_learning_course.lab03._shared import best_epoch, dense_parameters, fashion_mlp, regression_mlp
from deep_learning_course.lab03.task05 import build_regularized


class Lab03Tests(unittest.TestCase):
    def test_parameter_counts(self):
        self.assertEqual(fashion_mlp([128]).count_params(), 101_770)
        self.assertEqual(fashion_mlp([256, 128]).count_params(), dense_parameters([784, 256, 128, 10]))
        self.assertEqual(regression_mlp().count_params(), dense_parameters([8, 64, 64, 1]))

    def test_regularized_variants(self):
        plain = build_regularized()
        self.assertEqual(plain.count_params(), dense_parameters([784, 512, 512, 512, 10]))
        batchnorm = build_regularized(batchnorm=True, dropout=0.3)
        kinds = [type(layer).__name__ for layer in batchnorm.layers]
        self.assertEqual(kinds[1:5], ["Dense", "BatchNormalization", "Activation", "Dropout"])
        self.assertEqual(batchnorm.count_params() - plain.count_params(), 3 * 4 * 512)
        l2 = build_regularized(l2=1e-3)
        self.assertIsInstance(l2.layers[1].kernel_regularizer, keras.regularizers.L2)

    def test_best_epoch(self):
        history = {"val_loss": [3.0, 1.0, 2.0], "val_accuracy": [0.1, 0.2, 0.3]}
        self.assertEqual(best_epoch(history), 2)
        self.assertEqual(best_epoch(history, "val_accuracy", "max"), 3)


if __name__ == "__main__":
    unittest.main()
