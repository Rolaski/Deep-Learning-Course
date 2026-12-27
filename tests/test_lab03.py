"""Lab 03 checks of model construction and parameter counts (no dataset downloads)."""

import unittest

import keras

from deep_learning_course.lab03._shared import best_epoch, dense_parameters, fashion_mlp, regression_mlp
from deep_learning_course.lab03.task01 import explain_errors
from deep_learning_course.lab03.task03 import explain_stopping
from deep_learning_course.lab03.task04 import explain_learning_rates
from deep_learning_course.lab03.task05 import build_regularized, summary, verify_hypothesis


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

    def test_error_and_stopping_explanations(self):
        pair = {"true": "Koszula", "predicted": "Sweter", "count": 7}
        self.assertIn("ubrania na górną część ciała", explain_errors([pair], 5, 15))
        self.assertNotIn("ubrania", explain_errors([{**pair, "true": "Torba"}], 5, 5))
        self.assertIn("po 3 z 200 epok", explain_stopping([1.0, 0.5, 0.6], 200, 1))
        self.assertIn("min_delta", explain_stopping([1.0, 0.5, 0.4, 0.39], 4, 2))

    def test_learning_rate_explanation(self):
        text = explain_learning_rates({1e-4: [1.0, 0.8, 0.6], 1e-3: [0.6, 0.4, 0.2], 1e-1: [2.0, 0.8, 0.9]})
        self.assertIn("Za mały jest lr = 0.0001", text)
        self.assertIn("Za duży jest lr = 0.1", text)
        self.assertIn("rośnie w 1 z 2", text)
        self.assertIn("Za duży jest lr = 0.1", explain_learning_rates({1e-3: [0.6, 0.4], 1e-1: [2.0, float("nan")]}))

    def test_regularization_hypothesis(self):
        def row(train, val, loss):
            return summary({"accuracy": train, "val_accuracy": val, "val_loss": loss})
        table = {"bez regularyzacji": row([0.8, 0.96], [0.8, 0.8], [0.5, 1.0]),
                 "Dropout 0.5": row([0.7, 0.85], [0.8, 0.8], [0.5, 0.6]),
                 "L2 1e-3": row([0.8, 0.95], [0.8, 0.8], [0.5, 0.7]),
                 "BatchNorm": row([0.96, 0.99], [0.8, 0.8], [0.5, 0.8])}
        self.assertIn("Hipoteza potwierdzona.", verify_hypothesis(table))
        table["BatchNorm"] = row([0.7, 0.8], [0.8, 0.8], [0.5, 0.8])
        self.assertIn("potwierdzona częściowo", verify_hypothesis(table))


if __name__ == "__main__":
    unittest.main()
