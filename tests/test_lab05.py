"""Lab 05 checks of early stopping, thresholds, leakage experiments, and corrected intervals."""

import unittest

import numpy as np
import torch
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold

from deep_learning_course.lab05._shared import load_cancer
from deep_learning_course.lab05.task01 import MLP, TabularDataset, early_stopping_check, make_loaders
from deep_learning_course.lab05.task02 import platt_scaling, threshold_for_recall
from deep_learning_course.lab05.task04 import folds_with_shared_groups, grouped_data, oversample
from deep_learning_course.lab05.task05 import TorchMLPClassifier, bootstrap_ci, fold_intervals


class Lab05Tests(unittest.TestCase):
    def test_split_encoding_and_scaler(self):
        data = load_cancer()
        self.assertEqual([len(data.y_train), len(data.y_val), len(data.y_test)], [341, 114, 114])
        self.assertAlmostEqual(data.y_dev.mean(), 0.373, places=2)  # 1 = malignant, the minority class
        np.testing.assert_allclose(data.scaled("train").mean(axis=0), 0, atol=1e-9)
        self.assertGreater(np.abs(data.scaled("val").mean(axis=0)).max(), 0.01)

    def test_dataset_and_loaders(self):
        x, y = TabularDataset(np.zeros((5, 3)), np.arange(5))[2]
        self.assertEqual((x.shape, y.shape, x.dtype, y.item()), ((3,), (1,), torch.float32, 2.0))
        train, _, _ = make_loaders(load_cancer())
        xb, yb = next(iter(train))
        self.assertEqual((tuple(xb.shape), tuple(yb.shape), len(train)), ((32, 30), (32, 1), 11))
        self.assertEqual(sum(p.numel() for p in MLP(30).parameters()), 30 * 64 + 64 + 64 * 32 + 32 + 32 + 1)

    def test_early_stopping_restores_a_copy(self):
        check = early_stopping_check()
        self.assertEqual(check["decisions"], [False] * 5 + [True])
        self.assertEqual((check["best_epoch"], check["restored_weight"]), (3, 3.0))

    def test_threshold_reaches_recall_with_best_precision(self):
        y, p = np.array([0, 0, 1, 0, 1, 1]), np.array([0.1, 0.3, 0.4, 0.5, 0.8, 0.9])
        self.assertAlmostEqual(threshold_for_recall(y, p, 0.98), 0.4)
        self.assertAlmostEqual(threshold_for_recall(y, p, 0.6), 0.8)

    def test_platt_scaling_is_monotonic(self):
        logits = np.linspace(-3, 3, 40)
        calibrated = platt_scaling(logits, (logits > 0.2).astype(int), logits)
        self.assertTrue(np.all(np.diff(calibrated) > 0))

    def test_oversampling_and_group_folds(self):
        x, y = np.arange(20).reshape(10, 2), np.array([1] * 2 + [0] * 8)
        x_new, y_new = oversample(x, y, np.random.default_rng(0))
        self.assertEqual((len(x_new), y_new.mean()), (16, 0.5))
        x, y, groups = grouped_data(fast=True)
        self.assertEqual(folds_with_shared_groups(GroupKFold(5).split(x, y, groups), groups), 0)
        self.assertEqual(folds_with_shared_groups(KFold(5, shuffle=True, random_state=0).split(x), groups), 5)

    def test_corrected_interval_is_wider(self):
        result = fold_intervals([0.9, 0.92, 0.94, 0.91, 0.93], n_test=1, n_train=4)
        naive, corrected = (np.diff(result[key])[0] for key in ("naive", "corrected"))
        self.assertAlmostEqual(corrected / naive, np.sqrt(0.45 / 0.2), places=6)

    def test_bootstrap_interval_is_reproducible(self):
        y, p = np.array([0, 1] * 20), np.linspace(0, 1, 40)
        accuracy = lambda a, b: float(np.mean(a == (b > 0.5)))
        first, second = (bootstrap_ci(y, p, accuracy, 100)[0] for _ in range(2))
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], first[1])

    def test_estimator_follows_sklearn_rules(self):
        x = np.random.default_rng(0).normal(size=(80, 4))
        y = np.where(x[:, 0] > 0, "b", "a")
        model = clone(TorchMLPClassifier(hidden=(8,), max_epochs=3)).fit(x, y)
        probabilities = model.predict_proba(x)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
        self.assertEqual(set(model.predict(x)) - {"a", "b"}, set())


if __name__ == "__main__":
    unittest.main()
