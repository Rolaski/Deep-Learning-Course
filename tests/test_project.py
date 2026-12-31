"""Mini-project checks of the data split, scores, saved runs, and statistics (no dataset downloads)."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from deep_learning_course._menu import module_path
from deep_learning_course.lab06.task02 import dense_autoencoder
from project._shared import (Images, autoencoder_scores, baseline_scores, cached_scores, detection_metrics, knn_score,
                             normal_split, paired_gain, summarize)
from project.task01 import auc_against_classes, verify_hypothesis


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_split_excludes_anomaly_and_does_not_overlap(self):
        labels = np.arange(200) % 10
        x = np.column_stack([np.arange(200), labels])
        train, val = normal_split(Images(x, labels, x, labels), anomaly=3, seed=1)
        self.assertEqual((len(train), len(val)), (162, 18))
        self.assertNotIn(3, np.concatenate([train, val])[:, 1])
        self.assertFalse(set(train[:, 0]) & set(val[:, 0]))
        other, _ = normal_split(Images(x, labels, x, labels), anomaly=3, seed=2)
        self.assertFalse(np.array_equal(train, other))

    def test_knn_score(self):
        reference = np.array([[0.0], [1.0], [10.0]])
        np.testing.assert_allclose(knn_score(reference, np.array([[0.0], [20.0]]), neighbours=2), [0.5, 14.5])

    def test_autoencoder_seed_changes_weights(self):
        first, same, other = (dense_autoencoder(4, seed=s)[1].get_weights()[0] for s in (1, 1, 2))
        np.testing.assert_array_equal(first, same)
        self.assertFalse(np.allclose(first, other))

    def test_scores_have_one_value_per_image(self):
        train, val, test = (self.rng.random((n, 784)).astype("float32") for n in (60, 12, 9))
        for sigma, prefix in [(0.0, "ae"), (0.5, "dae")]:
            scores = autoencoder_scores(train, val, test, seed=1, epochs=1, prefix=prefix, sigma=sigma)
            for kind in ("error", "knn"):
                self.assertEqual(scores[f"{prefix}_{kind}_val"].shape, (12,))
                self.assertEqual(scores[f"{prefix}_{kind}_test"].shape, (9,))
        self.assertEqual({len(v) for v in baseline_scores(train, val, test).values()}, {12, 9})

    def test_finished_run_is_loaded_and_changed_settings_recompute(self):
        with tempfile.TemporaryDirectory() as folder:
            path, compute = Path(folder) / "runs" / "a.npz", Mock(return_value={"s": np.arange(3)})
            for settings, calls in [({"k": 5}, 1), ({"k": 5}, 1), ({"k": 7}, 2)]:
                np.testing.assert_array_equal(cached_scores(path, settings, compute)["s"], [0, 1, 2])
                self.assertEqual(compute.call_count, calls)

    def test_metrics_use_validation_threshold(self):
        metrics = detection_metrics(np.linspace(0, 1, 101), np.array([0.1, 0.99, 0.5, 2.0]),
                                    np.array([False, False, True, True]))
        self.assertEqual(metrics, {"roc_auc": 0.75, "recall": 0.5, "false_alarm_rate": 0.5})

    def test_summary_averages_classes_before_seeds(self):
        row = summarize({"m": {"roc_auc": np.array([[0.4, 0.6], [0.8, 1.0]])}})["m"]["roc_auc"]
        self.assertAlmostEqual(row["mean"], 0.7)
        self.assertAlmostEqual(row["std"], np.std([0.6, 0.8], ddof=1))

    def test_hypothesis_verdicts(self):
        old = 0.7 + 0.01 * self.rng.random((10, 3))
        spread = np.linspace(0.8, 1.2, 10)[:, None]
        for gain, verdict in [(0.1, "potwierdzona"), (0.02, "potwierdzona częściowo"), (0.0, "niepotwierdzona"),
                              (-0.1, "niepotwierdzona")]:
            with self.subTest(gain=gain):
                self.assertEqual(verify_hypothesis(paired_gain(old + gain * spread, old))[0], verdict)

    def test_auc_against_single_classes(self):
        y_test, score = np.array([0, 0, 1, 1, 2, 2]), np.array([5.0, 6.0, 1.0, 2.0, 8.0, 9.0])
        result = auc_against_classes([score, score], y_test, anomaly=0)
        np.testing.assert_array_equal(result[:3], [np.nan, 1, 0])

    def test_module_paths(self):
        self.assertEqual((module_path("06", "task01"), module_path("project", "task01")),
                         ("deep_learning_course.lab06.task01", "project.task01"))


if __name__ == "__main__":
    unittest.main()
