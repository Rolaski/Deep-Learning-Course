"""Data, anomaly scores, saved runs, and statistics shared by both mini-project tasks.

One run = one Fashion-MNIST class treated as the anomaly + one random seed. Models see only the remaining nine
classes. All settings below were fixed before the first run; the test set is used only for the final evaluation.
"""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from deep_learning_course._plots import save
from deep_learning_course.lab04._shared import FASHION_NAMES
from deep_learning_course.lab06._shared import BATCH, early_stopping, mse_per_sample
from deep_learning_course.lab06.task01 import fit_pca, pca_reconstruct
from deep_learning_course.lab06.task02 import dense_autoencoder
from deep_learning_course.lab06.task05 import SIGMA, add_noise

LATENT = 16       # as in the Lab 06 detector; PCA uses the same number of components
NEIGHBOURS = 5
PERCENTILE = 95   # threshold: percentile of the score on held-out normal images
ALPHA = 0.05

METHODS = {
    "ae_error": "AE: błąd rekonstrukcji",
    "ae_knn": "AE: kNN w latencie",
    "pca_error": "PCA: błąd rekonstrukcji",
    "pixel_knn": "kNN na pikselach",
    "dae_error": "DAE: błąd rekonstrukcji",
    "dae_knn": "DAE: kNN w latencie",
}


def anomaly_classes(fast: bool) -> list[int]:
    return [0, 1, 8] if fast else list(range(10))


def seeds(fast: bool) -> list[int]:
    return [1, 2] if fast else [1, 2, 3]


def max_epochs(fast: bool) -> int:
    return 1 if fast else 20


@dataclass
class Images:
    """Fashion-MNIST in [0, 1] flattened to 784 features."""
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


@lru_cache(maxsize=2)
def load_images(fast: bool = False) -> Images:
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    if fast:
        x_train, y_train, x_test, y_test = x_train[:2000], y_train[:2000], x_test[:500], y_test[:500]
    x_train, x_test = (x.reshape(len(x), -1).astype("float32") / 255.0 for x in (x_train, x_test))
    return Images(x_train, y_train, x_test, y_test)


def normal_split(images: Images, anomaly: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Training and validation images of the nine normal classes (90% / 10%)."""
    normal = images.x_train[images.y_train != anomaly]
    order = np.random.default_rng(seed).permutation(len(normal))
    held_out = len(normal) // 10
    return normal[order[held_out:]], normal[order[:held_out]]


def knn_score(reference, queries, neighbours: int = NEIGHBOURS) -> np.ndarray:
    """Mean Euclidean distance to the nearest training points; large = unusual."""
    model = NearestNeighbors(n_neighbors=neighbours, algorithm="brute").fit(reference)
    return model.kneighbors(queries)[0].mean(axis=1)


def baseline_scores(x_train, x_val, x_test) -> dict[str, np.ndarray]:
    """Scores without a neural network: PCA reconstruction error and kNN on raw pixels."""
    pca = fit_pca(x_train, LATENT)
    scores = {}
    for part, x in [("val", x_val), ("test", x_test)]:
        scores[f"pca_error_{part}"] = mse_per_sample(x, pca_reconstruct(pca, x))
        scores[f"pixel_knn_{part}"] = knn_score(x_train, x)
    return scores


def autoencoder_scores(x_train, x_val, x_test, seed: int, epochs: int, prefix: str = "ae",
                       sigma: float = 0.0) -> dict[str, np.ndarray]:
    """Train one autoencoder and score images in two ways, so both methods use exactly the same network.

    With sigma > 0 the inputs are noisy and the targets clean (denoising autoencoder); scoring uses clean images.
    """
    keras.backend.clear_session()
    model, encoder, _ = dense_autoencoder(LATENT, name=prefix, seed=seed)
    rng = np.random.default_rng(seed)
    train_input, val_input = (add_noise(x, rng, sigma) if sigma else x for x in (x_train, x_val))
    history = model.fit(train_input, x_train, epochs=epochs, batch_size=BATCH, validation_data=(val_input, x_val),
                        callbacks=early_stopping(), verbose=0).history

    codes = encoder.predict(x_train, batch_size=1024, verbose=0)
    scaler = StandardScaler().fit(codes)  # the scale of latent axes is arbitrary
    codes = scaler.transform(codes)
    scores = {f"{prefix}_epochs": np.array(len(history["loss"]))}
    for part, x in [("val", x_val), ("test", x_test)]:
        scores[f"{prefix}_error_{part}"] = mse_per_sample(x, model.predict(x, batch_size=1024, verbose=0))
        z = scaler.transform(encoder.predict(x, batch_size=1024, verbose=0))
        scores[f"{prefix}_knn_{part}"] = knn_score(codes, z)
    return scores


def cached_scores(path: Path, settings: dict, compute) -> dict[str, np.ndarray]:
    """Load a finished run or compute and save it; an interrupted project continues where it stopped."""
    signature = json.dumps(settings, sort_keys=True)
    if path.exists():
        with np.load(path) as saved:
            if str(saved["settings"]) == signature:
                return {name: saved[name] for name in saved.files if name != "settings"}
    scores = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"unfinished_{path.name}")
    np.savez_compressed(temporary, settings=signature, **scores)
    temporary.replace(path)
    return scores


def all_runs(project_dir: Path, variant: str, fast: bool) -> dict[tuple[int, int], dict[str, np.ndarray]]:
    """Scores of every (anomaly class, seed) pair; variant is 'ae' (with the baselines) or 'dae'."""
    images = load_images(fast)
    pairs = [(anomaly, seed) for anomaly in anomaly_classes(fast) for seed in seeds(fast)]
    runs = {}
    for number, (anomaly, seed) in enumerate(pairs, start=1):
        settings = {"latent": LATENT, "neighbours": NEIGHBOURS, "epochs": max_epochs(fast), "batch": BATCH,
                    "sigma": SIGMA if variant == "dae" else 0.0, "train_images": len(images.x_train)}

        def compute(anomaly=anomaly, seed=seed):
            x_train, x_val = normal_split(images, anomaly, seed)
            if variant == "dae":
                return autoencoder_scores(x_train, x_val, images.x_test, seed, max_epochs(fast), "dae", SIGMA)
            return {**baseline_scores(x_train, x_val, images.x_test),
                    **autoencoder_scores(x_train, x_val, images.x_test, seed, max_epochs(fast))}

        runs[anomaly, seed] = cached_scores(project_dir / "runs" / f"{variant}_class{anomaly}_seed{seed}.npz",
                                            settings, compute)
        print(f"[{number}/{len(pairs)}] {variant.upper()}, anomalia: {FASHION_NAMES[anomaly]}, ziarno {seed}",
              flush=True)
    return runs


def detection_metrics(val_score, test_score, is_anomaly) -> dict[str, float]:
    """ROC-AUC, and recall / false alarms for a threshold chosen on normal validation images only."""
    flagged = test_score > np.percentile(val_score, PERCENTILE)
    return {"roc_auc": float(roc_auc_score(is_anomaly, test_score)), "recall": float(flagged[is_anomaly].mean()),
            "false_alarm_rate": float(flagged[~is_anomaly].mean())}


def metric_tables(runs: dict, methods: list[str], fast: bool) -> dict[str, dict[str, np.ndarray]]:
    """{method: {metric: array of shape (classes, seeds)}}"""
    y_test = load_images(fast).y_test
    tables = {}
    for method in methods:
        rows = [[detection_metrics(runs[c, s][f"{method}_val"], runs[c, s][f"{method}_test"], y_test == c)
                 for s in seeds(fast)] for c in anomaly_classes(fast)]
        tables[method] = {metric: np.array([[cell[metric] for cell in row] for row in rows])
                          for metric in ("roc_auc", "recall", "false_alarm_rate")}
    return tables


def summarize(tables: dict) -> dict:
    """Average over classes first; mean ± standard deviation is then computed over the seeds."""
    summary = {}
    for method, metrics in tables.items():
        summary[method] = {}
        for metric, values in metrics.items():
            by_seed = values.mean(axis=0)
            summary[method][metric] = {"mean": float(by_seed.mean()), "std": float(by_seed.std(ddof=1))}
    return summary


def print_summary(summary: dict):
    print(f"{'metoda':<26}{'ROC-AUC':>16}{'czułość':>16}{'fałszywe alarmy':>18}")
    for method, row in summary.items():
        cells = [f"{row[m]['mean']:.3f} ± {row[m]['std']:.3f}" for m in ("roc_auc", "recall", "false_alarm_rate")]
        print(f"{METHODS[method]:<26}{cells[0]:>16}{cells[1]:>16}{cells[2]:>18}")


def paired_gain(new: np.ndarray, old: np.ndarray) -> dict:
    """ROC-AUC gain paired by anomaly class (seeds averaged): mean, 95% CI, one-sided Wilcoxon test."""
    by_class = new.mean(axis=1) - old.mean(axis=1)
    by_seed = (new - old).mean(axis=0)
    margin = stats.t.ppf(0.975, len(by_class) - 1) * stats.sem(by_class)
    p_value = 1.0 if np.allclose(by_class, 0) else float(stats.wilcoxon(by_class, alternative="greater").pvalue)
    return {"gain": float(by_class.mean()), "ci95": [float(by_class.mean() - margin), float(by_class.mean() + margin)],
            "p_value": p_value, "gain_std_over_seeds": float(by_seed.std(ddof=1)),
            "gain_by_class": [float(v) for v in by_class], "classes_improved": int((by_class > 0).sum())}


def describe_gain(gain: dict) -> str:
    low, high = gain["ci95"]
    return (f"średnia różnica ROC-AUC {gain['gain']:+.3f} (95% CI [{low:+.3f}; {high:+.3f}], "
            f"test Wilcoxona p = {gain['p_value']:.3f}), lepiej dla {gain['classes_improved']} z "
            f"{len(gain['gain_by_class'])} klas")


def plot_auc_by_class(tables: dict, output: Path, name: str, show: bool, title: str, fast: bool):
    names = [FASHION_NAMES[c] for c in anomaly_classes(fast)]
    positions, width = np.arange(len(names)), 0.8 / len(tables)
    plt.figure(figsize=(12, 5))
    for i, (method, metrics) in enumerate(tables.items()):
        auc = metrics["roc_auc"]
        plt.bar(positions + (i - (len(tables) - 1) / 2) * width, auc.mean(axis=1), width,
                yerr=auc.std(axis=1, ddof=1), capsize=2, label=METHODS[method])
    plt.axhline(0.5, color="k", ls="--", lw=1, label="losowy (0.5)")
    plt.xticks(positions, names, rotation=30, ha="right")
    plt.ylim(0, 1.05)
    plt.xlabel("klasa traktowana jako anomalia")
    plt.ylabel("ROC-AUC (średnia ± odch. std. z ziaren)")
    plt.title(title)
    plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)  # outside, bars stay visible
    plt.grid(axis="y", alpha=0.3)
    save(output, name, show)


def by_class_table(tables: dict, fast: bool) -> dict:
    """Mean ROC-AUC per anomaly class, for results.json."""
    return {FASHION_NAMES[c]: {method: float(metrics["roc_auc"][i].mean()) for method, metrics in tables.items()}
            for i, c in enumerate(anomaly_classes(fast))}
