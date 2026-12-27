"""Extra task: "FID-lite" - Frechet distance between classifier features of real and generated images."""

from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh

from deep_learning_course._plots import save
from ._shared import SEED, budget, load_fashion
from .task04 import build_generator, generate, trained_generator
from .task05 import feature_extractor, trained_classifier
from .task06 import generate as torch_generate, trained_torch_generator


def frechet_distance(a, b) -> float:
    """Distance between Gaussians fitted to two feature sets."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    # tr sqrt(A B) = tr sqrt(sqrt(A) B sqrt(A)); the symmetric form is stable when inactive features
    # make the covariances singular.
    values, vectors = eigh(cov_a)
    root_a = (vectors * np.sqrt(np.clip(values, 0, None))) @ vectors.T
    trace_root = np.sqrt(np.clip(eigh(root_a @ cov_b @ root_a, eigvals_only=True), 0, None)).sum()
    return float(np.sum((a.mean(axis=0) - b.mean(axis=0))**2) + np.trace(cov_a + cov_b) - 2 * trace_root)


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data, limits = load_fashion(fast), budget(fast)
    extractor = feature_extractor(trained_classifier(output.parent / "task05", fast))
    trained = trained_generator(output.parent / "task04", fast)
    torch_generator = trained_torch_generator(output.parent / "task06", fast)
    keras.utils.set_random_seed(SEED)
    untrained = build_generator(limits.gan_latent)

    half = len(data.x_test) // 2
    # Every set has as many images as the reference half, because the distance depends on the sample size.
    images = {"prawdziwe (druga połowa testu)": data.x_test[half:2 * half],
              "DCGAN Keras": generate(trained, half, seed=17),
              "DCGAN PyTorch": torch_generate(torch_generator, half, seed=17),
              "niewytrenowany generator": generate(untrained, half, seed=17)}
    reference = extractor.predict(data.x_test[:half], batch_size=256, verbose=0)
    distances = {name: frechet_distance(reference, extractor.predict(x, batch_size=256, verbose=0))
                 for name, x in images.items()}
    for name, value in distances.items():
        print(f"FD {name}: {value:.3f}")
    plt.figure(figsize=(8, 3.8))
    bars = plt.barh(list(distances)[::-1], list(distances.values())[::-1], color="steelblue")
    plt.bar_label(bars, fmt="%.2f", padding=3)
    plt.xscale("log")
    plt.xlabel("odległość Frécheta (cechy klasyfikatora, log) - mniej = lepiej")
    plt.title(f"FID-lite względem prawdziwych obrazów (n = {half})")
    plt.margins(x=0.15)
    save(output, "fid_lite", show)
    real, keras_gan, torch_gan, random = distances.values()
    return {"samples_per_set": half, "frechet_distances": distances,
            "expected_order": real < keras_gan < random, "keras_better_than_pytorch": keras_gan < torch_gan,
            "note": "Cechy pochodzą z 64-wymiarowej warstwy własnego klasyfikatora, więc wartości nie są porównywalne "
                    "z FID z literatury. Generatory Keras i PyTorch trenowano przez różną liczbę epok."}
