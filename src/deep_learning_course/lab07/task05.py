"""Task 5: linear vs spherical interpolation (3.3), mode collapse measured by a classifier (3.4), and neighbours."""

from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
from keras import layers
from sklearn.neighbors import NearestNeighbors

from deep_learning_course._plots import floats, save
from ._shared import FASHION_NAMES, SEED, budget, load_fashion, plot_grid
from .task02 import linear_path
from .task04 import generate, trained_generator


def slerp(a, b, t):
    """Spherical interpolation, which stays on the shell where Gaussian noise concentrates."""
    omega = np.arccos(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))
    if np.isclose(np.sin(omega), 0):
        return (1 - t) * a + t * b
    return (np.sin((1 - t) * omega) * a + np.sin(t * omega) * b) / np.sin(omega)


def normalized_entropy(shares) -> float:
    """Entropy of a class distribution divided by log(number of classes): 1 = uniform, 0 = one class."""
    shares = np.asarray(shares, dtype=float)
    positive = shares[shares > 0]
    return float(-(positive * np.log(positive)).sum() / np.log(len(shares)))


def build_classifier() -> keras.Model:
    keras.utils.set_random_seed(SEED)
    inputs = keras.Input(shape=(28, 28, 1))
    x = inputs
    for filters in (32, 64):
        x = layers.MaxPooling2D()(layers.Conv2D(filters, 3, activation="relu", padding="same")(x))
    features = layers.Dense(64, activation="relu", name="features")(layers.Flatten()(x))
    outputs = layers.Dense(10, activation="softmax")(layers.Dropout(0.3)(features))
    model = keras.Model(inputs, outputs, name="fashion_classifier")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def trained_classifier(task_dir: Path, fast: bool) -> keras.Model:
    """The Fashion-MNIST classifier ([-1, 1] images) used to judge generated samples."""
    path = task_dir / "classifier.keras"
    if path.exists():
        return keras.models.load_model(path)
    print("Trening klasyfikatora Fashion-MNIST...", flush=True)
    data, model = load_fashion(fast), build_classifier()
    model.fit(data.x_train, data.y_train, epochs=1 if fast else 5, batch_size=128, verbose=2)
    task_dir.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return model


def feature_extractor(classifier) -> keras.Model:
    return keras.Model(classifier.input, classifier.get_layer("features").output)


def diversity(classifier, images) -> dict:
    probabilities = classifier.predict(images, batch_size=256, verbose=0)
    shares = np.bincount(probabilities.argmax(axis=1), minlength=10) / len(images)
    return {"class_shares": floats(shares), "entropy": normalized_entropy(shares),
            "confidence": float(probabilities.max(axis=1).mean())}


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data, limits = load_fashion(fast), budget(fast)
    generator = trained_generator(output.parent / "task04", fast)

    dim, t = generator.input_shape[1], np.linspace(0, 1, 10)
    z_a, z_b = np.random.default_rng(3).normal(size=(2, dim))
    paths = {"liniowa": linear_path(z_a, z_b), "slerp": np.stack([slerp(z_a, z_b, value) for value in t])}
    norms = {name: np.linalg.norm(path, axis=1) for name, path in paths.items()}
    plt.figure(figsize=(6, 3.8))
    for (name, values), style in zip(norms.items(), ["o-", "s-"]):
        plt.plot(t, values, style, label=name)
    plt.axhline(np.sqrt(dim), color="gray", ls="--", label="$\\sqrt{d}$")
    plt.xlabel("t")
    plt.ylabel("norma $\\|z_t\\|$")
    plt.title("Norma wektora szumu podczas interpolacji")
    plt.legend()
    plt.grid(alpha=0.3)
    save(output, "interpolation_norms", show)
    images = [generator.predict(path.astype("float32"), verbose=0) for path in paths.values()]
    plot_grid(np.concatenate(images), 2, 10, output, "interpolation", show, "DCGAN: interpolacja w przestrzeni szumu",
              limits=(-1, 1), row_titles=list(paths))

    classifier = trained_classifier(output, fast)
    accuracy = classifier.evaluate(data.x_test, data.y_test, verbose=0)[1]
    samples = generate(generator, limits.generated, seed=11)
    generated, real = diversity(classifier, samples), diversity(classifier, data.x_test)
    print(f"Klasyfikator: test acc {accuracy:.3f}")
    print(f"Entropia klas: GAN {generated['entropy']:.3f}, prawdziwe {real['entropy']:.3f}")
    print(f"Średnia pewność: GAN {generated['confidence']:.3f}, prawdziwe {real['confidence']:.3f}")
    positions = np.arange(10)
    plt.figure(figsize=(9, 4))
    plt.bar(positions - 0.2, generated["class_shares"], width=0.4, label=f"GAN (H = {generated['entropy']:.3f})")
    plt.bar(positions + 0.2, real["class_shares"], width=0.4, label=f"prawdziwe (H = {real['entropy']:.3f})")
    plt.axhline(0.1, color="k", ls="--", lw=1, label="rozkład równomierny")
    plt.xticks(positions, FASHION_NAMES, rotation=45, ha="right")
    plt.ylabel("udział klasy")
    plt.title("Rozkład klas według klasyfikatora")
    plt.margins(y=0.3)  # room for the legend
    plt.legend()
    save(output, "class_distribution", show)

    extractor = feature_extractor(classifier)
    neighbours = NearestNeighbors(n_neighbors=1).fit(extractor.predict(data.x_train, batch_size=256, verbose=0))
    distances, index = neighbours.kneighbors(extractor.predict(samples[:8], verbose=0))
    closest = data.x_train[index[:, 0]]
    plot_grid(np.concatenate([samples[:8], closest]), 2, 8, output, "nearest_neighbours", show,
              "Próbki GAN i najbliższe obrazy treningowe (cechy klasyfikatora)", limits=(-1, 1),
              row_titles=["próbka GAN", "najbliższy sąsiad"])
    pixel_rmse = np.sqrt(np.mean((samples[:8] - closest)**2, axis=(1, 2, 3)))
    missing = [name for name, share in zip(FASHION_NAMES, generated["class_shares"]) if share < 0.02]
    return {
        "norm_middle_linear_over_sqrt_d": float(norms["liniowa"][4:6].mean() / np.sqrt(dim)),
        "norm_middle_slerp_over_sqrt_d": float(norms["slerp"][4:6].mean() / np.sqrt(dim)),
        "norms": {name: floats(values) for name, values in norms.items()},
        "classifier_test_accuracy": accuracy, "generated": generated, "real": real,
        "entropy_generated": generated["entropy"], "entropy_real": real["entropy"],
        "confidence_generated": generated["confidence"], "confidence_real": real["confidence"],
        "rare_classes": missing, "mode_collapse_suspected": generated["entropy"] < 0.8 or len(missing) >= 3,
        "entropy_note": "Entropia klas nie wykrywa zapadnięcia wewnątrz klasy (np. jeden wzór koszuli) "
                        "i zależy od błędów klasyfikatora na obrazach spoza jego rozkładu.",
        "neighbour_feature_distances": floats(distances[:, 0]), "neighbour_pixel_rmse": floats(pixel_rmse),
        "exact_copies": int((pixel_rmse < 0.05).sum()),
    }
