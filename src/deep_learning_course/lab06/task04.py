"""Task 4: k-means in pixel, PCA, and autoencoder spaces (7.1), contingency table, and t-SNE."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.metrics.cluster import contingency_matrix

from deep_learning_course._plots import save
from ._shared import SEED, load_digits, scatter_2d
from .task01 import fit_pca
from .task02 import trained_autoencoder


def cluster(x, y, clusters=10) -> tuple[dict, np.ndarray]:
    """k-means with external (ARI, NMI) and internal (silhouette, on a subsample) scores."""
    labels = KMeans(n_clusters=clusters, n_init=10, random_state=SEED).fit_predict(x)
    return {"dimension": x.shape[1], "ARI": float(adjusted_rand_score(y, labels)),
            "NMI": float(normalized_mutual_info_score(y, labels)),
            "silhouette": float(silhouette_score(x, labels, sample_size=min(2000, len(x)), random_state=SEED))}, labels


def purity(table: np.ndarray) -> float:
    """Share of samples that belong to the dominant class of their cluster."""
    return float(table.max(axis=0).sum() / table.sum())


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_digits(fast)
    x, y = data.x_plot, data.y_plot
    _, encoder2, _ = trained_autoencoder(output.parent / "task02", 2, fast)
    _, encoder32, _ = trained_autoencoder(output.parent / "task02", 32, fast)
    z32 = encoder32.predict(x, verbose=0)
    spaces = {"piksele": x, "PCA 32": fit_pca(data.x_train, 32).transform(x), "PCA 2": fit_pca(data.x_train, 2).transform(x),
              "AE 32": z32, "AE 2": encoder2.predict(x, verbose=0)}
    results = {name: cluster(points, y) for name, points in spaces.items()}
    table = dict(sorted(((name, scores) for name, (scores, _) in results.items()),
                        key=lambda item: item[1]["ARI"], reverse=True))
    print(f"{'przestrzeń':<12}{'wymiar':>7}{'ARI':>8}{'NMI':>8}{'silhouette':>12}")
    for name, row in table.items():
        print(f"{name:<12}{row['dimension']:>7}{row['ARI']:>8.3f}{row['NMI']:>8.3f}{row['silhouette']:>12.3f}")
    positions = np.arange(len(table))
    plt.figure(figsize=(7.5, 4))
    for offset, metric in [(-0.2, "ARI"), (0.2, "NMI")]:
        plt.bar(positions + offset, [row[metric] for row in table.values()], width=0.4, label=metric)
    plt.xticks(positions, list(table))
    plt.ylabel("wartość metryki")
    plt.title("k-means (k = 10) w różnych przestrzeniach cech")
    plt.legend()
    plt.grid(alpha=0.3, axis="y")
    save(output, "clustering_scores", show)

    contingency = contingency_matrix(y, results["AE 32"][1])
    _, ax = plt.subplots(figsize=(7, 5.5))
    image = ax.imshow(contingency, cmap="Blues")
    for i, j in np.ndindex(contingency.shape):
        ax.text(j, i, contingency[i, j], ha="center", va="center", fontsize=7,
                color="white" if contingency[i, j] > contingency.max() / 2 else "black")
    ax.set_xticks(range(contingency.shape[1]))
    ax.set_yticks(range(contingency.shape[0]))
    ax.set_xlabel("numer skupienia (k-means na latencie AE 32)")
    ax.set_ylabel("prawdziwa cyfra")
    ax.set_title("Tablica kontyngencji: cyfra vs skupienie")
    plt.colorbar(image, ax=ax, label="liczba obrazów")
    save(output, "contingency", show)

    count = min(500 if fast else 3000, len(x))
    embedded = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(z32[:count])
    _, ax = plt.subplots(figsize=(7, 6))
    scatter_2d(embedded, y[:count], "t-SNE latentu AE 32 (tylko wizualizacja)", ax)
    save(output, "tsne_ae32", show)
    best = next(iter(table))
    gain = table["AE 32"]["ARI"] - table["piksele"]["ARI"]
    # Differences below 0.05 are comparable with the variation between random seeds.
    conclusion = (f"Najwyższe ARI ma przestrzeń {best}. Latent AE 32 "
                  f"{'daje wyraźnie wyższe' if gain > 0.05 else 'nie daje wyraźnie wyższego'} ARI niż piksele "
                  f"(różnica {gain:+.3f}): autoenkoder minimalizuje błąd rekonstrukcji, a nie odległości wewnątrz klas.")
    print(conclusion)
    return {
        "clustering": table, "best_space_by_ari": best, "ari_gain_ae32_over_pixels": gain, "conclusion": conclusion,
        "ari_pixels": table["piksele"]["ARI"], "ari_ae32": table["AE 32"]["ARI"], "ari_ae2": table["AE 2"]["ARI"],
        "ae32_better_than_pixels": table["AE 32"]["ARI"] > table["piksele"]["ARI"]
        and table["AE 32"]["NMI"] > table["piksele"]["NMI"],
        "purity_ae32": purity(contingency), "contingency_ae32": contingency,
        "silhouette_note": "Silhouette liczono w różnych przestrzeniach (inna skala i wymiar), "
                           "więc nie służy do porównywania wierszy tabeli.",
    }
