"""Task 1: PCA variance and reconstructions (2.1), TruncatedSVD, and LDA (3.1)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from deep_learning_course._plots import floats, save
from ._shared import SEED, load_digits, mean_mse, plot_images, scatter_2d

THRESHOLDS, COMPONENTS = [0.80, 0.90, 0.95], [2, 10, 50, 150]


def fit_pca(x, components=None) -> PCA:
    return PCA(n_components=components, random_state=SEED).fit(x)


def pca_reconstruct(pca: PCA, x) -> np.ndarray:
    return pca.inverse_transform(pca.transform(x))


def components_for(cumulative: np.ndarray, threshold: float) -> int:
    """Smallest number of components whose cumulative explained variance reaches the threshold."""
    return int(np.argmax(cumulative >= threshold) + 1)


def svd_check(x, count: int = 5) -> dict:
    """PCA by hand: SVD of centered data gives the same eigenvalues and directions (up to sign)."""
    _, singular, directions = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    reference = PCA(n_components=count, svd_solver="full").fit(x)
    eigenvalues = singular[:count]**2 / (len(x) - 1)
    cosines = np.abs(np.sum(directions[:count] * reference.components_, axis=1))
    return {"eigenvalues_svd": floats(eigenvalues), "eigenvalues_sklearn": floats(reference.explained_variance_),
            "absolute_cosines": floats(cosines),
            "matches": bool(np.allclose(eigenvalues, reference.explained_variance_, rtol=1e-3)
                            and np.allclose(cosines, 1, atol=1e-3))}


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_digits(fast)
    check = svd_check(data.x_train[:2000])
    full = fit_pca(data.x_train)
    cumulative = np.cumsum(full.explained_variance_ratio_)
    needed = {f"{t:.0%}": components_for(cumulative, t) for t in THRESHOLDS}
    print(f"Liczba składowych dla progów wariancji: {needed}; 2 składowe: {cumulative[1]:.1%}")
    _, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(np.arange(1, 51), full.explained_variance_ratio_[:50], "o-", ms=3, label="pojedyncza składowa")
    ax[0].set_xlabel("numer składowej")
    ax[0].set_ylabel("udział wariancji")
    ax[0].set_title("Widmo PCA (50 pierwszych)")
    ax[1].plot(np.arange(1, len(cumulative) + 1), cumulative, label="skumulowana")
    for (label, k), color in zip(needed.items(), ["tab:green", "tab:orange", "tab:red"]):
        ax[1].axvline(k, ls="--", lw=1, color=color, label=f"{label}: k = {k}")
    ax[1].set_xlabel("liczba składowych k")
    ax[1].set_ylabel("wyjaśniona wariancja")
    ax[1].set_title("Skumulowana wyjaśniona wariancja")
    for axis in ax:
        axis.legend()
        axis.grid(alpha=0.3)
    save(output, "explained_variance", show)
    limit = np.abs(full.components_[:8]).max()
    _, axes = plt.subplots(1, 9, figsize=(13, 1.9))
    axes[0].imshow(full.mean_.reshape(28, 28), cmap="gray")
    axes[0].set_title("średnia", fontsize=9)
    for i, axis in enumerate(axes[1:]):
        axis.imshow(full.components_[i].reshape(28, 28), cmap="RdBu_r", vmin=-limit, vmax=limit)
        axis.set_title(f"PC{i + 1}", fontsize=9)
    for axis in axes:
        axis.axis("off")
    plt.suptitle("Średni obraz i składowe główne (czerwony +, niebieski -)")
    save(output, "principal_components", show)

    errors, rows = {}, {"oryginał": data.x_test}
    for k in COMPONENTS:
        reconstruction = pca_reconstruct(fit_pca(data.x_train, k), data.x_test)
        errors[k] = mean_mse(data.x_test, reconstruction)
        rows[f"k = {k}"] = reconstruction[:10]
        print(f"PCA k = {k:3d}: MSE testowe {errors[k]:.4f}")
    plot_images(rows, output, "pca_reconstructions", show, "Rekonstrukcje PCA dla różnych k")

    svd = TruncatedSVD(n_components=2, random_state=SEED).fit(data.x_train)
    # The class limit is C - 1 = 9, so ten components must be rejected.
    try:
        LinearDiscriminantAnalysis(n_components=10).fit(data.x_train, data.y_train)
        lda_error = None
    except ValueError as error:
        lda_error = str(error)
    print(f"LDA z n_components=10: {lda_error}")
    lda = LinearDiscriminantAnalysis(n_components=9).fit(data.x_train, data.y_train)
    lda_2d = LinearDiscriminantAnalysis(n_components=2).fit(data.x_train, data.y_train)
    _, ax = plt.subplots(1, 3, figsize=(18, 5))
    for axis, model, title in zip(ax, [fit_pca(data.x_train, 2), svd, lda_2d],
                                  ["PCA (bez etykiet)", "TruncatedSVD (bez centrowania)", "LDA (z etykietami)"]):
        scatter_2d(model.transform(data.x_plot), data.y_plot, title, axis)
    save(output, "pca_svd_lda", show)
    return {
        "svd_check": check, "components_for_variance": needed, "variance_of_two_components": float(cumulative[1]),
        "pca_test_mse": errors, "svd_explained_variance": floats(svd.explained_variance_ratio_),
        "lda_ten_components_error": lda_error,
        "lda_explained_variance_sum": float(lda.explained_variance_ratio_.sum()),
        "lda_two_components_share": float(lda.explained_variance_ratio_[:2].sum()),
        "lda_note": "LDA korzysta z etykiet i maksymalizuje separację klas, a PCA ich nie widzi, więc porównanie "
                    "wykresów 2D jest nieuczciwe względem PCA. explained_variance_ratio_ w LDA opisuje udział "
                    "wariancji międzyklasowej, nie całkowitej.",
    }
