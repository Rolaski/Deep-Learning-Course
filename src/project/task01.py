"""Task 1: does kNN in the latent space detect anomalies better than the reconstruction error?"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from deep_learning_course._plots import save
from ._shared import (ALPHA, FASHION_NAMES, METHODS, PERCENTILE, all_runs, anomaly_classes, by_class_table,
                      describe_gain, load_images, metric_tables, paired_gain, plot_auc_by_class, print_summary, seeds,
                      summarize)

MIN_GAIN = 0.05
HYPOTHESIS = ("Średnie ROC-AUC dla 10 klas Fashion-MNIST jest dla odległości kNN w przestrzeni latentnej "
              f"o co najmniej {MIN_GAIN} wyższe niż dla błędu rekonstrukcji tego samego autoenkodera.")
COMPARED = ["ae_error", "ae_knn", "pca_error", "pixel_knn"]


def verify_hypothesis(gain: dict) -> tuple[str, str]:
    """Rule fixed before the experiment: gain >= MIN_GAIN and a significant one-sided Wilcoxon test."""
    significant = gain["p_value"] < ALPHA
    if significant and gain["gain"] >= MIN_GAIN:
        verdict, reason = "potwierdzona", f"zysk jest istotny i nie mniejszy niż {MIN_GAIN}"
    elif significant:
        verdict, reason = "potwierdzona częściowo", f"zysk jest istotny, ale mniejszy niż {MIN_GAIN}"
    else:
        verdict, reason = "niepotwierdzona", "nie ma istotnego zysku"
    return verdict, f"Hipoteza {verdict}: {reason}; {describe_gain(gain)}."


def plot_gain(gain: dict, output: Path, show: bool, fast: bool):
    values = np.array(gain["gain_by_class"])
    order = np.argsort(values)
    names = [FASHION_NAMES[anomaly_classes(fast)[i]] for i in order]
    plt.figure(figsize=(8, 4.5))
    plt.barh(names, values[order], color=["seagreen" if v > 0 else "indianred" for v in values[order]])
    plt.axvline(0, color="k", lw=1)
    plt.axvline(gain["gain"], color="navy", ls="--", label=f"średnia ({gain['gain']:+.3f})")
    plt.axvline(MIN_GAIN, color="gray", ls=":", label=f"próg z hipotezy (+{MIN_GAIN})")
    plt.xlabel("ROC-AUC: kNN w latencie - błąd rekonstrukcji")
    plt.ylabel("klasa traktowana jako anomalia")
    plt.title("Zysk z kNN w latencie dla każdej klasy")
    plt.legend()
    plt.grid(axis="x", alpha=0.3)
    save(output, "gain_by_class", show)


def plot_hardest_class(runs: dict, anomaly: int, output: Path, show: bool, fast: bool):
    """Score distributions and ROC curves for the class that the reconstruction error detects worst."""
    run, truth = runs[anomaly, seeds(fast)[0]], load_images(fast).y_test == anomaly
    _, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, method in zip(axes, ["ae_error", "ae_knn"]):
        score = run[f"{method}_test"]
        bins = np.linspace(0, np.percentile(score, 99.5), 60)
        ax.hist(score[~truth], bins=bins, density=True, alpha=0.6, label="klasy normalne")
        ax.hist(score[truth], bins=bins, density=True, alpha=0.6, label=f"anomalia ({FASHION_NAMES[anomaly]})")
        ax.axvline(np.percentile(run[f"{method}_val"], PERCENTILE), color="k", ls="--",
                   label=f"próg ({PERCENTILE}. percentyl walidacji)")
        ax.set_xlabel("wynik anomalii")
        ax.set_ylabel("gęstość")
        ax.set_title(METHODS[method])
    for method in COMPARED:
        fpr, tpr, _ = roc_curve(truth, run[f"{method}_test"])
        axes[2].plot(fpr, tpr, label=METHODS[method])
    axes[2].plot([0, 1], [0, 1], "k--", lw=1, label="losowy")
    axes[2].set_xlabel("odsetek fałszywych alarmów (FPR)")
    axes[2].set_ylabel("czułość (TPR)")
    axes[2].set_title(f"Krzywe ROC, ziarno {seeds(fast)[0]}")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    save(output, "hardest_class", show)


def auc_against_classes(scores: list[np.ndarray], y_test: np.ndarray, anomaly: int) -> np.ndarray:
    """ROC-AUC of the anomaly against each normal class separately, averaged over the runs (NaN for the anomaly)."""
    result = np.full(len(FASHION_NAMES), np.nan)
    for normal in set(np.unique(y_test).tolist()) - {anomaly}:
        pair = (y_test == anomaly) | (y_test == normal)
        result[normal] = np.mean([roc_auc_score(y_test[pair] == anomaly, score[pair]) for score in scores])
    return result


def explore_errors(runs: dict, output: Path, show: bool, fast: bool) -> dict:
    """Exploratory analysis added after the main result: which normal classes look like anomalies?"""
    classes, y_test = anomaly_classes(fast), load_images(fast).y_test
    _, axes = plt.subplots(1, 2, figsize=(16, 6))
    findings = {}
    for ax, method in zip(axes, ["ae_error", "ae_knn"]):
        matrix = np.array([auc_against_classes([runs[c, s][f"{method}_test"] for s in seeds(fast)], y_test, c)
                           for c in classes])
        ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, "-" if np.isnan(value) else f"{value:.2f}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(FASHION_NAMES)), FASHION_NAMES, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), [FASHION_NAMES[c] for c in classes])
        ax.set_xlabel("klasa normalna")
        ax.set_ylabel("anomalia")
        ax.set_title(f"{METHODS[method]}: ROC-AUC dla par klas")
        by_normal = np.nanmean(matrix, axis=0)
        findings[method] = {"most_anomalous_normal_class": FASHION_NAMES[int(np.argmin(by_normal))],
                            "mean_auc_against_normal_class": dict(zip(FASHION_NAMES, by_normal.tolist()))}
    save(output, "auc_by_class_pair", show)
    return findings


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    print(f"Hipoteza: {HYPOTHESIS}", flush=True)
    runs = all_runs(output.parent, "ae", fast)
    tables = metric_tables(runs, COMPARED, fast)
    summary = summarize(tables)
    print_summary(summary)
    auc = {method: tables[method]["roc_auc"] for method in COMPARED}
    gain = paired_gain(auc["ae_knn"], auc["ae_error"])
    verdict, conclusion = verify_hypothesis(gain)
    best = max(COMPARED, key=lambda method: summary[method]["roc_auc"]["mean"])
    conclusion += f" Najwyższe średnie ROC-AUC ma metoda {METHODS[best]} ({summary[best]['roc_auc']['mean']:.3f})."
    print(conclusion)

    plot_auc_by_class(tables, output, "auc_by_class", show, "Detekcja anomalii na Fashion-MNIST", fast)
    plot_gain(gain, output, show, fast)
    hardest = anomaly_classes(fast)[int(np.argmin(auc["ae_error"].mean(axis=1)))]
    plot_hardest_class(runs, hardest, output, show, fast)
    exploration = explore_errors(runs, output, show, fast)
    for method, found in exploration.items():
        name = found["most_anomalous_normal_class"]
        print(f"Analiza eksploracyjna, {METHODS[method]}: najbardziej podobna do anomalii klasa normalna to {name} "
              f"(średnie ROC-AUC {found['mean_auc_against_normal_class'][name]:.2f}).")
    return {
        "hypothesis": HYPOTHESIS, "verdict": verdict, "conclusion": conclusion,
        "summary": summary, "roc_auc_by_class": by_class_table(tables, fast),
        "knn_vs_reconstruction_error": gain,
        "knn_vs_pixel_knn": paired_gain(auc["ae_knn"], auc["pixel_knn"]),
        "pixel_knn_vs_reconstruction_error": paired_gain(auc["pixel_knn"], auc["ae_error"]),
        "exploratory_errors_by_normal_class": exploration,
        "best_method": best, "hardest_class_for_reconstruction_error": FASHION_NAMES[hardest],
        "mean_epochs": float(np.mean([scores["ae_epochs"] for scores in runs.values()])),
        "statistics_note": "Test Wilcoxona porównuje klasy, dla których uśredniono ziarna. Zbiory treningowe różnych "
                           "klas w dużej części się pokrywają, więc obserwacje nie są w pełni niezależne, a wartość p "
                           "jest przybliżona.",
    }
