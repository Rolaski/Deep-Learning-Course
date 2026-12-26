"""Task 6: permutation importance (7.1) and random search without peeking at the test set (8.1)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import loguniform
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold, cross_val_score

from deep_learning_course._plots import floats, save
from ._shared import SEED, budget, load_cancer
from .task02 import baselines
from .task05 import bootstrap_ci, fold_intervals, network_pipeline

SPACE = {"hidden": [(32,), (64, 32), (128, 64)], "dropout": [0.0, 0.1, 0.3],
         "learning_rate": loguniform(1e-4, 1e-2), "weight_decay": loguniform(1e-6, 1e-2), "batch_size": [16, 32, 64]}


def _importance(models, data, limits, output, show) -> dict:
    top = {}
    _, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, (name, model) in zip(axes, models.items()):
        result = permutation_importance(model, data.x_test, data.y_test, scoring="roc_auc",
                                        n_repeats=limits.permutations, random_state=SEED)
        order = np.argsort(result.importances_mean)[::-1][:10]
        top[name] = {data.feature_names[i]: float(result.importances_mean[i]) for i in order}
        ax.barh([data.feature_names[i] for i in order[::-1]], result.importances_mean[order[::-1]],
                xerr=result.importances_std[order[::-1]], color="steelblue")
        ax.set_xlabel("spadek ROC-AUC po permutacji")
        ax.set_title(f"{name}: 10 najważniejszych cech (test)")
        ax.grid(alpha=0.3, axis="x")
    save(output, "permutation_importance", show)
    return top


def _correlations(names, data, output, show) -> np.ndarray:
    index = [data.feature_names.index(name) for name in names]
    correlation = np.corrcoef(data.x_train[:, index], rowvar=False)
    _, ax = plt.subplots(figsize=(8, 6.8))
    image = ax.imshow(correlation, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{correlation[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(correlation[i, j]) > 0.6 else "black")
    ax.set_title("Korelacje cech z top-10 MLP (train)")
    plt.colorbar(image, ax=ax, label="współczynnik korelacji")
    save(output, "top_feature_correlations", show)
    return correlation


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data, limits = load_cancer(), budget(fast)
    models = {"MLP": network_pipeline(fast), "HistGB": baselines(limits.trees)["HistGB"]}
    for model in models.values():
        model.fit(data.x_train, data.y_train)
    top = _importance(models, data, limits, output, show)
    common = [name for name in top["MLP"] if name in top["HistGB"]]
    print(f"Cechy w top-10 obu modeli: {', '.join(common) or 'brak'}")
    correlation = _correlations(list(top["MLP"]), data, output, show)
    pairs = np.abs(correlation[np.triu_indices(len(correlation), k=1)])

    folds = StratifiedKFold(limits.folds, shuffle=True, random_state=SEED)

    def fold_scores(**parameters):
        return cross_val_score(network_pipeline(fast, **parameters), data.x_dev, data.y_dev, cv=folds,
                               scoring="roc_auc")

    default = fold_scores()
    trials = []
    sampler = ParameterSampler(SPACE, n_iter=limits.search_iterations, random_state=SEED)
    for number, parameters in enumerate(sampler, start=1):
        scores = fold_scores(**parameters)
        trials.append({"parameters": parameters, "mean_auc": float(scores.mean()),
                       "std_auc": float(scores.std(ddof=1)), "fold_auc": floats(scores)})
        print(f"[{number}/{limits.search_iterations}] AUC {scores.mean():.4f}  hidden={parameters['hidden']}, "
              f"dropout={parameters['dropout']}, lr={parameters['learning_rate']:.2e}, "
              f"wd={parameters['weight_decay']:.2e}, batch={parameters['batch_size']}", flush=True)
    trials.sort(key=lambda trial: trial["mean_auc"], reverse=True)
    best = trials[0]

    # The only use of the test set in the search: one evaluation of the selected configuration.
    final = network_pipeline(fast, **best["parameters"]).fit(data.x_dev, data.y_dev)
    p_test = final.predict_proba(data.x_test)[:, 1]
    test_auc = float(roc_auc_score(data.y_test, p_test))
    interval, _ = bootstrap_ci(data.y_test, p_test, roc_auc_score, limits.bootstrap)
    gain = fold_intervals(np.subtract(best["fold_auc"], default), 1, limits.folds - 1)
    beyond_uncertainty = gain["corrected"][0] > 0
    print(f"Najlepsza CV {best['mean_auc']:.4f} (domyślna {default.mean():.4f}), "
          f"test {test_auc:.4f}, 95% CI [{interval[0]:.4f}, {interval[1]:.4f}]")

    rates = [trial["parameters"]["learning_rate"] for trial in trials]
    plt.figure(figsize=(7, 4))
    plt.errorbar(rates, [t["mean_auc"] for t in trials], yerr=[t["std_auc"] for t in trials], fmt="o", capsize=3,
                 label="konfiguracje (średnia ± SD foldów)")
    plt.plot(best["parameters"]["learning_rate"], best["mean_auc"], "r*", ms=14, label="najlepsza konfiguracja")
    plt.axhline(default.mean(), color="gray", ls="--", label="konfiguracja domyślna")
    plt.xscale("log")
    plt.xlabel("learning rate (log)")
    plt.ylabel("ROC-AUC (CV)")
    plt.title("Random search: wynik CV w funkcji learning rate")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    save(output, "random_search", show)
    return {
        "top_features": top, "common_top_features": common,
        "max_correlation_in_mlp_top": float(pairs.max()), "correlated_pairs_above_0.9": int((pairs > 0.9).sum()),
        "importance_note": "Skorelowane cechy zastępują się nawzajem, więc permutacja jednej z nich prawie nie obniża "
                           "ROC-AUC bliskiego 1; mała ważność nie oznacza, że cecha jest klinicznie nieistotna.",
        "default_cv_auc": float(default.mean()), "trials": trials, "best_parameters": best["parameters"],
        "best_cv_auc": best["mean_auc"], "test_auc": test_auc, "test_auc_bootstrap_ci": list(interval),
        "gain_over_default": gain, "gain_exceeds_uncertainty": beyond_uncertainty,
        "search_conclusion": ("Zysk ze strojenia przekracza niepewność CV" if beyond_uncertainty else
                              "Zysk ze strojenia mieści się w niepewności CV")
                             + "; wynik CV zwycięzcy jest dodatkowo zawyżony przez wybór maksimum z wielu prób.",
    }
