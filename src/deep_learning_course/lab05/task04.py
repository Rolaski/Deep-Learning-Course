"""Task 4: data leakage experiments - feature selection on noise (5.1) and grouped observations (5.2)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import (GroupKFold, KFold, RepeatedStratifiedKFold, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from deep_learning_course._plots import floats, save
from ._shared import SEED, budget, load_cancer

KS = [5, 20, 100, 500]


def pure_noise(fast: bool, seed: int = SEED):
    """Balanced labels independent of the features, so the true accuracy of any model is 0.5."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(100, 2000 if fast else 5000)), rng.permutation(np.repeat([0, 1], 50))


def selection_accuracy(x, y, k: int, leak: bool) -> float:
    """5-fold accuracy with SelectKBest fitted on all data (leak) or inside every fold."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    classifier = LogisticRegression(max_iter=2000)
    if leak:
        x = SelectKBest(f_classif, k=k).fit_transform(x, y)
    else:
        classifier = Pipeline([("select", SelectKBest(f_classif, k=k)), ("clf", classifier)])
    return float(cross_val_score(classifier, x, y, cv=folds).mean())


def oversample(x, y, rng):
    """Repeat random class-1 rows until both classes have the same size."""
    minority, majority = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    extra = rng.choice(minority, size=len(majority) - len(minority), replace=True)
    index = np.concatenate([majority, minority, extra])
    return x[index], y[index]


def grouped_data(fast: bool):
    """Five similar samples per patient; the label is random per patient and unrelated to the features."""
    rng = np.random.default_rng(SEED)
    patients, samples, features = 40 if fast else 80, 5, 20
    fingerprint = rng.normal(size=(patients, features))
    x = np.repeat(fingerprint, samples, axis=0) + rng.normal(0, 0.3, size=(patients * samples, features))
    y = np.repeat(rng.permutation(np.repeat([0, 1], patients // 2)), samples)
    return x, y, np.repeat(np.arange(patients), samples)


def folds_with_shared_groups(splits, groups) -> int:
    return sum(bool(set(groups[train]) & set(groups[test])) for train, test in splits)


def scaler_leak(repeats: int) -> dict:
    data = load_cancer()
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED)
    leaky = cross_val_score(LogisticRegression(max_iter=5000), StandardScaler().fit_transform(data.x_dev), data.y_dev,
                            cv=folds, scoring="roc_auc")
    correct = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)), data.x_dev,
                              data.y_dev, cv=folds, scoring="roc_auc")
    return {"leaky_auc": float(leaky.mean()), "correct_auc": float(correct.mean()),
            "mean_paired_difference": float(np.mean(leaky - correct))}


def oversampling_leak(trees: int) -> dict:
    x, y = make_classification(n_samples=600, n_features=10, n_informative=3, n_redundant=2, weights=[0.9, 0.1],
                               class_sep=0.6, flip_y=0.05, random_state=SEED)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    forest = RandomForestClassifier(n_estimators=trees, random_state=SEED)
    x_all, y_all = oversample(x, y, np.random.default_rng(SEED))
    leaky = cross_val_score(forest, x_all, y_all, cv=folds, scoring="f1").mean()
    rng, correct = np.random.default_rng(SEED), []
    for train, test in folds.split(x, y):
        forest.fit(*oversample(x[train], y[train], rng))
        correct.append(f1_score(y[test], forest.predict(x[test])))
    return {"prevalence": float(y.mean()), "leaky_f1": float(leaky), "correct_f1": float(np.mean(correct))}


def target_leak(permutations: int, output: Path, show: bool) -> dict:
    """A feature recorded after the diagnosis makes the model look almost perfect."""
    x, y = make_classification(n_samples=1000, n_features=8, n_informative=3, n_redundant=0, class_sep=0.3,
                               flip_y=0.15, random_state=SEED)
    x = np.column_stack([x, y + np.random.default_rng(SEED).normal(0, 0.4, size=len(y))])
    names = [f"x{i}" for i in range(8)] + ["skierowanie_po_diagnozie"]
    x_a, x_b, y_a, y_b = train_test_split(x, y, test_size=0.3, stratify=y, random_state=SEED)
    clean = HistGradientBoostingClassifier(random_state=SEED).fit(x_a[:, :8], y_a)
    leaky = HistGradientBoostingClassifier(random_state=SEED).fit(x_a, y_a)
    importance = permutation_importance(leaky, x_b, y_b, scoring="roc_auc", n_repeats=permutations, random_state=SEED)
    plt.figure(figsize=(7, 3.5))
    plt.barh(names, importance.importances_mean, xerr=importance.importances_std,
             color=["steelblue"] * 8 + ["crimson"])
    plt.xlabel("spadek ROC-AUC po permutacji cechy")
    plt.title("Jedna dominująca cecha - sygnał ostrzegawczy wycieku")
    save(output, "target_leakage", show)
    return {"auc_without_proxy": float(roc_auc_score(y_b, clean.predict_proba(x_b[:, :8])[:, 1])),
            "auc_with_proxy": float(roc_auc_score(y_b, leaky.predict_proba(x_b)[:, 1])),
            "most_important_feature": names[int(np.argmax(importance.importances_mean))]}


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    limits = budget(fast)
    scaler = scaler_leak(limits.repeats)
    print(f"Skaler na całości: AUC {scaler['leaky_auc']:.4f}, w pipeline: {scaler['correct_auc']:.4f}")

    x, y = pure_noise(fast)
    leaky, correct = ([selection_accuracy(x, y, k, leak) for k in KS] for leak in (True, False))
    for k, a, b in zip(KS, leaky, correct):
        print(f"k = {k:3d}: selekcja przed CV {a:.3f}, selekcja w foldzie {b:.3f}")
    plt.figure(figsize=(7, 4))
    plt.plot(KS, leaky, "o-", color="crimson", label="selekcja przed CV (wyciek)")
    plt.plot(KS, correct, "s-", color="steelblue", label="selekcja w pipeline")
    plt.axhline(0.5, color="gray", ls="--", label="szansa (0.5)")
    plt.xscale("log")
    plt.xlabel("liczba wybranych cech k (log)")
    plt.ylabel("średnia accuracy (5-fold CV)")
    plt.title(f"Selekcja cech na czystym szumie (n = {len(x)}, p = {x.shape[1]})")
    plt.legend()
    plt.grid(alpha=0.3)
    save(output, "selection_leakage", show)
    gaps = np.subtract(leaky, correct)

    oversampling = oversampling_leak(limits.trees)
    print(f"Oversampling przed CV: F1 {oversampling['leaky_f1']:.3f}, w foldzie: {oversampling['correct_f1']:.3f}")
    proxy = target_leak(limits.permutations, output, show)
    print(f"AUC bez cechy-pośrednika {proxy['auc_without_proxy']:.3f}, z nią {proxy['auc_with_proxy']:.3f}")

    x, y, groups = grouped_data(fast)
    by_rows, by_groups = KFold(n_splits=5, shuffle=True, random_state=SEED), GroupKFold(n_splits=5)
    models = {"RandomForest": RandomForestClassifier(n_estimators=limits.trees, random_state=SEED),
              "kNN (k=1)": KNeighborsClassifier(n_neighbors=1)}
    grouped = {name: {"KFold": float(cross_val_score(model, x, y, cv=by_rows).mean()),
                      "GroupKFold": float(cross_val_score(model, x, y, cv=by_groups, groups=groups).mean())}
               for name, model in models.items()}
    shared = {"KFold": folds_with_shared_groups(by_rows.split(x), groups),
              "GroupKFold": folds_with_shared_groups(by_groups.split(x, y, groups), groups)}
    assert shared["GroupKFold"] == 0
    for name, row in grouped.items():
        print(f"{name}: KFold {row['KFold']:.3f}, GroupKFold {row['GroupKFold']:.3f}")
    print(f"Foldy z tą samą pacjentką w train i test: {shared}")
    positions = np.arange(len(grouped))
    plt.figure(figsize=(6.5, 4))
    for offset, kind, color in [(-0.2, "KFold", "crimson"), (0.2, "GroupKFold", "steelblue")]:
        plt.bar(positions + offset, [row[kind] for row in grouped.values()], width=0.4, color=color, label=kind)
    plt.axhline(0.5, color="k", ls="--", label="szansa (0.5)")
    plt.xticks(positions, list(grouped))
    plt.ylabel("accuracy")
    plt.title("Podział po wierszach vs po pacjentkach (etykiety losowe)")
    plt.legend()
    save(output, "group_leakage", show)
    return {
        "scaler_leak": scaler,
        "selection": {"k": KS, "leaky_accuracy": floats(leaky), "correct_accuracy": floats(correct)},
        "selection_leaky_accuracy_k20": leaky[1], "selection_correct_accuracy_k20": correct[1],
        "strongest_leak_k": KS[int(np.argmax(gaps))],
        "correct_selection_near_chance": bool(np.all(np.abs(np.subtract(correct, 0.5)) <= 0.1)),
        "selection_note": "Selekcja na całym zbiorze korzysta z etykiet foldów testowych. Każda wybrana cecha wnosi "
                          "własną przypadkową korelację, więc wyciek rośnie wraz z k; zanika dopiero, gdy k zbliża się "
                          "do liczby wszystkich cech, bo wtedy selekcji już nie ma.",
        "oversampling_leak": oversampling, "target_leak": proxy,
        "group_accuracy": grouped, "folds_with_shared_patients": shared,
        "group_note": "Walidacja po wierszach mierzyła rozpoznawanie znanych pacjentek po ich cechach, "
                      "a nie zdolność przewidywania etykiety u nowych pacjentek.",
    }
