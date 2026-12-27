"""Extra task: nested cross-validation and the optimism of model selection on pure noise."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from deep_learning_course._plots import save
from ._shared import SEED
from .task04 import pure_noise

GRID = {"select__k": [5, 10, 20, 50, 100], "clf__C": np.logspace(-3, 2, 6)}


def tuned_model() -> GridSearchCV:
    pipeline = Pipeline([("select", SelectKBest(f_classif)), ("clf", LogisticRegression(max_iter=2000))])
    return GridSearchCV(pipeline, GRID, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    rows = []
    for seed in [SEED] if fast else [SEED, SEED + 1, SEED + 2]:
        x, y = pure_noise(fast, seed)
        search = tuned_model().fit(x, y)
        nested = cross_val_score(tuned_model(), x, y, cv=StratifiedKFold(5, shuffle=True, random_state=1))
        rows.append({"data_seed": seed, "best_score": float(search.best_score_), "nested_cv": float(nested.mean()),
                     "best_parameters": search.best_params_})
        print(f"seed {seed}: best_score_ {search.best_score_:.3f}, zagnieżdżona CV {nested.mean():.3f}", flush=True)
    best, nested = (np.array([row[key] for row in rows]) for key in ("best_score", "nested_cv"))
    positions = np.arange(len(rows))
    plt.figure(figsize=(6.5, 4))
    plt.bar(positions - 0.2, best, width=0.4, color="crimson", label="best_score_ (GridSearchCV)")
    plt.bar(positions + 0.2, nested, width=0.4, color="steelblue", label="zagnieżdżona CV")
    plt.axhline(0.5, color="k", ls="--", label="prawdziwa wartość (0.5)")
    plt.xticks(positions, [row["data_seed"] for row in rows])
    plt.xlabel("ziarno danych")
    plt.ylabel("accuracy")
    plt.title("Optymizm selekcji modelu na czystym szumie")
    plt.legend(loc="lower right")
    save(output, "nested_cv", show)
    return {"configurations": len(GRID["select__k"]) * len(GRID["clf__C"]), "runs": rows,
            "mean_best_score": float(best.mean()), "mean_nested_cv": float(nested.mean()),
            "mean_optimism": float((best - nested).mean()),
            "nested_closer_to_truth": bool(abs(nested.mean() - 0.5) < abs(best.mean() - 0.5))}
