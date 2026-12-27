"""Task 6: network capacity - a 3x3 grid of depths and widths (6.1)."""

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import make_moons

from deep_learning_course._plots import save
from ._shared import SEED, plot_boundary
from .task05 import DEVICE, MLP, predict_proba

HYPOTHESIS = ("Zbyt mała sieć (1 warstwa, 2 neurony) daje granicę prawie liniową (niedouczenie), a duża sieć na małym, "
              "zaszumionym zbiorze ma wyższą dokładność treningową niż walidacyjną (przeuczenie).")
DEPTHS, WIDTHS = [1, 2, 3], [2, 8, 64]


def train_full_batch(model, x, y, steps: int, learning_rate: float = 0.01):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step()
    return model


def accuracy(model, x, y) -> float:
    model.eval()
    with torch.no_grad():
        return ((model(x) > 0).float() == y).float().mean().item()


def summarize_capacity(table: dict, best: str, overfitted: str) -> tuple[bool, str]:
    """Name the underfitted, overfitted, and best network of the grid."""
    small, large, chosen = table["1x2"], table[overfitted], table[best]
    underfits = small["train_accuracy"] < max(row["train_accuracy"] for row in table.values()) - 0.05
    overfits = large["gap"] > 0.05
    verdict = {2: "potwierdzona", 1: "potwierdzona częściowo", 0: "odrzucona"}[underfits + overfits]
    return underfits and overfits, (
        f"Hipoteza {verdict}. Sieć 1x2 {'jest niedouczona' if underfits else 'nie jest wyraźnie niedouczona'} "
        f"(train {small['train_accuracy']:.2f}, val {small['val_accuracy']:.2f}), a {overfitted} "
        f"{'jest przeuczona' if overfits else 'nie jest wyraźnie przeuczona'} (train {large['train_accuracy']:.2f}, "
        f"val {large['val_accuracy']:.2f}). Najlepsza na walidacji jest {best} (val {chosen['val_accuracy']:.2f}, "
        f"{chosen['parameters']} parametrów). Błąd standardowy dokładności na 1000 próbek to ok. 0.01, "
        f"więc mniejsze różnice między sieciami nie rozstrzygają, która jest lepsza.")


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    steps = 60 if fast else 2000
    x_tr, y_tr = make_moons(n_samples=200, noise=0.3, random_state=1)
    x_va, y_va = make_moons(n_samples=1000, noise=0.3, random_state=2)
    x_tr, x_va = x_tr.astype(np.float32), x_va.astype(np.float32)
    xt, yt = torch.tensor(x_tr, device=DEVICE), torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)
    xv, yv = torch.tensor(x_va, device=DEVICE), torch.tensor(y_va, dtype=torch.float32, device=DEVICE)

    results, start = {}, perf_counter()
    for depth in DEPTHS:
        for width in WIDTHS:
            torch.manual_seed(SEED)
            model = train_full_batch(MLP(n_hidden=width, n_layers=depth).to(DEVICE), xt, yt, steps)
            results[(depth, width)] = (model, accuracy(model, xt, yt), accuracy(model, xv, yv))
    seconds = perf_counter() - start

    _, axes = plt.subplots(3, 3, figsize=(15, 13))
    for i, depth in enumerate(DEPTHS):
        for j, width in enumerate(WIDTHS):
            model, acc_tr, acc_va = results[(depth, width)]
            n_params = sum(p.numel() for p in model.parameters())
            plot_boundary(lambda p, m=model: predict_proba(m, p), x_tr, y_tr, ax=axes[i, j], resolution=150,
                          title=f"{depth} warstw. x {width} neur. ({n_params} par.)\n"
                                f"train {acc_tr:.2f} | val {acc_va:.2f}")
    plt.suptitle("Granice decyzyjne MLP (punkty: 200 próbek treningowych)", fontsize=14)
    save(output, "capacity_grid", show)

    best = max(results, key=lambda k: results[k][2])
    largest_gap = max(results, key=lambda k: results[k][1] - results[k][2])
    print(f"Najlepsza architektura (warstwy, neurony): {best}, val acc {results[best][2]:.3f}")
    table = {f"{d}x{w}": {"parameters": sum(p.numel() for p in results[(d, w)][0].parameters()),
                          "train_accuracy": results[(d, w)][1], "val_accuracy": results[(d, w)][2],
                          "gap": results[(d, w)][1] - results[(d, w)][2]}
             for d, w in results}
    confirmed, conclusion = summarize_capacity(table, f"{best[0]}x{best[1]}", f"{largest_gap[0]}x{largest_gap[1]}")
    print(conclusion)
    return {
        "hypothesis": HYPOTHESIS, "hypothesis_confirmed": confirmed, "conclusion": conclusion,
        "steps": steps, "training_seconds": seconds, "grid": table,
        "best_by_validation": f"{best[0]}x{best[1]}", "best_val_accuracy": results[best][2],
        "largest_train_val_gap": f"{largest_gap[0]}x{largest_gap[1]}",
        "smallest_model_val_accuracy": results[(1, 2)][2],
    }
