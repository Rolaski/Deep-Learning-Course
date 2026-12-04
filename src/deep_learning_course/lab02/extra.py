"""Extra task: general NumPy MLP with softmax for the three-class spiral, compared with PyTorch."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from deep_learning_course._plots import save
from ._shared import plot_boundary
from .task05 import DEVICE, MLP


def spiral(per_class=100, classes=3, noise=0.2, seed=0):
    rng = np.random.default_rng(seed)
    x, y = [], []
    for j in range(classes):
        radius = np.linspace(0.0, 1.0, per_class)
        angle = np.linspace(j * 4, (j + 1) * 4, per_class) + rng.normal(0, noise, per_class)
        x.append(np.c_[radius * np.sin(angle), radius * np.cos(angle)])
        y.append(np.full(per_class, j))
    return np.vstack(x), np.concatenate(y)


class NumpyMLP:
    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, x):
        self.activations, self.pre = [x], []
        for layer, (w, b) in enumerate(zip(self.W, self.b)):
            z = self.activations[-1] @ w + b
            self.pre.append(z)
            if layer < len(self.W) - 1:
                self.activations.append(np.maximum(0.0, z))
            else:
                e = np.exp(z - z.max(axis=1, keepdims=True))
                self.activations.append(e / e.sum(axis=1, keepdims=True))
        return self.activations[-1]

    @staticmethod
    def loss(p, y):
        return float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)))

    def backward(self, y):
        p = self.activations[-1]
        delta = p.copy()
        delta[np.arange(len(y)), y] -= 1
        delta /= len(y)
        self.dW, self.db = [None] * len(self.W), [None] * len(self.b)
        for layer in reversed(range(len(self.W))):
            self.dW[layer] = self.activations[layer].T @ delta
            self.db[layer] = delta.sum(axis=0)
            if layer > 0:
                delta = (delta @ self.W[layer].T) * (self.pre[layer - 1] > 0)

    def step(self, learning_rate):
        for layer in range(len(self.W)):
            self.W[layer] -= learning_rate * self.dW[layer]
            self.b[layer] -= learning_rate * self.db[layer]


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    x, y = spiral()
    iterations = 300 if fast else 5000
    mlp = NumpyMLP([2, 64, 64, 3])
    history = []
    for _ in range(iterations):
        p = mlp.forward(x)
        history.append(mlp.loss(p, y))
        mlp.backward(y)
        mlp.step(0.5)
    acc = float(np.mean(mlp.forward(x).argmax(axis=1) == y))
    print(f"Spirala NumPy: acc {acc:.3f}, strata {history[-1]:.4f}")

    torch.manual_seed(0)
    model = MLP(n_hidden=64, n_layers=2, n_out=3).to(DEVICE)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    xt, yt = torch.tensor(x, dtype=torch.float32, device=DEVICE), torch.tensor(y, device=DEVICE)
    for _ in range(iterations):
        optimizer.zero_grad()
        nn.functional.cross_entropy(model(xt), yt).backward()
        optimizer.step()
    with torch.no_grad():
        acc_torch = (model(xt).argmax(dim=1) == yt).float().mean().item()
    print(f"Spirala PyTorch: acc {acc_torch:.3f}")

    _, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(history, label="CE train")
    ax[0].set_title("MLP NumPy na spirali: krzywa uczenia")
    ax[0].set_xlabel("iteracja")
    ax[0].set_ylabel("entropia krzyżowa")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    plot_boundary(lambda p: mlp.forward(p).argmax(axis=1), x, y, ax=ax[1], multiclass=True,
                  title=f"Granice 3 klas (acc = {acc:.2f})")
    save(output, "spiral", show)
    return {"iterations": iterations, "numpy_train_accuracy": acc, "numpy_final_loss": history[-1],
            "numpy_target_reached": acc > 0.95, "pytorch_train_accuracy": acc_torch}
