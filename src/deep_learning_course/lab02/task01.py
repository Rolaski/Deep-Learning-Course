"""Task 1: Rosenblatt perceptron (1.1) and its failure on XOR (1.2)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs

from deep_learning_course._plots import save
from ._shared import SEED, X_XOR, Y_XOR, noisy_xor, plot_boundary


class Perceptron:
    def __init__(self, n_inputs: int, eta: float = 0.1, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.w = self.rng.normal(scale=0.01, size=n_inputs)
        self.b = 0.0
        self.eta = eta
        self.errors = []

    def net(self, x):
        return x @ self.w + self.b

    def predict(self, x):
        return (self.net(x) >= 0).astype(int)

    def fit(self, x, y, epochs: int = 20):
        for _ in range(epochs):
            errors = 0
            for i in self.rng.permutation(len(x)):
                update = self.eta * (y[i] - int(self.net(x[i]) >= 0))
                if update != 0:
                    self.w = self.w + update * x[i]
                    self.b += update
                    errors += 1
            self.errors.append(errors)
            if errors == 0:
                break
        return self


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    x_lin, y_lin = make_blobs(n_samples=200, centers=[[-2, -2], [2, 2]], cluster_std=0.9, random_state=SEED)
    perceptron = Perceptron(2, eta=0.1).fit(x_lin, y_lin, epochs=50)
    accuracy = float(np.mean(perceptron.predict(x_lin) == y_lin))
    print(f"Dane separowalne: epok {len(perceptron.errors)}, błędy {perceptron.errors}, acc {accuracy:.3f}")
    _, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(range(1, len(perceptron.errors) + 1), perceptron.errors, "o-", label="błędne aktualizacje")
    ax[0].set_title("Perceptron: liczba błędów w epoce")
    ax[0].set_xlabel("epoka")
    ax[0].set_ylabel("liczba błędów")
    ax[0].grid(alpha=0.3)
    ax[0].legend()
    plot_boundary(perceptron.predict, x_lin, y_lin, ax=ax[1], title=f"Granica perceptronu (acc = {accuracy:.2f})")
    save(output, "perceptron_linear", show)

    x_noisy, y_noisy = noisy_xor()
    xor4 = Perceptron(2, eta=0.1).fit(X_XOR, Y_XOR, epochs=100)
    xor_noisy = Perceptron(2, eta=0.1).fit(x_noisy, y_noisy, epochs=100)
    acc4 = float(np.mean(xor4.predict(X_XOR) == Y_XOR))
    acc_noisy = float(np.mean(xor_noisy.predict(x_noisy) == y_noisy))
    print(f"XOR 4 punkty: acc {acc4:.2f}, ostatnie błędy {xor4.errors[-5:]}; XOR zaszumiony: acc {acc_noisy:.2f}")
    _, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    ax[0].plot(xor4.errors, label="XOR (4 pkt)")
    ax[0].plot(np.array(xor_noisy.errors) / 100, label="XOR zaszumiony (błędy / 100)")
    ax[0].set_title("Perceptron na XOR: błędy nie znikają")
    ax[0].set_xlabel("epoka")
    ax[0].set_ylabel("liczba błędów")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    plot_boundary(xor4.predict, X_XOR, Y_XOR, ax=ax[1], title=f"XOR, 4 punkty (acc = {acc4:.2f})")
    plot_boundary(xor_noisy.predict, x_noisy, y_noisy, ax=ax[2], title=f"XOR zaszumiony (acc = {acc_noisy:.2f})")
    save(output, "perceptron_xor", show)

    return {
        "linear_epochs": len(perceptron.errors), "linear_errors_per_epoch": perceptron.errors,
        "linear_accuracy": accuracy, "linear_converged": perceptron.errors[-1] == 0,
        "xor4_accuracy": acc4, "xor4_min_errors": min(xor4.errors),
        "xor_noisy_accuracy": acc_noisy, "xor_noisy_min_errors": min(xor_noisy.errors),
        "xor_hypothesis_confirmed": min(xor4.errors) > 0 and acc4 <= 0.75,
        "interpretation": "Klasy XOR leżą na przeciwnych przekątnych kwadratu, więc żadna prosta ich nie "
                          "rozdziela; reguła perceptronu wciąż aktualizuje wagi i nie osiąga zera błędów.",
    }
