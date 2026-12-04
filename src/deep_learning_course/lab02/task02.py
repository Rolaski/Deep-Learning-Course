"""Task 2: activation derivatives vs autograd (2.1) and vanishing gradients (2.2)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import erf

from deep_learning_course._plots import save
from ._shared import ACTIVATIONS, SEED, sigmoid


def d_sigmoid(z):
    s = sigmoid(z)
    return s * (1 - s)


def d_tanh(z):
    return 1 - np.tanh(z) ** 2


def d_relu(z):
    return (z > 0).astype(float)


def d_leaky_relu(z, alpha=0.1):
    return np.where(z > 0, 1.0, alpha)


def d_gelu(z):
    cdf = 0.5 * (1 + erf(z / np.sqrt(2)))
    pdf = np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)
    return cdf + z * pdf


DERIVATIVES = {"sigmoid": d_sigmoid, "tanh": d_tanh, "ReLU": d_relu, "LeakyReLU (0.1)": d_leaky_relu, "GELU": d_gelu}
TORCH_ACTIVATIONS = {"sigmoid": torch.sigmoid, "tanh": torch.tanh, "ReLU": torch.relu,
                     "LeakyReLU (0.1)": lambda t: F.leaky_relu(t, 0.1), "GELU": F.gelu}


def softmax_naive(z):
    e = np.exp(z)
    return e / e.sum()


def softmax_stable(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()


def autograd_differences(z: np.ndarray) -> dict:
    """Max |manual derivative - PyTorch autograd| for each activation (float64)."""
    differences = {}
    for name, function in TORCH_ACTIVATIONS.items():
        z_t = torch.tensor(z, dtype=torch.float64, requires_grad=True)
        function(z_t).sum().backward()
        differences[name] = float(np.abs(DERIVATIVES[name](z) - z_t.grad.numpy()).max())
    return differences


def build_deep_network(activation: str, depth: int = 20, width: int = 64, seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    layer_type = {"sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "relu": nn.ReLU}[activation]
    layers = []
    for _ in range(depth):
        linear = nn.Linear(width, width)
        if activation == "relu":
            nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
        else:
            nn.init.xavier_normal_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers += [linear, layer_type()]
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


def gradient_norms(activation: str, x: torch.Tensor, y: torch.Tensor) -> list[float]:
    """Weight-gradient norm of every Linear layer, ordered from the input."""
    network = build_deep_network(activation)
    loss = F.mse_loss(network(x), y)
    loss.backward()
    return [m.weight.grad.norm().item() for m in network if isinstance(m, nn.Linear)]


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    z = np.linspace(-5, 5, 401)
    plt.figure(figsize=(8, 5))
    for name, function in ACTIVATIONS.items():
        plt.plot(z, function(z), label=name, lw=2)
    plt.axhline(0, color="gray", lw=0.5)
    plt.axvline(0, color="gray", lw=0.5)
    plt.ylim(-1.5, 3)
    plt.title("Funkcje aktywacji")
    plt.xlabel("z")
    plt.ylabel("f(z)")
    plt.legend()
    plt.grid(alpha=0.3)
    save(output, "activations", show)

    large = np.array([1000.0, 1001.0, 1002.0])
    with np.errstate(over="ignore", invalid="ignore"):
        naive = softmax_naive(large)
    stable = softmax_stable(large)
    np.testing.assert_allclose(stable, torch.softmax(torch.tensor(large), dim=0).numpy(), atol=1e-12)

    differences = autograd_differences(z)
    for name, difference in differences.items():
        print(f"{name:>16}: max |ręczna - autograd| = {difference:.2e}")
    plt.figure(figsize=(8, 5))
    for name, derivative in DERIVATIVES.items():
        plt.plot(z, derivative(z), lw=2, label=f"{name}'")
    plt.axhline(0.25, color="gray", ls=":", label="0.25 = max pochodnej sigmoidu")
    plt.title("Pochodne funkcji aktywacji")
    plt.xlabel("z")
    plt.ylabel("f'(z)")
    plt.legend()
    plt.grid(alpha=0.3)
    save(output, "activation_derivatives", show)

    torch.manual_seed(SEED)
    x_batch, y_batch = torch.randn(256, 64), torch.randn(256, 1)
    norms = {activation: gradient_norms(activation, x_batch, y_batch) for activation in ["sigmoid", "tanh", "relu"]}
    plt.figure(figsize=(8, 4.5))
    for activation, values in norms.items():
        plt.semilogy(range(1, len(values) + 1), values, "o-", label=activation)
        print(f"{activation:>8}: |grad| warstwa 1 = {values[0]:.2e}, ostatnia = {values[-1]:.2e}, "
              f"stosunek = {values[0] / values[-1]:.1e}")
    plt.title("Norma gradientu wag w 20-warstwowej sieci (warstwa 1 = przy wejściu)")
    plt.xlabel("numer warstwy")
    plt.ylabel("||dL/dW|| (skala log)")
    plt.legend()
    plt.grid(alpha=0.3, which="both")
    save(output, "vanishing_gradient", show)

    ratios = {activation: values[0] / values[-1] for activation, values in norms.items()}
    return {
        "softmax_naive_large_logits": naive.tolist(), "softmax_stable_large_logits": stable.tolist(),
        "max_autograd_difference": differences,
        "all_derivatives_match": max(differences.values()) < 1e-6,
        "max_sigmoid_derivative": float(d_sigmoid(z).max()),
        "gradient_norms": norms, "first_to_last_layer_ratio": ratios,
        "vanishing_hypothesis_confirmed": ratios["sigmoid"] < 1e-3 and 0.1 < ratios["relu"] < 10,
    }
