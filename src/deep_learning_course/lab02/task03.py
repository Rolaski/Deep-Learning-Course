"""Task 3: MLP from scratch with manual backpropagation (3.1) and gradient check (3.2)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from deep_learning_course._plots import save
from ._shared import X_XOR, Y_XOR, noisy_xor, plot_boundary, sigmoid


def init_params(n_in=2, n_hidden=4, n_out=1, seed=1) -> dict:
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(0, 1.0, (n_in, n_hidden)), "b1": np.zeros(n_hidden),
            "W2": rng.normal(0, 1.0, (n_hidden, n_out)), "b2": np.zeros(n_out)}


def forward(params, x):
    a1 = np.tanh(x @ params["W1"] + params["b1"])
    a2 = sigmoid(a1 @ params["W2"] + params["b2"])
    return a2, {"X": x, "A1": a1, "A2": a2}


def bce(a2, y, eps=1e-12) -> float:
    return float(-np.mean(y * np.log(a2 + eps) + (1 - y) * np.log(1 - a2 + eps)))


def backward(params, cache, y, tanh_derivative=lambda a: 1 - a**2) -> dict:
    x, a1, a2 = cache["X"], cache["A1"], cache["A2"]
    delta2 = (a2 - y) / y.shape[0]
    delta1 = (delta2 @ params["W2"].T) * tanh_derivative(a1)
    return {"W1": x.T @ delta1, "b1": delta1.sum(axis=0), "W2": a1.T @ delta2, "b2": delta2.sum(axis=0)}


def broken_backward(params, cache, y):
    """Deliberately wrong tanh derivative, used to show that gradient check detects it."""
    return backward(params, cache, y, tanh_derivative=lambda a: 1 - a)


def gradient_check(params, x, y, h=1e-5, backward_fn=backward) -> dict:
    _, cache = forward(params, x)
    analytic = backward_fn(params, cache, y)
    errors = {}
    for name, value in params.items():
        numeric = np.zeros_like(value)
        for index in np.ndindex(value.shape):
            plus = {k: v.copy() for k, v in params.items()}
            minus = {k: v.copy() for k, v in params.items()}
            plus[name][index] += h
            minus[name][index] -= h
            numeric[index] = (bce(forward(plus, x)[0], y) - bce(forward(minus, x)[0], y)) / (2 * h)
        errors[name] = float(np.linalg.norm(numeric - analytic[name])
                             / (np.linalg.norm(numeric) + np.linalg.norm(analytic[name])))
    return errors


def train_xor(epochs: int, learning_rate: float = 1.0):
    x, y = X_XOR.copy(), Y_XOR.reshape(-1, 1).astype(float)
    params, history = init_params(), []
    for _ in range(epochs):
        a2, cache = forward(params, x)
        history.append(bce(a2, y))
        grads = backward(params, cache, y)
        for key in params:
            assert grads[key].shape == params[key].shape
            params[key] -= learning_rate * grads[key]
    return params, history


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    x, y = X_XOR.copy(), Y_XOR.reshape(-1, 1).astype(float)
    initial = init_params()
    initial_loss = bce(forward(initial, x)[0], y)
    params, history = train_xor(2000 if fast else 5000)
    predictions = forward(params, x)[0].ravel()
    print(f"Predykcje po treningu: {predictions.round(3)} -> {(predictions > 0.5).astype(int)}, "
          f"BCE {history[-1]:.5f}")
    x_noisy, y_noisy = noisy_xor()
    _, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(history, label="BCE train")
    ax[0].set_yscale("log")
    ax[0].set_title("MLP od zera na XOR: krzywa uczenia")
    ax[0].set_xlabel("epoka")
    ax[0].set_ylabel("BCE (log)")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    plot_boundary(lambda p: forward(params, p)[0].ravel(), x_noisy, y_noisy, ax=ax[1],
                  title="Granica MLP 2-4-1 (punkty: zaszumiony XOR)")
    save(output, "mlp_xor", show)

    check = gradient_check(init_params(seed=7), x, y)
    broken = gradient_check(init_params(seed=7), x, y, backward_fn=broken_backward)
    for name in check:
        print(f"{name}: błąd względny = {check[name]:.2e} (zepsuty backprop: {broken[name]:.2e})")
    return {
        "parameter_count": int(sum(v.size for v in initial.values())),
        "initial_bce": initial_loss, "final_bce": history[-1],
        "predictions": predictions.tolist(),
        "solved_xor": bool(np.array_equal((predictions > 0.5).astype(int), Y_XOR)) and history[-1] < 0.05,
        "gradient_check_relative_errors": check,
        "gradient_check_passed": max(check.values()) < 1e-7,
        "broken_backprop_relative_errors": broken,
        "broken_backprop_detected": max(broken.values()) > 1e-3,
    }
