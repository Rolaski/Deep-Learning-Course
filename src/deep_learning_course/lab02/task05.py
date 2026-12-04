"""Task 5: the same MLP in PyTorch with a hand-written training loop (5.1)."""

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from deep_learning_course._plots import save
from ._shared import SEED, keras_epochs, moons_split, plot_boundary
from .task04 import train_moons_sequential

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MLP(nn.Module):
    def __init__(self, n_in=2, n_hidden=16, n_layers=2, n_out=1):
        super().__init__()
        layers, width = [], n_in
        for _ in range(n_layers):
            layers += [nn.Linear(width, n_hidden), nn.ReLU()]
            width = n_hidden
        layers.append(nn.Linear(width, n_out))  # logits, no sigmoid
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        out = self.network(x)
        return out.squeeze(-1) if out.shape[-1] == 1 else out


def _step(model, loader, loss_fn, optimizer=None):
    total_loss, correct, count = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        if optimizer is not None:
            optimizer.zero_grad()
        logits = model(xb)
        loss = loss_fn(logits, yb)
        if optimizer is not None:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * len(xb)
        correct += ((logits > 0).float() == yb).sum().item()
        count += len(xb)
    return total_loss / count, correct / count


def train_epoch(model, loader, optimizer, loss_fn):
    model.train()
    return _step(model, loader, loss_fn, optimizer)


def evaluate(model, loader, loss_fn):
    model.eval()
    with torch.no_grad():
        return _step(model, loader, loss_fn)


def predict_proba(model, points):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.as_tensor(points, device=DEVICE))).cpu().numpy()


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    x_tr, x_va, y_tr, y_va = moons_split(fast)
    train_loader = DataLoader(TensorDataset(torch.tensor(x_tr), torch.tensor(y_tr, dtype=torch.float32)),
                              batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(x_va), torch.tensor(y_va, dtype=torch.float32)),
                            batch_size=256)
    torch.manual_seed(SEED)
    model = MLP().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    epochs = keras_epochs(fast)
    history = {"loss": [], "val_loss": [], "acc": [], "val_acc": []}
    start = perf_counter()
    for epoch in range(epochs):
        loss, acc = train_epoch(model, train_loader, optimizer, loss_fn)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn)
        for key, value in zip(history, [loss, val_loss, acc, val_acc]):
            history[key].append(value)
        if epoch % max(1, epochs // 5) == 0 or epoch == epochs - 1:
            print(f"epoka {epoch + 1:3d}: loss {loss:.4f} | val_loss {val_loss:.4f} | val_acc {val_acc:.4f}")
    seconds = perf_counter() - start

    print("Trening referencyjnego modelu Keras do porównania...", flush=True)
    keras_model, keras_history, _ = train_moons_sequential(fast)
    _, ax = plt.subplots(1, 3, figsize=(17, 4.3))
    for axis, (key, keras_key, title) in zip(ax, [("loss", "loss", "Strata BCE"),
                                                  ("acc", "accuracy", "Dokładność")]):
        axis.plot(history[key], label="PyTorch train")
        axis.plot(history[f"val_{key}"], label="PyTorch walidacja")
        axis.plot(keras_history[f"val_{keras_key}"], "--", alpha=0.7, label="Keras walidacja")
        axis.set_title(f"{title}: PyTorch vs Keras")
        axis.set_xlabel("epoka")
        axis.legend()
        axis.grid(alpha=0.3)
    plot_boundary(lambda p: predict_proba(model, p), x_va, y_va, ax=ax[2],
                  title=f"PyTorch MLP (val acc = {history['val_acc'][-1]:.3f})")
    save(output, "pytorch_vs_keras", show)
    return {
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "keras_parameter_count": keras_model.count_params(),
        "final_val_loss": history["val_loss"][-1], "final_val_accuracy": history["val_acc"][-1],
        "keras_final_val_accuracy": keras_history["val_accuracy"][-1],
        "training_seconds": seconds, "history": history,
    }
