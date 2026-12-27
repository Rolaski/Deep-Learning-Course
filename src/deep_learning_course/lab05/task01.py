"""Task 1: Dataset and DataLoader (1.1), MLP training loop with early stopping and saved weights (2.1)."""

import copy
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from deep_learning_course._plots import save
from ._shared import Tabular, budget, load_cancer, set_seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TabularDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        self.y = torch.as_tensor(np.asarray(y), dtype=torch.float32).reshape(-1, 1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return self.x[index], self.y[index]


def make_loaders(data: Tabular, batch_size: int = 32):
    """Shuffled training loader; validation and test loaders keep the sample order."""
    train = DataLoader(TabularDataset(data.scaled("train"), data.y_train), batch_size=batch_size, shuffle=True)
    val, test = (DataLoader(TabularDataset(data.scaled(part), getattr(data, f"y_{part}")), batch_size=256)
                 for part in ("val", "test"))
    return train, val, test


class MLP(nn.Module):
    """[Linear -> ReLU -> Dropout] for each hidden width, then a linear output (logit or regression value)."""

    def __init__(self, n_in, hidden=(64, 32), dropout=0.2, n_out=1):
        super().__init__()
        layers, width = [], n_in
        for units in hidden:
            layers += [nn.Linear(width, units), nn.ReLU(), nn.Dropout(dropout)]
            width = units
        layers.append(nn.Linear(width, n_out))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def train_epoch(model, loader, loss_fn, optimizer) -> float:
    model.train()
    total, count = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(xb)
        count += len(xb)
    return total / count


@torch.no_grad()
def evaluate(model, loader, loss_fn) -> float:
    model.eval()
    total, count = 0.0, 0
    for xb, yb in loader:
        total += loss_fn(model(xb.to(DEVICE)), yb.to(DEVICE)).item() * len(xb)
        count += len(xb)
    return total / count


@torch.no_grad()
def predict(model, x) -> np.ndarray:
    """Raw network outputs (logits or regression values) as a 1D array."""
    model.eval()
    x = torch.as_tensor(np.asarray(x, dtype=np.float32))
    return torch.cat([model(batch.to(DEVICE)).cpu() for batch in x.split(1024)]).numpy().ravel()


def predict_proba(model, x) -> np.ndarray:
    return torch.sigmoid(torch.as_tensor(predict(model, x))).numpy()


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best_loss, self.best_state, self.best_epoch = float("inf"), None, -1
        self.counter = 0

    def step(self, val_loss, model, epoch) -> bool:
        """Remember the best weights and return True when training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss, self.best_epoch, self.counter = val_loss, epoch, 0
            self.best_state = copy.deepcopy(model.state_dict())  # state_dict() alone only references the weights
        else:
            self.counter += 1
        return self.counter >= self.patience


def fit(model, train_loader, val_loader, loss_fn, learning_rate=1e-3, weight_decay=1e-4, max_epochs=300,
        patience=20):
    """AdamW training with early stopping; the model is returned with its best weights."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    stopping = EarlyStopping(patience=patience, min_delta=1e-4)
    history = {"loss": [], "val_loss": []}
    for epoch in range(max_epochs):
        history["loss"].append(train_epoch(model, train_loader, loss_fn, optimizer))
        history["val_loss"].append(evaluate(model, val_loader, loss_fn))
        if stopping.step(history["val_loss"][-1], model, epoch):
            break
    if stopping.best_state is not None:
        model.load_state_dict(stopping.best_state)
    history["best_epoch"] = stopping.best_epoch + 1
    return model, history


def train_cancer_mlp(data: Tabular, fast: bool):
    """The 64-32 network used by tasks 1, 2, and 5 (trained in a few seconds, so it is not cached)."""
    limits = budget(fast)
    set_seed()
    train_loader, val_loader, _ = make_loaders(data)
    model = MLP(data.x_train.shape[1]).to(DEVICE)
    return fit(model, train_loader, val_loader, nn.BCEWithLogitsLoss(), max_epochs=limits.max_epochs,
               patience=limits.patience)


def early_stopping_check() -> dict:
    """An artificial loss sequence; weights equal the epoch number, so a missing deepcopy would be visible."""
    layer, stopping, decisions = nn.Linear(2, 1), EarlyStopping(patience=2), []
    for epoch, loss in enumerate([1.0, 0.8, 0.9, 0.7, 0.75, 0.72]):
        with torch.no_grad():
            layer.weight.fill_(float(epoch))
        decisions.append(stopping.step(loss, layer, epoch))
    return {"decisions": decisions, "best_epoch": stopping.best_epoch, "best_loss": stopping.best_loss,
            "restored_weight": float(stopping.best_state["weight"][0, 0])}


def _plot_losses(history, marker, label, title, output, name, show):
    epochs = np.arange(1, len(history["loss"]) + 1)
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, history["loss"], label="train")
    plt.plot(epochs, history["val_loss"], label="walidacja")
    plt.axvline(marker, ls="--", color="gray", label=label)
    plt.xlabel("epoka")
    plt.ylabel("BCE")
    plt.yscale("log")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    save(output, name, show)


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data, limits = load_cancer(), budget(fast)
    shares = {part: {"samples": len(y), "malignant_share": float(y.mean())}
              for part, y in [("train", data.y_train), ("val", data.y_val), ("test", data.y_test)]}
    for part, row in shares.items():
        print(f"{part:<5} n = {row['samples']:3d}, odsetek złośliwych = {row['malignant_share']:.3f}")
    plt.figure(figsize=(9, 3.5))
    plt.bar(range(data.x_train.shape[1]), data.x_train.std(axis=0))
    plt.yscale("log")
    plt.xlabel("indeks cechy")
    plt.ylabel("odchylenie standardowe (log)")
    plt.title("Breast Cancer: skale cech przed standaryzacją (train)")
    save(output, "feature_scales", show)

    set_seed()
    train_loader, val_loader, _ = make_loaders(data)
    xb, yb = next(iter(train_loader))
    print(f"Batch: X {tuple(xb.shape)} {xb.dtype}, y {tuple(yb.shape)}, liczba batchy {len(train_loader)}")

    set_seed()
    model = MLP(30).to(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    demo = {"loss": [], "val_loss": []}
    for _ in range(limits.demo_epochs):
        demo["loss"].append(train_epoch(model, train_loader, loss_fn, optimizer))
        demo["val_loss"].append(evaluate(model, val_loader, loss_fn))
    demo_best = int(np.argmin(demo["val_loss"])) + 1
    _plot_losses(demo, demo_best, "minimum straty walidacyjnej", "MLP bez early stopping", output,
                 "without_early_stopping", show)

    check = early_stopping_check()
    start = perf_counter()
    model, history = train_cancer_mlp(data, fast)
    seconds = perf_counter() - start
    epochs_run = len(history["loss"])
    print(f"Early stopping: {epochs_run} epok, najlepsza {history['best_epoch']}, "
          f"val_loss {min(history['val_loss']):.4f}, czas {seconds:.1f} s")
    _plot_losses(history, history["best_epoch"], "przywrócona epoka", "MLP z early stopping", output,
                 "early_stopping", show)

    # Deployment needs the preprocessing as well as the weights.
    torch.save(model.state_dict(), output / "mlp_breast_cancer.pt")
    joblib.dump(data.scaler, output / "scaler.joblib")
    restored = MLP(30).to(DEVICE)
    restored.load_state_dict(torch.load(output / "mlp_breast_cancer.pt", map_location=DEVICE, weights_only=True))
    x_val = joblib.load(output / "scaler.joblib").transform(data.x_val)
    difference = float(np.abs(predict(model, data.scaled("val")) - predict(restored, x_val)).max())
    return {
        "splits": shares, "batch_x_shape": list(xb.shape), "batch_y_shape": list(yb.shape),
        "batch_dtype": str(xb.dtype), "train_batches": len(train_loader),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "early_stopping_check": check,
        "early_stopping_check_passed": check["decisions"] == [False] * 5 + [True] and check["restored_weight"] == 3.0,
        "demo_epochs": limits.demo_epochs, "demo_best_epoch": demo_best,
        "demo_final_val_loss": demo["val_loss"][-1], "demo_min_val_loss": min(demo["val_loss"]),
        "epochs_run": epochs_run, "best_epoch": history["best_epoch"], "best_val_loss": min(history["val_loss"]),
        "stopped_before_limit": epochs_run < limits.max_epochs, "training_seconds": seconds,
        "reload_max_difference": difference, "demo_history": demo, "history": history,
    }
