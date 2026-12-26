"""Task 6: the same DCGAN in PyTorch with explicit alternating optimization (4.1)."""

import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from deep_learning_course._plots import floats, save
from ._shared import SEED, budget, load_fashion, plot_grid

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LATENT_DIM = 64


class Generator(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.dense = nn.Sequential(nn.Linear(latent_dim, 128 * 7 * 7, bias=False), nn.BatchNorm1d(128 * 7 * 7),
                                   nn.LeakyReLU(0.2))
        self.conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(64, 1, 4, 2, 1), nn.Tanh())

    def forward(self, z):
        return self.conv(self.dense(z).view(-1, 128, 7, 7))


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1), nn.LeakyReLU(0.2), nn.Conv2d(64, 128, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 7 * 7, 1))

    def forward(self, x):
        return self.network(x)


def gan_step(generator, discriminator, g_optimizer, d_optimizer, real, loss_fn) -> tuple[float, float]:
    """One discriminator step followed by one generator step on the same fake batch."""
    ones, zeros = torch.ones(len(real), 1, device=real.device), torch.zeros(len(real), 1, device=real.device)
    fake = generator(torch.randn(len(real), LATENT_DIM, device=real.device))
    # detach() cuts the graph, so the discriminator loss does not reach the generator.
    d_loss = loss_fn(discriminator(real), 0.9 * ones) + loss_fn(discriminator(fake.detach()), zeros)
    d_optimizer.zero_grad()
    d_loss.backward()
    d_optimizer.step()

    g_loss = loss_fn(discriminator(fake), ones)
    g_optimizer.zero_grad()
    g_loss.backward()
    g_optimizer.step()
    return d_loss.item(), g_loss.item()


@torch.no_grad()
def generate(generator, count: int, seed: int) -> np.ndarray:
    """Images as (n, 28, 28, 1), the layout used by the Keras models."""
    generator.eval()
    z = torch.randn(count, LATENT_DIM, generator=torch.Generator().manual_seed(seed))
    images = torch.cat([generator(batch.to(DEVICE)).cpu() for batch in z.split(256)])
    return images.permute(0, 2, 3, 1).numpy()


def train_and_save(task_dir: Path, fast: bool):
    # Fashion-MNIST comes from the Keras cache in NCHW layout, so torchvision is not needed.
    images = torch.from_numpy(load_fashion(fast).x_train).permute(0, 3, 1, 2)
    torch.manual_seed(SEED)
    loader = DataLoader(TensorDataset(images), batch_size=128, shuffle=True, drop_last=True)
    generator, discriminator = Generator().to(DEVICE), Discriminator().to(DEVICE)
    g_optimizer, d_optimizer = (torch.optim.Adam(network.parameters(), lr=2e-4, betas=(0.5, 0.999))
                                for network in (generator, discriminator))
    loss_fn, history = nn.BCEWithLogitsLoss(), {"d_loss": [], "g_loss": []}
    epochs = budget(fast).torch_epochs
    for epoch in range(epochs):
        generator.train()
        discriminator.train()
        for (real,) in loader:
            losses = gan_step(generator, discriminator, g_optimizer, d_optimizer, real.to(DEVICE), loss_fn)
            for key, value in zip(history, losses):
                history[key].append(value)
        d_mean, g_mean = (np.mean(values[-len(loader):]) for values in history.values())
        print(f"epoka {epoch + 1}/{epochs}: D {d_mean:.3f} | G {g_mean:.3f}", flush=True)
    task_dir.mkdir(parents=True, exist_ok=True)
    torch.save(generator.state_dict(), task_dir / "generator.pt")
    return generator, discriminator, history, len(loader)


def trained_torch_generator(task_dir: Path, fast: bool) -> Generator:
    """Load the PyTorch generator saved by task 6, training it when missing."""
    path = task_dir / "generator.pt"
    if not path.exists():
        print("Brak generatora z zadania 6 - trening GAN w PyTorch...", flush=True)
        return train_and_save(task_dir, fast)[0]
    generator = Generator().to(DEVICE)
    generator.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return generator


def _keras_epoch_seconds(output: Path):
    path = output.parent / "task04" / "results.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["results"]["seconds_per_epoch"]


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    epochs = budget(fast).torch_epochs
    print(f"PyTorch DCGAN: {epochs} epok, latent {LATENT_DIM}, urządzenie {DEVICE}...", flush=True)
    start = perf_counter()
    generator, discriminator, history, steps = train_and_save(output, fast)
    seconds = perf_counter() - start
    plt.figure(figsize=(8, 3.8))
    for key, label in [("d_loss", "strata D"), ("g_loss", "strata G")]:
        plt.plot(history[key], alpha=0.7, lw=0.8, label=label)
    plt.xlabel("krok (batch)")
    plt.ylabel("BCE")
    plt.title("PyTorch DCGAN: straty w krokach")
    plt.legend()
    plt.grid(alpha=0.3)
    save(output, "torch_losses", show)
    plot_grid(generate(generator, 16, seed=SEED), 2, 8, output, "torch_samples", show,
              "PyTorch DCGAN: próbki z ustalonego szumu", limits=(-1, 1))
    by_epoch = {key: floats(np.reshape(values, (epochs, steps)).mean(axis=1)) for key, values in history.items()}
    return {
        "generator_parameters": sum(p.numel() for p in generator.parameters()),
        "discriminator_parameters": sum(p.numel() for p in discriminator.parameters()),
        "epochs": epochs, "steps": len(history["d_loss"]), "seconds_per_epoch": seconds / epochs,
        "keras_seconds_per_epoch": _keras_epoch_seconds(output),
        "final_d_loss": by_epoch["d_loss"][-1], "final_g_loss": by_epoch["g_loss"][-1], "losses_by_epoch": by_epoch,
        "detach_note": "Bez detach() strata D liczyłaby też gradienty G i zwolniła graf fake, więc backward() "
                       "w kroku G zgłosiłby błąd.",
    }
