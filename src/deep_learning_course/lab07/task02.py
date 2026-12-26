"""Task 2: interpolation between two digits in pixel space and in the VAE latent space (2.3)."""

from pathlib import Path

import numpy as np

from ._shared import load_mnist, plot_grid
from .task01 import trained_vae


def linear_path(start, end, steps=10) -> np.ndarray:
    """(1 - t) * start + t * end for t evenly spaced in [0, 1]."""
    t = np.linspace(0, 1, steps, dtype="float32").reshape(-1, *[1] * np.ndim(start))
    return (1 - t) * start + t * end


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_mnist(fast)
    model = trained_vae(output.parent / "task01", fast)
    pairs, rows, titles = [(1, 8), (0, 7), (3, 6)], [], []
    latent_steps = {}
    for a, b in pairs:
        x_a, x_b = (data.x_test[np.argmax(data.y_test == digit)] for digit in (a, b))
        z_a, z_b = model.encoder.predict(np.stack([x_a, x_b]), verbose=0)[0]
        path = linear_path(z_a, z_b)
        rows += [linear_path(x_a, x_b), model.decoder.predict(path, verbose=0)]
        titles += [f"{a} → {b}: piksele", f"{a} → {b}: latent VAE"]
        latent_steps[f"{a}-{b}"] = {"z_start": z_a, "z_end": z_b}
    plot_grid(np.concatenate(rows), len(rows), 10, output, "interpolation", show,
              "Interpolacja w pikselach i w przestrzeni latentnej VAE", row_titles=titles)
    # Blending leaves many half-gray pixels, while decoded images keep dark background and bright strokes.
    gray = [float(((row[4:6] > 0.25) & (row[4:6] < 0.75)).mean()) for row in rows]
    pixels, latent = float(np.mean(gray[::2])), float(np.mean(gray[1::2]))
    print(f"Udział szarych pikseli w połowie drogi: piksele {pixels:.3f}, latent {latent:.3f}")
    return {
        "pairs": latent_steps, "mid_gray_share_pixels": pixels, "mid_gray_share_latent": latent,
        "note": "Interpolacja w pikselach nakłada dwa obrazy na siebie (przenikanie), a w przestrzeni latentnej "
                "stopniowo zmienia kształt i przechodzi przez obszary innych cyfr.",
    }
