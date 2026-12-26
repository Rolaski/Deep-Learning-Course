"""Task 3: hypothesis about the KL weight beta - latent regularity vs reconstruction quality (2.4)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from deep_learning_course._plots import floats, save
from ._shared import budget, load_mnist, plot_grid
from .task01 import plot_latent, train_vae

BETAS = [0.1, 1.0, 4.0]
HYPOTHESIS = ("Zwiększenie beta poprawia regularność przestrzeni latentnej (kody bliższe N(0, I)) kosztem jakości "
              "rekonstrukcji; zmniejszenie beta działa odwrotnie.")


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_mnist(fast)
    print(f"Hipoteza: {HYPOTHESIS}")
    _, axes = plt.subplots(1, len(BETAS), figsize=(6 * len(BETAS), 5.3))
    figure, rows, reconstructions = plt.gcf(), [], [data.x_test[:10]]
    for ax, beta in zip(axes, BETAS):
        model, history = train_vae(data, budget(fast).short_epochs, beta)
        z_mean, z_log_var, _ = model.encoder.predict(data.x_test, verbose=0)
        # Standard deviation of codes sampled from q(z|x) over the whole test set; the prior has 1.
        aggregated = np.sqrt(z_mean.var(axis=0) + np.exp(z_log_var).mean(axis=0))
        rows.append({"beta": beta, "rec_loss": history["rec_loss"][-1], "kl_loss": history["kl_loss"][-1],
                     "test_rec_loss": history["val_rec_loss"][-1], "test_kl_loss": history["val_kl_loss"][-1],
                     "z_mean_std": floats(z_mean.std(axis=0)), "sampled_z_std": floats(aggregated)})
        reconstructions.append(model.decoder.predict(z_mean[:10], verbose=0))
        plot_latent(z_mean, data.y_test, f"β = {beta:g}: z_mean (test)", ax)
        print(f"β = {beta:g}: rec {rows[-1]['rec_loss']:.1f}, KL {rows[-1]['kl_loss']:.2f}, "
              f"std z_mean {np.round(rows[-1]['z_mean_std'], 2)}, std z {np.round(aggregated, 2)}", flush=True)
    plt.figure(figure.number)
    save(output, "latent_by_beta", show)
    plot_grid(np.concatenate(reconstructions), len(BETAS) + 1, 10, output, "reconstructions_by_beta", show,
              "Rekonstrukcje VAE dla różnych β", row_titles=["oryginał"] + [f"β = {b:g}" for b in BETAS])
    kl_falls = all(a["kl_loss"] > b["kl_loss"] for a, b in zip(rows, rows[1:]))
    rec_grows = all(a["rec_loss"] < b["rec_loss"] for a, b in zip(rows, rows[1:]))
    verdict = {2: "potwierdzona", 1: "potwierdzona częściowo", 0: "odrzucona"}[kl_falls + rec_grows]
    conclusion = (f"Hipoteza {verdict}: przy wzroście β KL {'maleje' if kl_falls else 'nie maleje monotonicznie'} "
                  f"({' → '.join(f'{r['kl_loss']:.1f}' for r in rows)}), a strata rekonstrukcji "
                  f"{'rośnie' if rec_grows else 'nie rośnie monotonicznie'} "
                  f"({' → '.join(f'{r['rec_loss']:.0f}' for r in rows)}). Wynik z jednego ziarna.")
    print(conclusion)
    return {"hypothesis": HYPOTHESIS, "beta_table": rows, "kl_decreases_with_beta": kl_falls,
            "reconstruction_worsens_with_beta": rec_grows, "conclusion": conclusion}
