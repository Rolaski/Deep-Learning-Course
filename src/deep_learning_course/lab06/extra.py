"""Extra task: sparse autoencoder with L1 activity regularization and a comparison of anomaly classes."""

from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np

from deep_learning_course._plots import save
from ._shared import load_digits, main_epochs, mean_mse, short_epochs
from .task02 import dense_autoencoder, fit_autoencoder
from .task06 import detect

LATENT, ACTIVE = 128, 0.01


def sparse_autoencoder(strength: float):
    """A wide ReLU latent layer; the L1 penalty replaces the narrow bottleneck."""
    return dense_autoencoder(LATENT, latent_activation="relu", latent_regularizer=keras.regularizers.L1(strength),
                             name="sparse_ae")


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_digits(fast)
    sparse, activity = {}, {}
    for strength in [0.0, 1e-4]:
        model, encoder, _ = sparse_autoencoder(strength)
        fit_autoencoder(model, data.x_train, data.x_train, main_epochs(fast))
        z = encoder.predict(data.x_test, verbose=0)
        activity[strength] = (z > ACTIVE).mean(axis=1)
        sparse[f"{strength:g}"] = {"active_share": float(activity[strength].mean()),
                                   "never_active_units": int((~(z > ACTIVE).any(axis=0)).sum()),
                                   "test_mse": mean_mse(data.x_test, model.predict(data.x_test, verbose=0))}
        row = sparse[f"{strength:g}"]
        print(f"λ = {strength:g}: aktywne {row['active_share']:.1%} neuronów, MSE {row['test_mse']:.4f}", flush=True)
    plt.figure(figsize=(6.5, 4))
    for strength, shares in activity.items():
        plt.hist(shares, bins=np.linspace(0, 1, 50), alpha=0.6, label=f"λ = {strength:g}")
    plt.xlabel(f"odsetek aktywnych neuronów latentu (> {ACTIVE}) dla obrazu")
    plt.ylabel("liczba obrazów testowych")
    plt.title("Autoenkoder rzadki: aktywność latentu")
    plt.legend()
    save(output, "sparse_activity", show)

    anomalies = {}
    for digit in [0, 1, 9]:
        anomalies[digit] = detect(digit, fast, short_epochs(fast)).scores
        print(f"Anomalia {digit}: ROC-AUC {anomalies[digit]['roc_auc']:.3f}, "
              f"recall {anomalies[digit]['recall']:.3f}", flush=True)
    aucs = {digit: row["roc_auc"] for digit, row in anomalies.items()}
    plt.figure(figsize=(5.5, 4))
    plt.bar([str(d) for d in aucs], list(aucs.values()), color="steelblue")
    plt.axhline(0.5, color="k", ls="--", label="szansa (0.5)")
    plt.ylim(0, 1.05)
    plt.xlabel("cyfra traktowana jako anomalia")
    plt.ylabel("ROC-AUC")
    plt.title("Która cyfra jest najłatwiejsza do wykrycia?")
    plt.legend()
    save(output, "anomaly_classes", show)
    plain, penalized = sparse.values()
    return {
        "sparse_autoencoder": sparse,
        "l1_reduces_activity": penalized["active_share"] < plain["active_share"],
        "l1_mse_increase_percent": 100 * (penalized["test_mse"] / plain["test_mse"] - 1),
        "anomaly_classes": anomalies, "easiest_anomaly": max(aucs, key=aucs.get),
        "hardest_anomaly": min(aucs, key=aucs.get),
        "anomaly_note": "Błąd rekonstrukcji zależy też od złożoności obrazu: prosta cyfra (np. 1) może mieć mały błąd, "
                        "mimo że model nigdy jej nie widział, i wtedy metoda zawodzi (AUC blisko lub poniżej 0.5).",
    }
