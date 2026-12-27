"""Task 6: anomaly detection with the reconstruction error of an autoencoder (10.1)."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve

from deep_learning_course._plots import save
from ._shared import BATCH, SEED, early_stopping, load_digits, main_epochs, mse_per_sample
from .task02 import dense_autoencoder

ANOMALY = 9


@dataclass
class Detection:
    errors: np.ndarray        # reconstruction error of every test image
    is_anomaly: np.ndarray
    threshold: float          # 95th percentile of the error on held-out normal digits
    scores: dict


def detect(anomaly: int, fast: bool, epochs: int, verbose: int = 0) -> Detection:
    """Train only on the remaining digits; neither training nor the threshold sees an anomaly."""
    data = load_digits(fast)
    normal = data.x_train[data.y_train != anomaly]
    normal = normal[np.random.default_rng(SEED).permutation(len(normal))]
    held_out = len(normal) // 10
    x_val, x_train = normal[:held_out], normal[held_out:]
    model, _, _ = dense_autoencoder(16, name="anomaly_ae")
    model.fit(x_train, x_train, epochs=epochs, batch_size=BATCH, validation_data=(x_val, x_val),
              callbacks=early_stopping(), verbose=verbose)
    threshold = float(np.percentile(mse_per_sample(x_val, model.predict(x_val, verbose=0)), 95))
    errors = mse_per_sample(data.x_test, model.predict(data.x_test, verbose=0))
    truth = data.y_test == anomaly
    flagged = errors > threshold
    return Detection(errors, truth, threshold, {
        "roc_auc": float(roc_auc_score(truth, errors)), "threshold": threshold,
        "precision": float(precision_score(truth, flagged, zero_division=0)),
        "recall": float(recall_score(truth, flagged)), "f1": float(f1_score(truth, flagged)),
        "false_alarm_rate": float(flagged[~truth].mean()),
        "mean_error_normal": float(errors[~truth].mean()), "mean_error_anomaly": float(errors[truth].mean()),
    })


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_digits(fast)
    print(f"Anomalia: cyfra {ANOMALY}; trening na pozostałych cyfrach...", flush=True)
    result = detect(ANOMALY, fast, main_epochs(fast), verbose=2)
    scores, errors, truth = result.scores, result.errors, result.is_anomaly
    print(f"ROC-AUC {scores['roc_auc']:.3f}, próg {scores['threshold']:.4f}: precision {scores['precision']:.3f}, "
          f"recall {scores['recall']:.3f}, F1 {scores['f1']:.3f}, fałszywe alarmy {scores['false_alarm_rate']:.1%}")
    _, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    bins = np.linspace(0, np.percentile(errors, 99.5), 60)
    ax[0].hist(errors[~truth], bins=bins, density=True, alpha=0.6, label="normalne (0-8)")
    ax[0].hist(errors[truth], bins=bins, density=True, alpha=0.6, label=f"anomalia ({ANOMALY})")
    ax[0].axvline(result.threshold, color="k", ls="--", label="próg (95. percentyl walidacji)")
    ax[0].set_xlabel("błąd rekonstrukcji (MSE)")
    ax[0].set_ylabel("gęstość")
    ax[0].set_title("Rozkład błędu rekonstrukcji (test)")
    fpr, tpr, _ = roc_curve(truth, errors)
    ax[1].plot(fpr, tpr, label=f"AE (AUC = {scores['roc_auc']:.3f})")
    ax[1].plot([0, 1], [0, 1], "k--", lw=1, label="losowy")
    ax[1].plot(scores["false_alarm_rate"], scores["recall"], "ro", label="wybrany próg")
    ax[1].set_xlabel("FPR")
    ax[1].set_ylabel("TPR")
    ax[1].set_title("Krzywa ROC detekcji anomalii")
    for axis in ax:
        axis.legend()
        axis.grid(alpha=0.3)
    save(output, "anomaly_detection", show)

    top = np.argsort(errors)[::-1][:10]
    _, axes = plt.subplots(1, 10, figsize=(13, 2))
    for axis, i in zip(axes, top):
        axis.imshow(data.x_test[i].reshape(28, 28), cmap="gray")
        axis.set_title(f"y={data.y_test[i]}\ne={errors[i]:.3f}", fontsize=8)
        axis.axis("off")
    plt.suptitle("Obrazy testowe o największym błędzie rekonstrukcji")
    save(output, "largest_errors", show)
    # Mean error per digit shows which normal classes are confused with anomalies.
    by_digit = {int(d): float(errors[data.y_test == d].mean()) for d in np.unique(data.y_test)}
    auc_by_digit = {d: float(roc_auc_score(truth[pair], errors[pair])) for d in by_digit if d != ANOMALY
                    for pair in [truth | (data.y_test == d)]}
    easiest, hardest = max(auc_by_digit, key=auc_by_digit.get), min(auc_by_digit, key=auc_by_digit.get)
    conclusion = (f"AUC {scores['roc_auc']:.2f}: {ANOMALY} najłatwiej odróżnić od cyfry {easiest} "
                  f"(AUC {auc_by_digit[easiest]:.2f}), a najtrudniej od {hardest} ({auc_by_digit[hardest]:.2f}). "
                  f"Błąd rekonstrukcji mierzy też złożoność obrazu, więc AUC poniżej 0.5 oznacza, że model gorzej "
                  f"odtwarza znaną cyfrę niż anomalię.")
    print(conclusion)
    return {
        "anomaly": ANOMALY, **scores, "auc_better_than_chance": scores["roc_auc"] > 0.5,
        "mean_error_by_digit": by_digit, "auc_against_digit": auc_by_digit, "conclusion": conclusion,
        "largest_error_labels": [int(data.y_test[i]) for i in top],
        "threshold_note": "Próg wyznaczono wyłącznie na odłożonych cyfrach normalnych (oczekiwane ok. 5% fałszywych "
                          "alarmów); użycie przykładów anomalii lub testu do wyboru progu byłoby wyciekiem.",
    }
