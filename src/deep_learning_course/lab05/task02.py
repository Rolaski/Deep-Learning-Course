"""Task 2: classical baselines, decision threshold with a target recall (3.1), and Platt calibration (3.2)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from deep_learning_course._plots import plot_confusion, save
from ._shared import SEED, budget, load_cancer, print_table
from .task01 import predict, predict_proba, train_cancer_mlp

TARGET_RECALL = 0.98


def baselines(trees: int) -> dict:
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "RandomForest": RandomForestClassifier(n_estimators=trees, random_state=SEED),
        "HistGB": HistGradientBoostingClassifier(random_state=SEED),
    }


def classification_metrics(y, p, threshold=0.5) -> dict:
    labels = (p >= threshold).astype(int)
    return {"ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p), "Brier": brier_score_loss(y, p),
            "Accuracy": accuracy_score(y, labels), "Recall": recall_score(y, labels),
            "Precision": precision_score(y, labels, zero_division=0), "F1": f1_score(y, labels)}


def threshold_for_recall(y, p, target=TARGET_RECALL) -> float:
    """The most precise threshold among those reaching the target recall (0.5 if there is none)."""
    precision, recall, thresholds = precision_recall_curve(y, p)
    precision, recall = precision[:-1], recall[:-1]  # the last point has no threshold
    allowed = recall >= target
    if not allowed.any():
        return 0.5
    return float(thresholds[np.argmax(np.where(allowed, precision, -1.0))])


def threshold_metrics(y, p, threshold) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, (p >= threshold).astype(int), labels=[0, 1]).ravel()
    return {"threshold": threshold, "recall": tp / (tp + fn), "precision": tp / max(tp + fp, 1),
            "specificity": tn / (tn + fp), "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


def platt_scaling(val_logits, y_val, logits) -> np.ndarray:
    """Logistic regression on validation logits applied to new logits."""
    calibrator = LogisticRegression().fit(val_logits.reshape(-1, 1), y_val)
    return calibrator.predict_proba(logits.reshape(-1, 1))[:, 1]


def _plot_curves(y, probabilities, output, show):
    _, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, p in probabilities.items():
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, p):.3f})")
        precision, recall, _ = precision_recall_curve(y, p)
        axes[1].plot(recall, precision, label=f"{name} (AP={average_precision_score(y, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="losowy")
    axes[1].axhline(y.mean(), color="k", ls="--", lw=1, label=f"losowy (prewalencja {y.mean():.2f})")
    for ax, xlabel, ylabel, title in [(axes[0], "FPR (1 - specyficzność)", "TPR (czułość)", "ROC (walidacja)"),
                                      (axes[1], "recall", "precision", "Precision-recall (walidacja)")]:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    save(output, "roc_pr_curves", show)


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    data = load_cancer()
    p_val, p_test = {}, {}
    for name, model in baselines(budget(fast).trees).items():
        model.fit(data.x_train, data.y_train)
        p_val[name], p_test[name] = (model.predict_proba(x)[:, 1] for x in (data.x_val, data.x_test))
    network, _ = train_cancer_mlp(data, fast)
    p_val["MLP"], p_test["MLP"] = (predict_proba(network, data.scaled(part)) for part in ("val", "test"))
    val_table = {name: classification_metrics(data.y_val, p) for name, p in p_val.items()}
    test_table = {name: classification_metrics(data.y_test, p) for name, p in p_test.items()}
    print("Walidacja (próg 0.5):")
    print_table(val_table)
    print("Test (próg 0.5, tylko do raportu):")
    print_table(test_table)
    plot_confusion(data.y_val, (p_val["MLP"] >= 0.5).astype(int), ["łagodny", "złośliwy"], output,
                   "mlp_confusion", show, "MLP - macierz pomyłek (walidacja, próg 0.5)")
    _plot_curves(data.y_val, p_val, output, show)

    threshold = threshold_for_recall(data.y_val, p_val["MLP"])
    precision, recall, thresholds = precision_recall_curve(data.y_val, p_val["MLP"])
    plt.figure(figsize=(7, 4))
    plt.plot(thresholds, precision[:-1], label="precision")
    plt.plot(thresholds, recall[:-1], label="recall")
    plt.axvline(threshold, color="crimson", ls="--", label=f"wybrany próg = {threshold:.3f}")
    plt.axvline(0.5, color="gray", ls=":", label="próg 0.5")
    plt.axhline(TARGET_RECALL, color="k", lw=0.8, label=f"cel: recall {TARGET_RECALL}")
    plt.xlabel("próg decyzyjny")
    plt.ylabel("wartość metryki")
    plt.title("MLP: precision i recall w funkcji progu (walidacja)")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    save(output, "threshold", show)
    threshold_table = {name: threshold_metrics(data.y_test, p_test["MLP"], value)
                       for name, value in [("próg 0.5", 0.5), ("próg wybrany", threshold)]}
    print("Progi na teście:")
    print_table(threshold_table, digits=3)
    test_recall = threshold_table["próg wybrany"]["recall"]

    calibrated = platt_scaling(predict(network, data.scaled("val")), data.y_val, predict(network, data.scaled("test")))
    plt.figure(figsize=(6, 5.5))
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="idealna kalibracja")
    curves = {"MLP": p_test["MLP"], "MLP po Platcie": calibrated, "LogReg": p_test["LogReg"],
              "RandomForest": p_test["RandomForest"]}
    for name, p in curves.items():
        observed, predicted = calibration_curve(data.y_test, p, n_bins=5, strategy="quantile")
        plt.plot(predicted, observed, "o-", label=f"{name} (Brier={brier_score_loss(data.y_test, p):.4f})")
    plt.xlabel("średnie przewidziane prawdopodobieństwo")
    plt.ylabel("odsetek złośliwych")
    plt.title("Krzywe kalibracji (test, 5 przedziałów kwantylowych)")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    save(output, "calibration", show)
    before, after = (float(brier_score_loss(data.y_test, p)) for p in (p_test["MLP"], calibrated))
    auc_before, auc_after = (float(roc_auc_score(data.y_test, p)) for p in (p_test["MLP"], calibrated))
    print(f"Brier MLP: {before:.4f} -> {after:.4f} po Platcie; ROC-AUC {auc_before:.4f} -> {auc_after:.4f}")
    positives = int(data.y_test.sum())
    return {
        "validation_metrics": val_table, "test_metrics": test_table,
        "selected_threshold": threshold, "threshold_test_metrics": threshold_table,
        "test_recall_target_reached": test_recall >= TARGET_RECALL,
        "threshold_note": f"Próg wybrano na {int(data.y_val.sum())} złośliwych przypadkach walidacyjnych, dokładnie na "
                          f"krawędzi warunku; na teście jedna z {positives} pacjentek zmienia czułość o "
                          f"{100 / positives:.1f} p.p. Margines zwiększa wyższy cel na walidacji (np. 99-100%) albo "
                          "wybór progu na predykcjach out-of-fold z całej części deweloperskiej.",
        "brier_before_platt": before, "brier_after_platt": after, "platt_improved_brier": after < before,
        "roc_auc_unchanged_by_platt": bool(np.isclose(auc_before, auc_after)),
    }
