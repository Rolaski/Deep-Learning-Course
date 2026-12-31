"""Task 2: improvement - a denoising autoencoder evaluated in the same way as the plain one."""

from pathlib import Path

import numpy as np

from ._shared import (ALPHA, METHODS, SIGMA, all_runs, by_class_table, describe_gain, metric_tables, paired_gain,
                      plot_auc_by_class, print_summary, summarize)

PROPOSAL = (f"Autoenkoder odszumiający (szum σ = {SIGMA}) musi poznać strukturę ubrań, zamiast kopiować piksele, więc "
            "jego przestrzeń latentna powinna lepiej oddzielać nieznaną klasę.")


def judge(gain: dict) -> str:
    if gain["p_value"] < ALPHA:
        return "poprawia wynik istotnie"
    return "daje zysk, ale nieistotny statystycznie" if gain["gain"] > 0 else "nie poprawia wyniku"


def run(output: Path, fast: bool = False, show: bool = False) -> dict:
    print(f"Propozycja: {PROPOSAL}", flush=True)
    plain = all_runs(output.parent, "ae", fast)  # loaded from task 1, trained when missing
    denoising = all_runs(output.parent, "dae", fast)
    tables = {**metric_tables(plain, ["ae_error", "ae_knn"], fast),
              **metric_tables(denoising, ["dae_error", "dae_knn"], fast)}
    summary = summarize(tables)
    print_summary(summary)
    gains, conclusions = {}, []
    for score, label in [("knn", "kNN w latencie"), ("error", "błąd rekonstrukcji")]:
        gains[score] = paired_gain(tables[f"dae_{score}"]["roc_auc"], tables[f"ae_{score}"]["roc_auc"])
        conclusions.append(f"{label}: odszumianie {judge(gains[score])}; {describe_gain(gains[score])}.")
    conclusion = " ".join(conclusions)
    print(conclusion)
    plot_auc_by_class(tables, output, "denoising_auc_by_class", show,
                      "Zwykły autoenkoder (AE) i odszumiający (DAE)", fast)
    best = max(tables, key=lambda method: summary[method]["roc_auc"]["mean"])
    return {
        "proposal": PROPOSAL, "conclusion": conclusion, "summary": summary,
        "roc_auc_by_class": by_class_table(tables, fast), "denoising_gain": gains, "best_method": METHODS[best],
        "mean_epochs": float(np.mean([scores["dae_epochs"] for scores in denoising.values()])),
    }
