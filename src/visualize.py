"""Generate publication-ready benchmark figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve


def plot_calibration(result_dir: str | Path = "results"):
    result_dir = Path(result_dir)
    figure_dir = result_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    oof_dir = result_dir / "oof_predictions"
    if not oof_dir.exists() and (result_dir / "oof").exists():
        oof_dir = result_dir / "oof"  # run-dir layout
    if not oof_dir.exists():
        return

    fig, ax = plt.subplots(figsize=(7, 6))
    plotted = 0
    for path in sorted(oof_dir.glob("*.csv"))[:6]:
        frame = pd.read_csv(path)
        if {"TARGET", "PREDICTION"}.issubset(frame):
            fraction, mean = calibration_curve(
                frame["TARGET"], frame["PREDICTION"], n_bins=10, strategy="quantile"
            )
            ax.plot(mean, fraction, marker="o", label=path.stem)
            plotted += 1
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed default fraction")
    ax.set_title("Out-of-fold calibration")
    if plotted:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "fig1_calibration_curves.png", dpi=300)
    plt.close(fig)


def plot_comparisons(result_dir: str | Path = "results"):
    result_dir = Path(result_dir)
    comparison_path = result_dir / "all_comparisons.csv"
    figure_dir = result_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    if not comparison_path.exists():
        return
    result = pd.read_csv(comparison_path)

    external = result[result["suite"] == "External Ablation"]
    if not external.empty:
        labels = external["model"]
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for axis, metric in zip(axes, ("AUROC", "PR-AUC", "Brier")):
            axis.bar(np.arange(len(external)), external[f"{metric}_mean"],
                     yerr=external[f"{metric}_std"], capsize=4)
            axis.set_xticks(np.arange(len(external)))
            axis.set_xticklabels(labels, rotation=35, ha="right")
            axis.set_ylabel(metric)
        fig.suptitle("External data ablation")
        fig.tight_layout()
        fig.savefig(figure_dir / "fig2_external_data_ablation.png", dpi=300)
        plt.close(fig)

    prototype = result[result["suite"] == "Prototype Sub-Models"]
    if not prototype.empty:
        fig, ax = plt.subplots(figsize=(10, max(4, len(prototype) * 0.38)))
        y_pos = np.arange(len(prototype))
        ax.barh(y_pos, prototype["AUROC_mean"],
                xerr=prototype["AUROC_std"], capsize=3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(prototype["model"], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("AUROC")
        ax.set_title("Prototype sub-model comparison")
        fig.tight_layout()
        fig.savefig(figure_dir / "fig3_prototype_submodels_comparison.png", dpi=300)
        plt.close(fig)


def main(result_dir: str | Path = "results"):
    """Plot from ``result_dir`` (default results/ = the published official run; pass a run
    dir such as results/smoke/<id> to plot a smoke run without touching results/figures)."""
    plot_calibration(result_dir)
    plot_comparisons(result_dir)
    print(f"Saved figures to {Path(result_dir) / 'figures'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", default="results",
                        help="results/ (official) or a run dir, e.g. results/smoke/<run_id>")
    main(parser.parse_args().result_dir)
