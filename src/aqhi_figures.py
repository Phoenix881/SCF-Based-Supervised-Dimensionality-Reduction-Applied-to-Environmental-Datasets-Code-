"""Draw the AQHI study figures from saved validation and test artifacts."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


def figures(out):
    scores = json.loads((out / "test.json").read_text(encoding="utf-8"))
    grid = pd.read_csv(out / "validation_grid.csv")
    history = pd.read_csv(out / "selected_scf_history.csv")
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "savefig.facecolor": "white"}):
        compression(out, grid, scores["selected"])
        confusions(out, scores["scores"])
        convergence(out, history)


def compression(out, grid, selected):
    fig, ax = plt.subplots(figsize=(8.4, 4.3), layout="constrained")
    pca = grid[grid.method == "PCA"]
    ax.plot(pca.dimensions, pca.macro_f1, marker="o", color="#205a85", label="PCA")
    colors = ["#9e451b", "#925781", "#347764"]
    for (alpha, rows), color, marker in zip(grid[grid.method == "SCF"].groupby("alpha"),
                                              colors, ["s", "^", "D"]):
        ax.plot(rows.dimensions, rows.macro_f1, marker=marker, color=color, label=f"SCF, α = {alpha:g}")
    for name, style, color in [("Unreduced", "--", "#404448"), ("Persistence", ":", "#716758")]:
        ax.axhline(grid[grid.method == name].macro_f1.iloc[0], linestyle=style, color=color, label=name)
    ax.axvline(selected["dimensions"], color="0.7", linewidth=1, zorder=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(pca.dimensions, [f"{k}\n{384 // k}∶1" for k in pca.dimensions])
    ax.set(xlabel="Retained coordinates and input-to-projection ratio", ylabel="Validation macro F1",
           title=f"Choosing a common dimension on 2023 forecasts  ·  selected k = {selected['dimensions']}")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    fig.savefig(out / "validation_compression.png", dpi=200)
    plt.close(fig)


def confusions(out, scores):
    bands = ["1–3", "4–6", "7+"]
    fig, axes = plt.subplots(2, 2, figsize=(7.7, 6.7), layout="constrained")
    for ax, (method, result) in zip(axes.flat, scores.items()):
        counts = np.array(result["confusion"])
        share = counts / counts.sum(axis=1, keepdims=True)
        image = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for (row, col), value in np.ndenumerate(share):
            ax.text(col, row, f"{counts[row, col]:,}\n{value:.1%}", ha="center", va="center",
                    color="white" if value > 0.6 else "#172331", fontsize=9)
        ax.set_xticks(range(3), bands)
        ax.set_yticks(range(3), bands)
        ax.set_title("Persistence" if method == "Persistence" else
                     ("Unreduced KNN" if method == "Unreduced" else f"{method} + KNN"))
        ax.label_outer()
    origins = sum(map(sum, scores["Persistence"]["confusion"]))
    fig.suptitle(f"Tuen Mun six hours ahead  ·  {origins:,} forecast origins in 2024", fontsize=14)
    fig.supxlabel("Predicted AQHI category")
    fig.supylabel("Observed AQHI category")
    fig.colorbar(image, ax=axes, shrink=0.82, format=PercentFormatter(1),
                 label="Share within observed category")
    fig.savefig(out / "test_confusions.png", dpi=200)
    plt.close(fig)


def convergence(out, history):
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.5, 3.7), layout="constrained")
    it = history.iteration
    a.plot(it, history.objective, marker="o", color="#9e451b")
    a.set(xlabel="SCF update", ylabel="Trace ratio", title="Training objective")
    b.semilogy(it, history.residual, marker="o", color="#205a85", label="Nonlinear residual")
    b.semilogy(it, history.subspace_error, marker="s", color="#347764", label="Projector error")
    b.set(xlabel="SCF update", ylabel="Magnitude (log scale)", title="Distance to convergence")
    b.legend(frameon=False)
    for ax in (a, b):
        ax.set_xticks(it)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("SCF on the frozen 2022 training problem", fontsize=14)
    fig.savefig(out / "scf_convergence.png", dpi=200)
    plt.close(fig)
