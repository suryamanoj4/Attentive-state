#!/usr/bin/env python3
"""Generate the draft paper figures from the finalized result tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def fig1_concept() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    ax.axis("off")
    boxes = [
        (0.02, "Input\n$x_t$", "#E8F0FE"),
        (0.21, "Encoder", "#E8F0FE"),
        (0.40, "Transition\n$A_t$", "#FCE8E6"),
        (0.60, "State slots\n$H_t \\in R^{L\\times d}$", "#FCE8E6"),
        (0.82, "Readout\n$R(H_t,x_t)$", "#E6F4EA"),
    ]
    width = 0.15
    for x, label, color in boxes:
        ax.add_patch(
            plt.Rectangle((x, 0.42), width, 0.30, facecolor=color, edgecolor="#555555", lw=0.8)
        )
        ax.text(x + width / 2, 0.57, label, ha="center", va="center", fontsize=9)
    for x in [0.17, 0.36, 0.55, 0.75]:
        ax.annotate(
            "",
            xy=(x + 0.04, 0.57),
            xytext=(x, 0.57),
            arrowprops={"arrowstyle": "->", "lw": 0.8},
        )
    ax.annotate(
        "",
        xy=(0.985, 0.57),
        xytext=(0.97, 0.57),
        arrowprops={"arrowstyle": "->", "lw": 0.8},
    )
    ax.text(0.985, 0.50, "$y_t$", ha="center", va="top", fontsize=9)
    ax.text(
        0.47,
        0.20,
        "Transition / initialization sets the state-tracking class.\n"
        "Readout attention changes how the state is queried, not what it can track.",
        ha="center",
        va="center",
        fontsize=9,
        color="#333333",
    )
    fig.savefig(OUT / "fig1_concept.png")
    plt.close(fig)


def fig2_a5() -> None:
    states = ["Diagonal", "Block-dense", "Cascade\nrandom init", "Cascade\nblock init"]
    attention = [1.7, 87.9, 19.1, 66.7]
    linear = [1.7, 40.0, 35.4, np.nan]
    x = np.arange(len(states))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.bar(x - width / 2, attention, width, label="Attention readout", color="#2E6F9E")
    ax.bar(x + width / 2, linear, width, label="Linear readout", color="#C9A227")
    for i, v in enumerate(attention):
        ax.text(i - width / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    for i, v in enumerate(linear):
        if not np.isnan(v):
            ax.text(i + width / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, states)
    ax.set_ylabel("A5 accuracy at length 5120 (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(OUT / "fig2_a5.png")
    plt.close(fig)


def fig3_mqar_gap() -> None:
    pairs = [8, 16, 32, 64]
    series = {
        "H1 block, 16q, 66.6k": [13.9, 12.1, 7.5, 3.3],
        "H2 bridge, 16q, 24.7k": [16.5, 12.3, 7.7, 2.7],
        "H2 bridge, 16q, 32.8k": [2.8, 2.2, 2.0, 0.7],
        "H2 follow-up, 8q, 24.7k": [-3.5, -2.2, -0.2, -0.2],
    }
    styles = ["-o", "--s", ":^", "-.d"]
    colors = ["#2E6F9E", "#2A9D8F", "#E9C46A", "#C44536"]
    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    for (label, values), style, color in zip(series.items(), styles, colors, strict=True):
        ax.plot(pairs, values, style, label=label, color=color, lw=1.6, ms=4)
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set_xticks(pairs)
    ax.set_xlabel("Evaluation pairs $P$")
    ax.set_ylabel("Attention − gated linear (pp)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)
    fig.savefig(OUT / "fig3_mqar_gap.png")
    plt.close(fig)


def fig4_slots() -> None:
    geometries = ["L=4,d=16", "L=4,d=32", "L=4,d=64", "L=2,d=32", "L=8,d=32"]
    attention = [34.9, 88.0, 55.7, 10.7, 37.4]
    slot_gated = [4.4, 66.9, 46.0, 49.3, 34.8]
    x = np.arange(len(geometries))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.bar(x - width / 2, attention, width, label="Attention", color="#2E6F9E")
    ax.bar(x + width / 2, slot_gated, width, label="Slot-gated", color="#8AB17D")
    for i, v in enumerate(attention):
        ax.text(i - width / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    for i, v in enumerate(slot_gated):
        ax.text(i + width / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, geometries)
    ax.set_ylabel("A5 accuracy at length 5120 (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(OUT / "fig4_slots.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1_concept()
    fig2_a5()
    fig3_mqar_gap()
    fig4_slots()
    print(f"wrote figures to {OUT}")
