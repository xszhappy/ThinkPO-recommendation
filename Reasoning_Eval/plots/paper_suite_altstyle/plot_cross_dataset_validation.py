from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path(__file__).resolve().parent


def main() -> None:
    datasets = ["Electronics", "Home & Kitchen"]
    methods = ["Base", "SFT", "Best DPO"]
    hit_ratio = np.array(
        [
            [31.27, 35.93, 38.20],
            [26.87, 29.13, 31.07],
        ]
    )
    valid_ratio = np.array(
        [
            [98.40, 99.33, 99.53],
            [99.73, 100.00, 100.00],
        ]
    )

    colors = ["#C8D8E8", "#7FB3D5", "#E7A76F"]
    edge = "#2F3A45"

    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=280)
    x = np.arange(len(datasets))
    width = 0.22
    offsets = np.linspace(-width, width, len(methods))

    for idx, method in enumerate(methods):
        bars = ax.bar(
            x + offsets[idx],
            hit_ratio[:, idx],
            width=width,
            label=method,
            color=colors[idx],
            edgecolor=edge,
            linewidth=0.8,
        )
        for bar in bars:
            value = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.55,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=edge,
            )

    ax2 = ax.twinx()
    for idx, method in enumerate(methods):
        ax2.plot(
            x + offsets[idx],
            valid_ratio[:, idx],
            marker="o",
            markersize=4.8,
            linewidth=1.4,
            color=colors[idx],
            markeredgecolor=edge,
            markeredgewidth=0.7,
            alpha=0.95,
        )

    ax.set_ylabel("HitRatio@1 (%)", fontsize=10.5)
    ax2.set_ylabel("ValidRatio (%)", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=10.5)
    ax.set_ylim(0, 44)
    ax2.set_ylim(96, 100.6)
    ax.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.35)
    ax.set_axisbelow(True)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=3,
        frameon=False,
        fontsize=9.5,
    )
    ax.set_title(
        "Cross-Dataset Validation under the Same Candidate Protocol",
        fontsize=12.2,
        fontweight="bold",
        pad=24,
    )

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig11_cross_dataset_validation_alt.png", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / "fig11_cross_dataset_validation_alt.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
