"""Visualize real kernel trajectories from training snapshots."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F


def select_distinct(kernels, count):
    vectors = kernels.flatten(1)
    centered = vectors - vectors.mean(1, keepdim=True)
    norm = centered.norm(dim=1)
    vectors = F.normalize(centered, dim=1)
    chosen = [int(norm.argmax())]
    distance = 1 - (vectors @ vectors[chosen[0]]).abs()
    for _ in range(min(count, len(vectors)) - 1):
        distance[chosen] = -1
        index = int(distance.argmax())
        chosen.append(index)
        distance = torch.minimum(distance, 1 - (vectors @ vectors[index]).abs())
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--snapshots", required=True, help="kernels.pt from experiments.train"
    )
    p.add_argument("--output", required=True)
    p.add_argument("--features", type=int, default=25)
    p.add_argument("--stages", type=int, default=5)
    a = p.parse_args()
    snapshots = torch.load(a.snapshots, weights_only=True, map_location="cpu")
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    selected = select_distinct(snapshots[-1], a.features)
    epochs = (
        torch.linspace(0, len(snapshots) - 1, min(a.stages, len(snapshots)))
        .round()
        .long()
        .tolist()
    )
    fig, axes = plt.subplots(
        len(epochs),
        len(selected),
        figsize=(0.48 * len(selected), 0.6 * len(epochs)),
        squeeze=False,
    )
    for row, epoch in enumerate(epochs):
        for col, index in enumerate(selected):
            axes[row, col].imshow(
                snapshots[epoch, index, 0], cmap="gray", vmin=0, vmax=1
            )
            axes[row, col].axis("off")
        axes[row, 0].text(
            -0.15,
            0.5,
            f"Epoch {epoch}",
            transform=axes[row, 0].transAxes,
            ha="right",
            va="center",
            fontsize=7,
        )
    fig.savefig(output / "feature_convergence.pdf", bbox_inches="tight")
    plt.close(fig)
    for name, indices in (
        ("selected", selected),
        ("all", list(range(snapshots.shape[1]))),
    ):
        cols = min(10, len(indices))
        rows = (len(indices) + cols - 1) // cols
        fig, axes = plt.subplots(
            rows, cols, figsize=(cols * 0.65, rows * 0.65), squeeze=False
        )
        for ax in axes.flat:
            ax.set_axis_off()
        for ax, index in zip(axes.flat, indices):
            ax.imshow(snapshots[-1, index, 0], cmap="gray", vmin=0, vmax=1)
        fig.savefig(output / f"final_features_{name}.pdf", bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
