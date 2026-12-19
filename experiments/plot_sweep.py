"""Aggregate completed sweep JSONs and render all four configurations."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.sweep import MODES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    rows = []
    for path in Path(a.results).rglob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        if record.get("status") == "complete":
            job = record["job"]
            rows.append(
                dict(
                    dataset=job["dataset"],
                    mode=job["mode"],
                    grid=job["grid"],
                    kernel=job["kernel"],
                    seed=job["seed"],
                    accuracy=record["accuracy"],
                )
            )
    if not rows:
        p.error("No completed sweep runs were found")
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "sweep.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for dataset in sorted({r["dataset"] for r in rows}):
        subset = [r for r in rows if r["dataset"] == dataset]
        grids = sorted({r["grid"] for r in subset})
        kernels = sorted({r["kernel"] for r in subset})
        fig, axes = plt.subplots(2, 2, figsize=(7, 5), constrained_layout=True)
        for ax, mode, title in zip(
            axes.flat,
            MODES,
            (
                "SCC with location",
                "SCC without location",
                "CNN with location",
                "CNN without location",
            ),
        ):
            matrix = np.full((len(grids), len(kernels)), np.nan)
            for i, g in enumerate(grids):
                for j, k in enumerate(kernels):
                    values = [
                        r["accuracy"]
                        for r in subset
                        if r["grid"] == g and r["kernel"] == k and r["mode"] == mode
                    ]
                    if values:
                        matrix[i, j] = 100 * np.mean(values)
            artist = ax.imshow(matrix, vmin=0, vmax=100, cmap="Blues", aspect="auto")
            for i, j in np.ndindex(matrix.shape):
                if np.isfinite(matrix[i, j]):
                    ax.text(
                        j,
                        i,
                        f"{matrix[i, j]:.1f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if matrix[i, j] > 60 else "black",
                    )
            ax.set(
                xticks=range(len(kernels)),
                xticklabels=kernels,
                yticks=range(len(grids)),
                yticklabels=[f"{g}×{g}" for g in grids],
                title=title,
                xlabel="Kernel side (px)",
                ylabel="Fixation grid",
            )
        fig.colorbar(artist, ax=axes, label="Accuracy (%)", shrink=0.75)
        fig.savefig(output / f"{dataset}_sweep.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
