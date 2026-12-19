"""Compare cumulative decision spikes across fixations on held-out images."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from cortical_column import Column
from cortical_column.datasets import load_data
from cortical_column.layers.L4 import extract_patches


@torch.no_grad()
def traces(model, images, batch_size=64):
    if model.decision.race and not model.decision.burst_race:
        raise ValueError(
            "This checkpoint emits a terminal decision spike only. Train a spike-count model for this assay."
        )
    records = []
    for batch in images.split(batch_size):
        codes = model._feature_codes(
            (25 * model.l4.drive(batch, model.centers)).round(), cue=False
        )
        model.decision.reset(len(batch), learning=False)
        counts = []
        for slot in range(codes.shape[1]):
            model.decision.present(codes[:, slot], slot, model.config.decision_steps)
            counts.append(model.decision.counts.clone().cpu())
        records.append(torch.stack(counts, 1))
    return torch.cat(records)


def stable_fixation(counts, labels):
    truth = counts.gather(2, labels[:, None, None].expand(-1, counts.shape[1], 1))
    leads = (truth == counts.amax(2, keepdim=True)) & (
        (counts == truth).sum(2, keepdim=True) == 1
    )
    stable = leads.squeeze(-1).flip(1).cumprod(1).flip(1).bool()
    q = counts.shape[1]
    positions = torch.arange(1, q + 1).expand(len(counts), -1)
    return positions.masked_fill(~stable, q + 1).amin(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--with-location", required=True)
    p.add_argument("--without-location", required=True)
    p.add_argument("--dataset", choices=("caltech", "mnist"), required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--output", required=True)
    p.add_argument("--images", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--subset", action="store_true")
    p.add_argument(
        "--input-evoked",
        action="store_true",
        help="Plot nonnegative counts above the tonic-only firing count.",
    )
    a = p.parse_args()
    models = [
        Column.load(path, a.device) for path in (a.with_location, a.without_location)
    ]
    if (
        models[0].config.location_control != "correct"
        or models[1].config.location_control != "all-active"
    ):
        p.error(
            "Supply separately trained with-location and all-active checkpoints in that order."
        )
    images, labels = load_data(
        a.dataset,
        1,
        a.images,
        root=a.data,
        seed=models[0].config.seed,
        full=not a.subset,
    )[1]
    activity = [traces(m, images, a.batch_size) for m in models]
    # Each IF window has an exact tonic-only baseline of 0.5 spike/step.
    evoked = []
    for model, counts in zip(models, activity):
        increments = counts.diff(dim=1, prepend=torch.zeros_like(counts[:, :1]))
        evoked.append(
            (increments - model.config.decision_steps // 2).clamp_min(0).cumsum(1)
        )
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    names = ("With location", "Without location")
    summary = {}
    with (output / "decision_counts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "mode",
                "image",
                "label",
                "fixation",
                "class",
                "spikes",
                "input_evoked_spikes",
            ]
        )
        for name, counts, specific in zip(names, activity, evoked):
            for i, rows in enumerate(counts.tolist()):
                for q, values in enumerate(rows):
                    writer.writerows(
                        (
                            name,
                            i,
                            int(labels[i]),
                            q + 1,
                            j,
                            value,
                            float(specific[i, q, j]),
                        )
                        for j, value in enumerate(values)
                    )
            settled = stable_fixation(counts, labels)
            summary[name] = dict(
                accuracy=float((counts[:, -1].argmax(1) == labels).float().mean()),
                capped_mean_fixations=float(settled.float().mean()),
                accuracy_by_fixation=(counts.argmax(2) == labels[:, None])
                .float()
                .mean(0)
                .tolist(),
            )
    (output / "metrics.json").write_text(json.dumps(summary, indent=2))
    correct = activity[0][:, -1].argmax(1) == labels
    ambiguous = (activity[0].argmax(2) != labels[:, None]).sum(1)
    index = int(ambiguous.masked_fill(~correct, -1).argmax())
    raw, _ = load_data(
        a.dataset,
        1,
        a.images,
        root=a.data,
        seed=models[0].config.seed,
        full=not a.subset,
        raw=True,
    )[1]
    crops = extract_patches(
        raw[index : index + 1], models[0].centers, models[0].l4.cfg.patch_size
    )[0]
    q = len(crops)
    fig = plt.figure(figsize=(7.1, 3.8), layout="constrained")
    grid = fig.add_gridspec(2, 2 * (q + 1), height_ratios=[1, 2.4])
    for column, patch in enumerate([raw[index], *crops]):
        ax = fig.add_subplot(grid[0, column * 2 : (column + 1) * 2])
        ax.imshow(patch, cmap="gray", vmin=0, vmax=1)
        ax.set_title("Input" if column == 0 else f"{column}", fontsize=7)
        ax.axis("off")
    first = fig.add_subplot(grid[1, : (q + 1)])
    axes = [first, fig.add_subplot(grid[1, q + 1 :], sharey=first)]
    for ax, name, counts in zip(axes, names, evoked if a.input_evoked else activity):
        for cls in range(counts.shape[-1]):
            ax.plot(
                range(1, counts.shape[1] + 1),
                counts[index, :, cls],
                lw=1.6 if cls == labels[index] else 0.8,
                label=str(cls),
            )
        ax.set_title(name)
        ax.set_xlabel("Saccade")
        ax.set_xticks(range(1, counts.shape[1] + 1))
    axes[0].set_ylabel(
        "Cumulative input-evoked spikes"
        if a.input_evoked
        else "Cumulative decision spikes"
    )
    axes[1].legend(ncol=2, fontsize=6, frameon=False)
    fig.savefig(output / "decision_accumulation.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for name in names:
        values = summary[name]["accuracy_by_fixation"]
        ax.plot(
            range(1, len(values) + 1), [100 * x for x in values], marker="o", label=name
        )
    ax.set(xlabel="Saccade", ylabel="Accuracy (%)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "accuracy_by_fixation.pdf")
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
