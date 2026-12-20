"""Measure reciprocal feature/location priming on individual held-out glimpses."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from cortical_column import Column
from cortical_column.datasets import load_data
from cortical_column.layers.L4 import extract_patches


@torch.no_grad()
def response(model, patches, *, probe=0.4, steps=12, dark=False, silence=False):
    """Probe one fixation with both external cues and recurrence disabled."""
    weights = model.l56.apical.weights
    if silence:
        model.l56.apical.weights = torch.zeros_like(weights)
    try:
        ticks = model.trial.start_probe(
            patches.to(model.net.device), probe=probe, steps=steps, dark=dark
        )
        model.net.simulate_iterations(ticks, measure_block_time=False)
        return model.trial.probe_spikes, model.trial.probe_current
    finally:
        model.l56.apical.weights = weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", choices=("caltech", "mnist"), required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--output", required=True)
    p.add_argument("--images", type=int, default=240)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--subset", action="store_true")
    p.add_argument("--metric", choices=("current", "spikes"), default="current")
    p.add_argument("--probe", type=float, default=0.4)
    a = p.parse_args()
    if not 0 <= a.probe < 0.5:
        p.error("Probe must remain subthreshold")
    model = Column.load(a.checkpoint, a.device)
    images, labels = load_data(
        a.dataset, 1, a.images, root=a.data, seed=model.config.seed, full=not a.subset
    )[1]
    result = []
    controls = []
    for batch in images.split(a.batch_size):
        patches = extract_patches(batch, model.centers, model.l4.patch_size)
        generator = model.l4.encoder_generator
        first_seed = generator.get_state()
        records = [response(model, patch, probe=a.probe) for patch in patches.unbind(1)]
        result.append(
            tuple(torch.stack([record[i] for record in records], 1) for i in range(2))
        )
        # Every control uses the same Poisson realization as the first fixation.
        continuation = generator.get_state()
        control_counts = []
        for options in (
            {"probe": 0.0},
            {"probe": a.probe, "dark": True},
            {"probe": a.probe, "silence": True},
        ):
            generator.set_state(first_seed)
            control_counts.append(
                int(response(model, patches[:, 0], **options)[0].sum())
            )
        generator.set_state(continuation)
        controls.append(control_counts)
    spikes = torch.cat([x[0] for x in result])
    current = torch.cat([x[1] for x in result])
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(labels=labels, spikes=spikes, current=current, images=images),
        output / "priming.pt",
    )
    locations = model.l56.object_locations
    g, c = model.config.grid, model.config.classes
    targets = labels[:, None] * model.l56.frame_size + torch.tensor(locations)
    summary = {"protocol": {"uniform_pulses": 1, "maximum_probe": a.probe}}
    for name, response_values in (("current", current), ("spikes", spikes)):
        values = response_values.flatten(2)
        maximum = values.amax(2, keepdim=True)
        ties = (values == maximum).sum(2)
        correct = values.gather(2, targets.unsqueeze(-1)).squeeze(
            -1
        ) == maximum.squeeze(-1)
        summary[name] = dict(
            tie_aware_accuracy=float((correct.float() / ties).mean()),
            unique_correct=float((correct & (ties == 1)).float().mean()),
        )
    summary["controls"] = dict(
        zip(("no_probe", "blank", "silenced"), map(sum, zip(*controls)))
    )
    (output / "metrics.json").write_text(json.dumps(summary, indent=2))
    raw, _ = load_data(
        a.dataset,
        1,
        a.images,
        root=a.data,
        seed=model.config.seed,
        full=not a.subset,
        raw=True,
    )[1]
    crops = extract_patches(raw, model.centers, model.l4.patch_size)
    values = current if a.metric == "current" else spikes
    color_label = (
        "Mean apical current" if a.metric == "current" else "Mean evoked spikes"
    )
    for label in range(c):
        mask = labels == label
        if not mask.any():
            continue
        means = values[mask].mean(0)[:, :, locations]
        sample = crops[mask][0]
        fig, axes = plt.subplots(
            c + 1, g * g, figsize=(1.05 * g * g, 1.05 * (c + 1)), squeeze=False
        )
        for q in range(g * g):
            axes[0, q].imshow(sample[q], cmap="gray", vmin=0, vmax=1)
            axes[0, q].set_title(f"Saccade {q + 1}", fontsize=7)
            axes[0, q].axis("off")
        for j in range(c):
            for q in range(g * g):
                artist = axes[j + 1, q].imshow(
                    means[q, j].reshape(g, g),
                    cmap="Blues",
                    vmin=0,
                    vmax=max(float(means.max()), 1e-8),
                )
                axes[j + 1, q].set_xticks([])
                axes[j + 1, q].set_yticks([])
                if q == 0:
                    axes[j + 1, q].set_ylabel(str(j), rotation=0)
        fig.colorbar(artist, ax=axes[1:], label=color_label, shrink=0.6)
        fig.savefig(output / f"class_{label}_priming.pdf", bbox_inches="tight")
        plt.close(fig)
    if c == 10:
        flattened = current.flatten(2)
        actual = flattened.gather(2, targets.unsqueeze(-1)).squeeze(-1)
        competitor = flattened.scatter(2, targets.unsqueeze(-1), -torch.inf).amax(2)
        margins = actual - competitor
        selective = int(margins.flatten().argmax())
        frame_scores = current.amax(3)
        labels_in_frame = labels[:, None, None].expand(-1, frame_scores.shape[1], 1)
        other_frame = frame_scores.scatter(2, labels_in_frame, -torch.inf).amax(2)
        valid = (actual >= actual.quantile(0.60)) & (other_frame > 0) & (actual > 0)
        ambiguity = (actual - other_frame).abs() / actual.clamp_min(1e-8)
        ambiguous = int(ambiguity.masked_fill(~valid, torch.inf).flatten().argmin())
        fig, axes = plt.subplots(2, c + 1, figsize=(8, 1.8), squeeze=False)
        for row, index in enumerate((selective, ambiguous)):
            image, q = divmod(index, g * g)
            axes[row, 0].imshow(crops[image, q], cmap="gray", vmin=0, vmax=1)
            axes[row, 0].set_ylabel(
                f"Digit {int(labels[image])}\nSite {q + 1}", fontsize=7
            )
            vmax = max(float(values[image, q].max()), 1e-8)
            for cls in range(c):
                artist = axes[row, cls + 1].imshow(
                    values[image, q, cls, locations].reshape(g, g),
                    cmap="Blues",
                    vmin=0,
                    vmax=vmax,
                )
                if row == 0:
                    axes[row, cls + 1].set_title(str(cls), fontsize=8)
            for ax in axes[row]:
                ax.set_xticks([])
                ax.set_yticks([])
        fig.savefig(output / "mnist_example_priming.pdf", bbox_inches="tight")
        plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
