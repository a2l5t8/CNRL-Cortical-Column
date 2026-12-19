"""Measure reciprocal feature/location priming on individual held-out glimpses."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from cortical_column import Column
from cortical_column.datasets import load_data
from cortical_column.layers.L4 import extract_patches
from cortical_column.simulation import activate, set_batch, simulate


@torch.no_grad()
def response(
    model, drives, *, probe=0.4, steps=12, pulses=1, dark=False, silence=False
):
    """No class, motor, onset or scan-history cue is presented."""
    steps = max(steps, 2 * pulses + 4)
    net = model.net
    activate(net, model._context_objects)
    set_batch(net, len(drives), model._context_objects)
    net.binding = net.capture_context = net.infer_location = False
    net.learn_sequence = False
    net.slot = 0
    net.drive = None if dark else drives.flatten()
    model.l4.pool.held_current = drives[:, None] / 25
    model.l56.cue.external = model.l56.motor.external = None
    target = model.l56.neurons
    target.uniform_probe = 0.0
    old_weights = model.l56.apical.weights
    if silence:
        model.l56.apical.weights = torch.zeros_like(old_weights)
    try:
        counts = torch.zeros(
            len(drives), model.config.classes, model.l56.frame_size, device=net.device
        )
        currents = torch.zeros_like(counts)
        pulse_times = {
            steps - 1 - 2 * i: probe * (1 - 0.5 * i / max(1, pulses - 1))
            for i in range(pulses)
        }
        for t in range(steps):
            target.uniform_probe = pulse_times.get(t, 0.0)
            simulate(net)
            counts += target.spikes.reshape_as(counts)
            currents += target.I_apical.reshape_as(counts)
        return counts.cpu(), (currents / steps).cpu()
    finally:
        model.l56.apical.weights = old_weights
        target.uniform_probe = 0.0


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
    p.add_argument("--pulses", type=int, default=1)
    p.add_argument("--probe", type=float, default=0.4)
    a = p.parse_args()
    if a.pulses < 1 or not 0 <= a.probe < 0.5:
        p.error("Probe must remain subthreshold and pulse count must be positive")
    model = Column.load(a.checkpoint, a.device)
    images, labels = load_data(
        a.dataset, 1, a.images, root=a.data, seed=model.config.seed, full=not a.subset
    )[1]
    result = []
    controls = []
    for batch in images.split(a.batch_size):
        drives = (25 * model.l4.drive(batch, model.centers)).round()
        records = [
            response(model, drives[:, q], probe=a.probe, pulses=a.pulses)
            for q in range(drives.shape[1])
        ]
        result.append(
            tuple(torch.stack([record[i] for record in records], 1) for i in range(2))
        )
        sample = drives[:, 0]
        controls.append(
            [
                int(response(model, sample, probe=0, pulses=a.pulses)[0].sum()),
                int(
                    response(model, sample, probe=a.probe, pulses=a.pulses, dark=True)[
                        0
                    ].sum()
                ),
                int(
                    response(
                        model, sample, probe=a.probe, pulses=a.pulses, silence=True
                    )[0].sum()
                ),
            ]
        )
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
    summary = {"protocol": {"uniform_pulses": a.pulses, "maximum_probe": a.probe}}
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
    crops = extract_patches(raw, model.centers, model.l4.cfg.patch_size)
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
