"""Matched diagnostic runs with and without a training-like motor cue."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from cortical_column import Column
from cortical_column.datasets import dataset_config, load_data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["caltech", "mnist"], required=True)
    p.add_argument("--encoder", choices=["poisson", "retinal"], default="poisson")
    p.add_argument("--binding", choices=["natural", "clamped"], default="natural")
    p.add_argument("--train-limit", type=int, default=1200)
    p.add_argument("--val-limit", type=int, default=400)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    p.add_argument("--root", default="data")
    p.add_argument("--full", action="store_true")
    p.add_argument("--without-location", action="store_true")
    p.add_argument("--l4-rate", type=float)
    p.add_argument("--decision-rate", type=float)
    p.add_argument("--winners", type=int)
    p.add_argument("--spike-count", action="store_true")
    p.add_argument("--burst-race", action="store_true")
    p.add_argument("--sequence-gain", type=float, default=0.0)
    p.add_argument("--background", type=float, default=0.4)
    p.add_argument("--cue-free-training", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(42)
    data = load_data(a.dataset, a.train_limit, a.val_limit, root=a.root, full=a.full)
    c = dataset_config(
        a.dataset,
        device=a.device,
        encoder=a.encoder,
        binding_mode=a.binding,
        location_control="all-active" if a.without_location else "correct",
        background=a.background,
        train_inferred=a.cue_free_training,
        sequence_gain=a.sequence_gain,
        winners=5 if a.dataset == "caltech" else 48,
        learning_rate=0.003 if a.dataset == "caltech" else 0.064,
        l4_learning_rate=0.05 if a.dataset == "caltech" else 0.001,
        race_temperature=None if a.dataset == "caltech" else 0.0032476,
        decision_steps=64,
        burst_race=False,
    )
    if a.l4_rate is not None:
        c.l4_learning_rate = a.l4_rate
    if a.winners is not None:
        c.winners = a.winners
    if a.decision_rate is not None:
        c.learning_rate = a.decision_rate
    if a.spike_count:
        c.race_temperature = None
    if a.burst_race:
        c.burst_race = True
        c.decision_steps = 256
        c.race_temperature = c.race_temperature or 0.01
    m = Column(c).initialize()
    path = Path(a.out)
    path.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    rows = []
    for i in range(a.epochs):
        row = m.train(*data[0], batch_size=a.batch_size)[0]
        for cue in [True, False]:
            c.cue_free = not cue
            predictions = m.predict(data[1][0], batch_size=a.batch_size)
            row["cued_accuracy" if cue else "cue_free_accuracy"] = (
                (predictions == data[1][1]).float().mean().item()
            )
        row["seconds"] = time.monotonic() - start
        print(json.dumps(row), flush=True)
        rows.append(row)
        m.save(path / "model.pt")
        (path / "metrics.json").write_text(
            json.dumps(
                dict(
                    config=asdict(c),
                    n_train=len(data[0][1]),
                    n_validation=len(data[1][1]),
                    history=rows,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
