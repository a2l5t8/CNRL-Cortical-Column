"""Train a cortical column and retain reproducible checkpoints and kernel snapshots."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from cortical_column import Column
from cortical_column.datasets import dataset_config, load_data
from cortical_column.model import SIMULATION_PROTOCOL


def fit_column(
    config,
    data,
    epochs,
    batch_size,
    output,
    stages=("l4", "bindings", "decision"),
    diagnostic_cue=False,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    model = Column(config).initialize().plasticity(stages)
    snapshots = [model.l4.kernels]
    started = time.monotonic()

    def save_epoch(column, row):
        snapshots.append(column.l4.kernels)
        temp = output / "model.tmp"
        column.save(temp)
        temp.replace(output / "model.pt")
        torch.save(torch.stack(snapshots), output / "kernels.pt")
        report = dict(
            config=asdict(config),
            simulation_protocol=SIMULATION_PROTOCOL,
            n_train=len(data[0][1]),
            n_validation=len(data[1][1]),
            history=column.history,
            seconds=time.monotonic() - started,
        )
        (output / "metrics.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(row), flush=True)

    model.train(
        *data[0],
        epochs=epochs,
        batch_size=batch_size,
        validation_data=data[1],
        diagnostic_cue=diagnostic_cue,
        callback=save_epoch,
    )
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("caltech", "mnist"), required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--output", required=True)
    p.add_argument(
        "--full", action="store_true", help="Full Caltech or official MNIST test split"
    )
    p.add_argument("--train-limit", type=int)
    p.add_argument("--val-limit", type=int)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grid", type=int, default=3)
    p.add_argument("--kernel", type=int, default=19)
    p.add_argument("--maps", type=int)
    p.add_argument("--pool", type=int, default=5)
    p.add_argument("--winners", type=int)
    p.add_argument("--without-location", action="store_true")
    p.add_argument("--sequence-gain", type=float)
    p.add_argument(
        "--verify",
        action="store_true",
        help="Also score a training-like motor cue before cue-free validation.",
    )
    p.add_argument(
        "--train-inferred",
        action="store_true",
        help="Train the readout from inferred sites; binding retains both training cues.",
    )
    p.add_argument("--decision-rate", type=float)
    p.add_argument("--l4-rate", type=float)
    p.add_argument(
        "--stages",
        nargs="+",
        choices=("l4", "bindings", "decision"),
        default=("l4", "bindings", "decision"),
    )
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    options = dict(
        device=a.device,
        grid=a.grid,
        location_control="all-active" if a.without_location else "correct",
        train_inferred=a.train_inferred,
    )
    if a.sequence_gain is not None:
        options["sequence_gain"] = a.sequence_gain
    if a.winners is not None:
        options["winners"] = a.winners
    if a.decision_rate is not None:
        options["learning_rate"] = a.decision_rate
    if a.l4_rate is not None:
        options["l4_learning_rate"] = a.l4_rate
    config = dataset_config(a.dataset, a.seed, a.maps, a.pool, a.kernel, **options)
    limits = (
        (None, None)
        if a.full
        else ((6000, 1000) if a.dataset == "mnist" else (320, 80))
    )
    data = load_data(
        a.dataset,
        a.train_limit or limits[0],
        a.val_limit or limits[1],
        root=a.data,
        seed=a.seed,
        full=a.full,
    )
    fit_column(config, data, a.epochs, a.batch_size, a.output, a.stages, a.verify)


if __name__ == "__main__":
    main()
