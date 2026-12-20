"""Grid/kernel sweep for two spiking modes and two CNN baselines."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from itertools import product
from pathlib import Path

import torch

from cortical_column import Column
from cortical_column.baseline import PatchCNN, fit
from cortical_column.datasets import dataset_config, load_data
from cortical_column.layers.L4 import extract_patches, fixation_geometry
from cortical_column.model import SIMULATION_PROTOCOL

MODES = ("spiking_rf", "spiking_no_rf", "cnn_location", "cnn_no_location")


def partition(jobs, shards):
    """Half the configurations go to shard one when four machines are used."""
    weights = [3, 1, 1, 1] if shards == 4 else [1] * shards
    boundaries = [
        round(len(jobs) * sum(weights[:i]) / sum(weights)) for i in range(shards + 1)
    ]
    quotas = [b - a for a, b in zip(boundaries, boundaries[1:])]
    assigned = [[] for _ in quotas]
    loads = [0] * shards

    def cost(job):
        return (
            job["grid"] ** 2
            * job["train_limit"]
            * (20 if job["mode"].startswith("spiking") else 1)
        )

    for job in sorted(jobs, key=cost, reverse=True):
        target = min(
            (i for i in range(shards) if len(assigned[i]) < quotas[i]),
            key=lambda i: (loads[i] + cost(job)) / weights[i],
        )
        assigned[target].append(job)
        loads[target] += cost(job)
    return assigned


def write_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2))
    temporary.replace(path)


def run(job, data, output):
    torch.manual_seed(job["seed"])
    if job["mode"].startswith("spiking"):
        config = dataset_config(
            job["dataset"],
            job["seed"],
            kernel=job["kernel"],
            grid=job["grid"],
            device=job["device"],
            location_control="correct" if job["mode"] == "spiking_rf" else "all-active",
        )
        model = Column(config)
        history = model.train(
            *data[0],
            epochs=job["epochs"],
            batch_size=job["batch_size"],
            validation_data=data[1],
            callback=lambda m, row: print(json.dumps(row), flush=True),
        )
        if job["save_checkpoints"]:
            model.save(output.with_suffix(".pt"))
        configuration = asdict(config)
    else:
        crop, centers = fixation_geometry(job["grid"])
        model = PatchCNN(
            job["grid"],
            10 if job["dataset"] == "mnist" else 2,
            position=job["mode"] == "cnn_location",
            kernel_size=job["kernel"],
        ).to(job["device"])
        model, history = fit(
            model,
            *data[0],
            *data[1],
            epochs=job["epochs"],
            batch_size=job["cnn_batch_size"],
            seed=job["seed"],
            prepare=lambda batch: extract_patches(batch, centers, crop),
        )
        if job["save_checkpoints"]:
            torch.save(model.state_dict(), output.with_suffix(".pt"))
        configuration = None
    return dict(
        job=job,
        config=configuration,
        status="complete",
        history=history,
        accuracy=history[-1]["validation_accuracy"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--datasets",
        nargs="+",
        choices=("caltech", "mnist"),
        default=["caltech", "mnist"],
    )
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--grids", nargs="+", type=int, default=[1, 3, 5, 7, 9])
    p.add_argument("--kernels", nargs="+", type=int, default=[7, 11, 15, 19, 23])
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=1)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--cnn-batch-size", type=int, default=128)
    p.add_argument("--train-limit", type=int)
    p.add_argument("--val-limit", type=int)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--data", default="data")
    p.add_argument("--output", default="results/sweep")
    p.add_argument("--save-checkpoints", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not 1 <= a.shard <= a.shards:
        p.error("shard must be between 1 and shards")
    torch.set_num_threads(a.threads)
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    jobs = []
    skipped = []
    for ds, mode, grid, kernel, seed in product(
        a.datasets, a.modes, a.grids, a.kernels, a.seeds
    ):
        crop, _ = fixation_geometry(grid)
        job = dict(
            dataset=ds,
            mode=mode,
            grid=grid,
            kernel=kernel,
            seed=seed,
            epochs=a.epochs,
            train_limit=a.train_limit or (6000 if ds == "mnist" else 993),
            val_limit=a.val_limit or (1000 if ds == "mnist" else 240),
            batch_size=a.batch_size,
            cnn_batch_size=a.cnn_batch_size,
            device=a.device,
            save_checkpoints=a.save_checkpoints,
            protocol=SIMULATION_PROTOCOL,
        )
        (jobs if kernel <= crop else skipped).append(job)
    print(f"{len(jobs)} valid configurations, {len(skipped)} oversized kernels")
    for job in partition(jobs, a.shards)[a.shard - 1]:
        identifier = sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:12]
        path = (
            output
            / f"{job['dataset']}_{job['mode']}_g{job['grid']}_k{job['kernel']}_s{job['seed']}_{identifier}.json"
        )
        if path.exists() or a.dry_run:
            print(f"{'Completed' if path.exists() else 'Planned'}: {path.name}")
            continue
        print(f"Starting: {path.name}", flush=True)
        data = load_data(
            job["dataset"],
            job["train_limit"],
            job["val_limit"],
            root=a.data,
            seed=job["seed"],
            full=job["dataset"] == "caltech",
        )
        record = run(job, data, path)
        write_json(path, record)
        print(f"Saved: {path.name} | accuracy={record['accuracy']:.2%}", flush=True)


if __name__ == "__main__":
    main()
