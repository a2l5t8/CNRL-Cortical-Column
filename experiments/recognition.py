"""Summarize repeated recognition runs with sample standard deviation."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import torch

from cortical_column.datasets import load_data
from cortical_column.model import SIMULATION_PROTOCOL
from experiments.sweep import run, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--grid", type=int, default=3)
    p.add_argument("--kernel", type=int, default=19)
    p.add_argument(
        "--train",
        action="store_true",
        help="Train independent models on full datasets before aggregation",
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        choices=("caltech", "mnist"),
        default=("caltech", "mnist"),
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data", default="data")
    p.add_argument("--train-limit", type=int)
    p.add_argument("--val-limit", type=int)
    a = p.parse_args()
    if a.train:
        root = Path(a.results)
        root.mkdir(parents=True, exist_ok=True)
        for dataset, seed in product(a.datasets, a.seeds):
            data = load_data(
                dataset, a.train_limit, a.val_limit, root=a.data, seed=seed, full=True
            )
            for mode in ("spiking_rf", "spiking_no_rf"):
                job = dict(
                    dataset=dataset,
                    mode=mode,
                    seed=seed,
                    grid=a.grid,
                    kernel=a.kernel,
                    train_limit=len(data[0][1]),
                    val_limit=len(data[1][1]),
                    epochs=a.epochs,
                    batch_size=a.batch_size,
                    device=a.device,
                    save_checkpoints=True,
                    protocol=SIMULATION_PROTOCOL,
                )
                name = f"{dataset}_{mode}_g{a.grid}_k{a.kernel}_s{seed}_{a.epochs}ep_{job['train_limit']}_{job['val_limit']}_{SIMULATION_PROTOCOL}.json"
                path = root / name
                if not path.exists():
                    print(f"Starting {name}", flush=True)
                    write_json(path, run(job, data, path))
    groups = {}
    for path in Path(a.results).rglob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        job = record.get("job", {})
        if (
            record.get("status") != "complete"
            or job.get("grid") != a.grid
            or job.get("kernel") != a.kernel
        ):
            continue
        key = (job["dataset"], job["mode"])
        seeds = groups.setdefault(key, {})
        seed = job["seed"]
        if seed in seeds:
            raise ValueError(f"Duplicate run for {key}, seed {seed}")
        seeds[seed] = 100 * record["accuracy"]
    if not groups:
        p.error("No matching completed runs")
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(a.output).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["dataset", "model", "n", "mean_accuracy_percent", "sample_sd_percent"]
        )
        for (dataset, model), seeds in sorted(groups.items()):
            values = list(seeds.values())
            writer.writerow(
                [
                    dataset,
                    model,
                    len(values),
                    mean(values),
                    stdev(values) if len(values) > 1 else "",
                ]
            )


if __name__ == "__main__":
    main()
