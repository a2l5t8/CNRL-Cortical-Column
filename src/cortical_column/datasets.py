"""Dataset preparation and model configurations."""

from pathlib import Path

import torch

from .data.pipeline import caltech_splits, mnist_splits
from .model import Config


def load_data(
    dataset,
    train_limit=None,
    val_limit=None,
    *,
    root="data",
    seed=42,
    full=False,
    raw=False,
):
    if dataset == "caltech":
        splits = caltech_splits(Path(root) / "caltech", seed, full, raw)
    elif dataset == "mnist":
        splits = mnist_splits(Path(root) / "mnist", seed, full, raw)
    else:
        raise ValueError(f"Unknown dataset {dataset!r}")
    data = []
    for split, limit in zip(splits, (train_limit, val_limit)):
        count = len(split) if limit is None else min(limit, len(split))
        if count < 1:
            raise ValueError("Dataset splits require at least one sample")
        images, labels = zip(*(split[i] for i in range(count)))
        data.append((torch.stack(images), torch.tensor(labels)))
    return data


def dataset_config(dataset, seed=42, maps=None, pool=5, kernel=19, **overrides):
    map_count = maps or (25 if dataset == "caltech" else 100)
    options = dict(
        classes=2 if dataset == "caltech" else 10,
        maps=map_count,
        pool=pool,
        kernel_size=kernel,
        winners=min(12 if dataset == "caltech" else 48, map_count * pool**2),
        winners_per_site=None if dataset == "caltech" else min(4, map_count),
        sensory_steps=32 if dataset == "caltech" else 48,
        learning_rate=0.025 if dataset == "caltech" else 0.064,
        l4_learning_rate=0.015 if dataset == "caltech" else 0.001,
        race_temperature=0.01 if dataset == "caltech" else 0.0032476,
        seed=seed,
        sequence_gain=0.5,
        decision_steps=256,
    )
    options.update(overrides)
    return Config(**options)
