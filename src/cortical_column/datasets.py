"""Dataset preparation and model configurations."""

from pathlib import Path

import torch

from .data.config import Config as DataConfig
from .data.pipeline import build_transform, make_caltech_loaders, make_mnist_loaders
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
    cfg = DataConfig()
    cfg.paths.caltech_path = str(Path(root) / "caltech")
    cfg.paths.mnist_path = str(Path(root) / "mnist")
    if dataset == "caltech":
        loaders = make_caltech_loaders(
            cfg, seed=seed, n_per_class=None if full else 200
        )
        splits = [loader.dataset for loader in loaders]
    elif full:
        from torchvision.datasets import MNIST

        splits = [
            MNIST(
                cfg.paths.mnist_path,
                train=train,
                transform=build_transform(cfg),
                download=True,
            )
            for train in (True, False)
        ]
    else:
        splits = [loader.dataset for loader in make_mnist_loaders(cfg, seed=seed)]
    if raw:
        from torchvision import transforms

        transform = transforms.Compose(
            [
                transforms.Resize((80, 80)),
                transforms.Grayscale(num_output_channels=1),
                transforms.ToTensor(),
                transforms.Lambda(lambda x: x.squeeze(0)),
            ]
        )
        for split in splits:
            underlying = (
                split.dataset if isinstance(split, torch.utils.data.Subset) else split
            )
            underlying.transform = transform
    data = []
    for split, limit in zip(splits, (train_limit, val_limit)):
        count = min(limit or len(split), len(split))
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
        noise=0.003 if dataset == "caltech" else 0.01,
        race_temperature=0.01 if dataset == "caltech" else 0.0032476,
        context_settle_steps=0,
        seed=seed,
        sequence_gain=0.5,
        decision_steps=256,
        burst_race=True,
    )
    options.update(overrides)
    return Config(**options)
