"""Shared retinal preprocessing and dataset splits."""

from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from conex.helpers.filters import DoGFilter
from torch.utils.data import Dataset, random_split
from torchvision import transforms


class RetinalDoG:
    """Centre-ON DoG response mapped to a per-step spike probability."""

    def __init__(self):
        kernel = DoGFilter(
            size=17, sigma_1=8.0, sigma_2=2.0, zero_mean=True, one_sum=False
        )
        self.kernel = kernel.unsqueeze(0).unsqueeze(0)

    def __call__(self, x):
        x = x - x.min()
        maximum = x.max()
        if maximum > 0:
            x = x / maximum
        x = F.conv2d((5.0 * x).unsqueeze(0), self.kernel, padding=8).squeeze(0)
        x = x.clamp(min=0)
        scale = torch.quantile(x.flatten(), 0.99).clamp(min=1e-9)
        return (x / scale).clamp(0, 1).squeeze(0)


def build_transform(raw=False):
    steps = [
        transforms.Resize((80, 80)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
    ]
    steps.append(transforms.Lambda(lambda x: x.squeeze(0)) if raw else RetinalDoG())
    return transforms.Compose(steps)


def _find_caltech_category_dir(root: Path) -> Path | None:
    """Return the directory that contains Caltech category folders, if present."""
    candidates = [
        root / "101_ObjectCategories",
        root / "caltech101" / "101_ObjectCategories",
        root / "caltech-101" / "101_ObjectCategories",
        root / "caltech-101" / "caltech101" / "101_ObjectCategories",
    ]
    for candidate in candidates:
        if (candidate / "Motorbikes").exists() and (candidate / "Faces_easy").exists():
            return candidate
    return None


class CaltechBinaryDataset(Dataset):
    """The two Caltech categories, shuffled deterministically."""

    FACE_LABEL = 0
    MOTOR_LABEL = 1

    def __init__(
        self,
        root: str,
        transform: Callable | None = None,
        n_per_class: int | None = 200,
        seed: int = 42,
        download: bool = True,
    ):
        self.transform = transform
        rng = torch.Generator().manual_seed(seed)

        root_path = Path(root)
        category_dir = _find_caltech_category_dir(root_path)
        if category_dir is None and download:
            torchvision.datasets.Caltech101(root=str(root_path), download=True)
            category_dir = _find_caltech_category_dir(root_path)

        if category_dir is None:
            raise FileNotFoundError(
                "Caltech-101 category directory not found under "
                f"{root_path}. Expected 101_ObjectCategories with Faces_easy "
                "and Motorbikes, or pass download=True."
            )

        face_dir = category_dir / "Faces_easy"
        motor_dir = category_dir / "Motorbikes"

        face_files = sorted(face_dir.glob("*.jpg"))[:n_per_class]
        motor_files = sorted(motor_dir.glob("*.jpg"))[:n_per_class]
        if not face_files or not motor_files:
            raise FileNotFoundError(
                f"Caltech binary subset is empty under {category_dir}: "
                f"{len(face_files)} face images, {len(motor_files)} motorbike images."
            )

        self.samples: list[tuple[Path, int]] = [
            (f, self.FACE_LABEL) for f in face_files
        ] + [(f, self.MOTOR_LABEL) for f in motor_files]
        # Shuffle deterministically
        idx = torch.randperm(len(self.samples), generator=rng).tolist()
        self.samples = [self.samples[i] for i in idx]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        from PIL import Image

        path, label = self.samples[idx]
        with Image.open(path) as source:
            img = source.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def split_dataset(dataset, n_train, seed):
    return random_split(
        dataset,
        [n_train, len(dataset) - n_train],
        generator=torch.Generator().manual_seed(seed),
    )


def caltech_splits(root, seed=42, full=True, raw=False, download=True):
    dataset = CaltechBinaryDataset(
        str(root),
        transform=build_transform(raw),
        n_per_class=None if full else 200,
        seed=seed,
        download=download,
    )
    n_train = len(dataset) - 240 if full else int(0.8 * len(dataset))
    return split_dataset(dataset, n_train, seed)


def mnist_splits(root, seed=42, full=False, raw=False):
    transform = build_transform(raw)
    train = torchvision.datasets.MNIST(
        str(root), train=True, download=True, transform=transform
    )
    if full:
        return train, torchvision.datasets.MNIST(
            str(root), train=False, download=True, transform=transform
        )
    return split_dataset(train, int(0.8 * len(train)), seed)
