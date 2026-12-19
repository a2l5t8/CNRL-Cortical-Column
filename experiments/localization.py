"""Locate faces in uncropped Caltech-101 images using decision spike margins."""

import argparse
import csv
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.io import loadmat

from cortical_column import Column
from cortical_column.data.config import Config
from cortical_column.data.pipeline import build_transform, make_caltech_loaders
from experiments.decision_accumulation import traces


def candidate_windows(width, height):
    windows = []
    for fraction in (0.915548, 0.961289, 1.0):
        h = min(height, max(1, round(height * fraction)))
        w = min(width, max(1, round(h * 0.849780)))
        for y, x in product(
            np.linspace(0, height - h, 3), np.linspace(0, width - w, 13)
        ):
            left, top = round(x), round(y)
            windows.append((left, top, left + w, top + h))
    return list(dict.fromkeys(windows))


def iou(a, b):
    left, top, right, bottom = a
    x, y, z, w = b
    overlap = max(0, min(right, z) - max(left, x)) * max(
        0, min(bottom, w) - max(top, y)
    )
    union = (right - left) * (bottom - top) + (z - x) * (w - y) - overlap
    return overlap / union if union else 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--output", required=True)
    p.add_argument("--images", type=int)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--subset",
        action="store_true",
        help="Used a 200-image-per-class training subset",
    )
    a = p.parse_args()
    model = Column.load(a.checkpoint, a.device)
    if model.config.classes != 2:
        p.error("A Caltech checkpoint is required")
    root = Path(a.data) / "caltech"
    cfg = Config()
    cfg.paths.caltech_path = str(root)
    _, validation = make_caltech_loaders(
        cfg,
        seed=model.config.seed,
        n_per_class=200 if a.subset else None,
        download=False,
    )
    subset = validation.dataset
    # Match shared Faces_easy and Faces source photographs by filename.
    names = [
        subset.dataset.samples[i][0].stem
        for i in subset.indices
        if subset.dataset.samples[i][1] == 0
    ]
    category = subset.dataset.samples[0][0].parent.parent
    faces = category / "Faces"
    annotations = category.parent / "Annotations" / "Faces_2"
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    transform = build_transform(cfg)
    records = []
    with (output / "localization.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "image",
                "pred_left",
                "pred_top",
                "pred_right",
                "pred_bottom",
                "true_left",
                "true_top",
                "true_right",
                "true_bottom",
                "iou",
                "margin",
            ]
        )
        for name in names[: a.images]:
            source = faces / f"{name}.jpg"
            annotation = annotations / f"annotation_{name.split('_')[-1]}.mat"
            with Image.open(source) as image:
                original = image.convert("RGB")
            ymin, ymax, xmin, xmax = loadmat(annotation)["box_coord"].flatten()
            truth = (float(xmin), float(ymin), float(xmax), float(ymax))
            windows = candidate_windows(*original.size)
            inputs = torch.stack(
                [transform(original.crop(window)) for window in windows]
            )
            final = traces(model, inputs, a.batch_size)[:, -1]
            margin = final[:, 0] - final[:, 1]
            winner = int(margin.argmax())
            box = windows[winner]
            score = iou(box, truth)
            writer.writerow([name, *box, *truth, score, float(margin[winner])])
            stream.flush()
            records.append(score)
            if len(records) <= 6:
                fig, ax = plt.subplots(figsize=(3, 2.4))
                ax.imshow(original)
                for coords, color in ((truth, "#348a74"), (box, "#bc5038")):
                    left, top, right, bottom = coords
                    ax.add_patch(
                        Rectangle(
                            (left, top),
                            right - left,
                            bottom - top,
                            fill=False,
                            lw=1.5,
                            color=color,
                        )
                    )
                ax.set_axis_off()
                fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
                plt.close(fig)
    if not records:
        raise ValueError("No validation faces were found")
    print(
        f"Mean IoU {np.mean(records):.3f}; CorLoc@0.5 {np.mean(np.asarray(records) >= 0.5):.2%}; N={len(records)}"
    )


if __name__ == "__main__":
    main()
