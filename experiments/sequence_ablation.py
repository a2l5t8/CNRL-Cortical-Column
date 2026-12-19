"""Evaluate a trained model with and without its learned sequence context."""

import argparse
import json
from pathlib import Path

import torch

from cortical_column import Column
from cortical_column.datasets import load_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", choices=("mnist", "caltech"), required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", required=True)
    parser.add_argument("--images", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--subset", action="store_true")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    model = Column.load(args.checkpoint, args.device)
    images, labels = load_data(
        args.dataset,
        1,
        args.images,
        root=args.data,
        seed=model.config.seed,
        full=not args.subset,
    )[1]
    result = {}
    original = model.net.sequence_gain
    # Matched retinal spike trains for all conditions.
    for name, gain in (("learned_sequence", original), ("sensory_priming_only", 0.0)):
        model.net.sequence_gain = gain
        model.config.cue_free = True
        predictions = model.predict(images, batch_size=args.batch_size, seed=12345)
        result[name] = {
            "correct": int((predictions == labels).sum()),
            "n": len(labels),
            "accuracy": float((predictions == labels).float().mean()),
        }
    result["seed"] = 12345
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
