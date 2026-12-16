"""Train a CIFAR-10 classifier using a YAML config.

Examples:
    python train.py --config configs/cifar.yaml
    python train.py --config configs/cifar.yaml --resume
    python train.py --config configs/cifar.yaml --resume runs/cifar10/checkpoints/last.pt
"""

from __future__ import annotations

import argparse

from engine.config import load_config
from engine.trainer import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="path to a YAML config")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        metavar="PATH",
        help=(
            "resume full training state; with no PATH, load " "<checkpoint.dir>/last.pt"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="optional override for config.output_dir (artifacts move with it)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    trainer = Trainer(config, resume=args.resume)
    trainer.fit()


if __name__ == "__main__":
    main()
