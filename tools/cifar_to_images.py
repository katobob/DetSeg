"""Export CIFAR-10 pickle batches as local PNG/JPEG images.

The default output is ImageFolder-friendly::

    data/cifar10_images/
      labels.csv
      train/
        00_airplane/
          <index>.png
          ...
        01_automobile/
          ...
      test/
        ...

Example:
    python tools/cifar_to_images.py \
        --root data/cifar-10 \
        --out data/cifar10_images

    # larger preview images, test split only
    python tools/cifar_to_images.py --out data/cifar10_preview --splits test --scale 4
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image

CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
IMAGE_SHAPE = (3, 32, 32)
VALID_SPLITS = ("train", "test")


def find_cifar10_dir(root: str | Path) -> Path:
    """Locate the directory containing CIFAR-10's pickle batches."""
    base = Path(root)
    if any(base.glob("data_batch_*")) or (base / "test_batch").is_file():
        return base
    nested = base / "cifar-10-batches-py"
    if nested.is_dir():
        return nested
    raise FileNotFoundError(
        f"CIFAR-10 batches not found under {base}. Expected data_batch_1..5 "
        "and test_batch, or a cifar-10-batches-py subdirectory."
    )


def _entry_value(entry: dict[Any, Any], key: bytes) -> Any:
    if key in entry:
        return entry[key]
    text_key = key.decode("ascii")
    if text_key in entry:
        return entry[text_key]
    raise KeyError(f"CIFAR batch is missing {key!r}")


def _read_batch(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    with open(path, "rb") as handle:
        entry = pickle.load(handle, encoding="bytes")

    data = np.asarray(_entry_value(entry, b"data"), dtype=np.uint8)
    if data.ndim != 2 or data.shape[1] != 3 * 32 * 32:
        raise ValueError(f"Unexpected CIFAR data shape in {path}: {data.shape}")
    images = data.reshape(-1, *IMAGE_SHAPE)
    labels = np.asarray(_entry_value(entry, b"labels"), dtype=np.int64)
    if labels.shape != (images.shape[0],):
        raise ValueError(f"Image/label count mismatch in {path}")

    raw_names = _entry_value(entry, b"filenames")
    filenames = []
    for name in raw_names:
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="replace")
        filenames.append(str(name))
    if len(filenames) != images.shape[0]:
        raise ValueError(f"Image/filename count mismatch in {path}")
    return images, labels, filenames


def load_split(
    root: str | Path, split: str
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load one split into ``(N, 3, 32, 32) uint8 images, labels, filenames``."""
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
    data_dir = find_cifar10_dir(root)
    if split == "train":
        files = sorted(data_dir.glob("data_batch_*"))
        if not files:
            raise FileNotFoundError(f"No data_batch_* files under {data_dir}")
    else:
        file = data_dir / "test_batch"
        if not file.is_file():
            raise FileNotFoundError(f"Missing test_batch under {data_dir}")
        files = [file]

    image_parts = []
    label_parts = []
    filename_parts: list[str] = []
    for file in files:
        images, labels, filenames = _read_batch(file)
        image_parts.append(images)
        label_parts.append(labels)
        filename_parts.extend(filenames)
    return (
        np.concatenate(image_parts, axis=0),
        np.concatenate(label_parts, axis=0),
        filename_parts,
    )


def _normalize_splits(splits: Iterable[str] | None) -> tuple[str, ...]:
    if splits is None:
        return VALID_SPLITS
    normalized = []
    for split in splits:
        if split not in VALID_SPLITS:
            raise ValueError(f"Unknown split {split!r}; choose from {VALID_SPLITS}")
        if split not in normalized:
            normalized.append(split)
    if not normalized:
        raise ValueError("At least one split is required")
    return tuple(normalized)


def _normalize_format(image_format: str) -> tuple[str, str]:
    fmt = image_format.lower()
    if fmt == "jpeg":
        fmt = "jpg"
    if fmt not in {"png", "jpg"}:
        raise ValueError("image_format must be 'png' or 'jpg'")
    return fmt, "jpg" if fmt == "jpg" else "png"


def export_cifar10_images(
    root: str | Path,
    out_dir: str | Path,
    splits: Iterable[str] | None = None,
    image_format: str = "png",
    scale: int = 1,
    limit: int | None = None,
    jpeg_quality: int = 95,
    write_labels: bool = True,
) -> dict[str, int]:
    """Export CIFAR-10 images and return the number of images per split.

    By default all training and test images are written as 32x32 PNG files
    under ``out_dir/<split>/<label_id>_<class_name>/<index>.png``. The image
    directory layout is directly usable with ``torchvision.datasets.ImageFolder``.
    """
    if not isinstance(image_format, str):
        raise TypeError("image_format must be a string")
    fmt, extension = _normalize_format(image_format)
    scale = int(scale)
    if scale < 1:
        raise ValueError("scale must be >= 1")
    if limit is not None:
        limit = int(limit)
        if limit <= 0:
            raise ValueError("limit must be positive")
    if not 1 <= int(jpeg_quality) <= 100:
        raise ValueError("jpeg_quality must be in [1, 100]")
    selected_splits = _normalize_splits(splits)

    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    csv_rows: list[dict[str, Any]] = []
    stride = 5000

    for split in selected_splits:
        images, labels, filenames = load_split(root, split)
        split_count = len(images) if limit is None else min(limit, len(images))
        split_dir = output / split
        split_dir.mkdir(parents=True, exist_ok=True)
        class_dirs: dict[int, Path] = {}

        for index in range(split_count):
            label = int(labels[index])
            if label < 0 or label >= len(CIFAR10_CLASSES):
                raise ValueError(f"Invalid CIFAR-10 label {label} at {split}[{index}]")
            class_dir = class_dirs.get(label)
            if class_dir is None:
                class_dir = split_dir / f"{label:02d}_{CIFAR10_CLASSES[label]}"
                class_dir.mkdir(parents=True, exist_ok=True)
                class_dirs[label] = class_dir

            image_path = class_dir / f"{index:05d}.{extension}"
            array = np.transpose(images[index], (1, 2, 0))
            image = Image.fromarray(array)
            if scale > 1:
                image = image.resize(
                    (32 * scale, 32 * scale),
                    resample=Image.Resampling.NEAREST,
                )

            save_kwargs: dict[str, Any] = {}
            if fmt == "jpg":
                save_kwargs["quality"] = int(jpeg_quality)
            image.save(
                image_path,
                format="JPEG" if fmt == "jpg" else "PNG",
                **save_kwargs,
            )

            if write_labels:
                csv_rows.append(
                    {
                        "split": split,
                        "index": index,
                        "label": label,
                        "class_name": CIFAR10_CLASSES[label],
                        "path": image_path.relative_to(output).as_posix(),
                        "original_filename": filenames[index],
                    }
                )

            if (index + 1) % stride == 0:
                print(
                    f"[{split}] exported {index + 1}/{split_count} images",
                    flush=True,
                )

        counts[split] = split_count
        print(
            f"[{split}] {split_count} images -> {split_dir}",
            flush=True,
        )

    if write_labels:
        labels_path = output / "labels.csv"
        temp_path = labels_path.with_name(labels_path.name + ".tmp")
        fieldnames = [
            "split",
            "index",
            "label",
            "class_name",
            "path",
            "original_filename",
        ]
        with open(temp_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
        os.replace(temp_path, labels_path)
        print(f"labels -> {labels_path}", flush=True)

    return counts


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default="data/cifar-10",
        help="CIFAR-10 directory (default: data/cifar-10)",
    )
    parser.add_argument(
        "--out",
        default="data/cifar10_images",
        help="output directory (default: data/cifar10_images)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=VALID_SPLITS,
        default=list(VALID_SPLITS),
        help="splits to export (default: train test)",
    )
    parser.add_argument(
        "--format",
        dest="image_format",
        choices=["png", "jpg", "jpeg"],
        default="png",
        help="image format (default: png)",
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=1,
        help="nearest-neighbor upscale factor (default: 1, keep 32x32)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="maximum images per split, useful for a quick preview",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality when --format jpg (default: 95)",
    )
    parser.add_argument(
        "--no-labels",
        action="store_true",
        help="do not write labels.csv",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        counts = export_cifar10_images(
            root=args.root,
            out_dir=args.out,
            splits=args.splits,
            image_format=args.image_format,
            scale=args.scale,
            limit=args.limit,
            jpeg_quality=args.jpeg_quality,
            write_labels=not args.no_labels,
        )
    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        "done: "
        + ", ".join(f"{split}={count}" for split, count in counts.items())
        + f" images in {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
