"""CIFAR-10 dataset and deterministic DataLoader helpers."""

from __future__ import annotations

import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def _resolve_data_dir(root: str | Path) -> Path:
    base = Path(root)
    if any(base.glob("data_batch_*")) or (base / "test_batch").is_file():
        return base
    nested = base / "cifar-10-batches-py"
    if nested.is_dir():
        return nested
    raise FileNotFoundError(
        f"CIFAR-10 batches not found under {base}. Expected data_batch_1..5 "
        "and test_batch (or a cifar-10-batches-py directory)."
    )


def _read_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as handle:
        entry = pickle.load(handle, encoding="bytes")
    data_key = b"data" if b"data" in entry else "data"
    label_key = b"labels" if b"labels" in entry else "labels"
    data = np.asarray(entry[data_key], dtype=np.uint8)
    if data.ndim != 2 or data.shape[1] != 3 * 32 * 32:
        raise ValueError(f"Unexpected CIFAR batch shape in {path}: {data.shape}")
    labels = np.asarray(entry[label_key], dtype=np.int64)
    if labels.shape[0] != data.shape[0]:
        raise ValueError(f"Image/label count mismatch in {path}")
    return data.reshape(-1, 3, 32, 32), labels


def _load_split(root: str | Path, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    data_dir = _resolve_data_dir(root)
    if train:
        files = sorted(data_dir.glob("data_batch_*"))
        if not files:
            raise FileNotFoundError(f"No data_batch_* files under {data_dir}")
    else:
        files = [data_dir / "test_batch"]
        if not files[0].is_file():
            raise FileNotFoundError(f"Missing test_batch under {data_dir}")

    images_parts = []
    labels_parts = []
    for file in files:
        images, labels = _read_batch(file)
        images_parts.append(images)
        labels_parts.append(labels)
    images = np.concatenate(images_parts, axis=0)
    labels = np.concatenate(labels_parts, axis=0)
    return torch.from_numpy(images), torch.from_numpy(labels)


class CIFAR10Dataset(Dataset):
    """CIFAR-10 loaded directly from the original pickle batches.

    Training augmentation (random zero-padded crop and horizontal flip) uses a
    private ``random.Random`` seeded from ``(seed, epoch, sample_index)``. It
    therefore does not depend on worker scheduling or the global RNG, which
    makes killed-and-resumed runs bit-for-bit reproducible.
    """

    def __init__(
        self,
        root: str | Path,
        train: bool,
        augment: bool = False,
        seed: int = 0,
    ) -> None:
        self.root = Path(root)
        self.train = bool(train)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.epoch = 0
        self.images, self.labels = _load_split(root, train)
        self.mean = torch.tensor(CIFAR10_MEAN, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(CIFAR10_STD, dtype=torch.float32).view(3, 1, 1)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        index = int(index)
        image = self.images[index].to(dtype=torch.float32).div_(255.0)

        if self.augment:
            # Derive an independent stream for this sample and epoch.
            sample_seed = (self.seed * 1_000_003 + self.epoch) * 1_000_003 + index
            rng = random.Random(sample_seed)
            padded = torch.nn.functional.pad(
                image, (4, 4, 4, 4), mode="constant", value=0.0
            )
            top = rng.randint(0, 8)
            left = rng.randint(0, 8)
            image = padded[:, top : top + 32, left : left + 32]
            if rng.random() < 0.5:
                image = torch.flip(image, dims=[2])

        image = (image - self.mean) / self.std
        return image, int(self.labels[index])


class IndexListSampler(Sampler[int]):
    """Yield a precomputed list of indices in exactly that order."""

    def __init__(self, indices: list[int]) -> None:
        self.indices = indices

    def __iter__(self):
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


def epoch_indices(n: int, seed: int, epoch: int) -> list[int]:
    """Deterministic shuffle for one epoch, independent of global RNG."""
    generator = torch.Generator()
    generator.manual_seed(int(seed) + int(epoch))
    return torch.randperm(int(n), generator=generator).tolist()


def _worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loader(
    dataset: Dataset,
    indices: list[int],
    batch_size: int,
    num_workers: int,
    seed: int,
    pin_memory: bool | None = None,
) -> DataLoader:
    """Build a deterministic loader over ``indices``.

    The explicit generator controls only worker base seeds; the main-process
    torch RNG is not advanced by iterating this loader.
    """
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        sampler=IndexListSampler(list(indices)),
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        drop_last=False,
        persistent_workers=False,
        worker_init_fn=_worker_init_fn,
        generator=generator,
    )


def describe_split(root: str | Path, train: bool) -> dict[str, Any]:
    """Small diagnostic helper for CLI summaries."""
    data_dir = _resolve_data_dir(root)
    images, labels = _load_split(data_dir, train)
    return {
        "path": str(data_dir),
        "samples": int(images.shape[0]),
        "shape": tuple(int(v) for v in images.shape[1:]),
        "classes": int(labels.max().item()) + 1 if labels.numel() else 0,
    }
