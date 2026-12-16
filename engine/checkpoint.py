"""Atomic checkpoint and JSON writes.

Checkpoints contain full training state (platform RNG states, optimizer,
scheduler, scaler, EMA, history), so they are loaded with ``weights_only=False``.
Only load checkpoints you produced or otherwise trust.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch


def atomic_torch_save(state: dict[str, Any], path: str | Path) -> None:
    """Save a checkpoint via a temporary file and ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    torch.save(state, temp)
    os.replace(temp, target)


def load_torch_checkpoint(
    path: str | Path, map_location: str | torch.device = "cpu"
) -> dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {target}")
    return torch.load(target, map_location=map_location, weights_only=False)


def atomic_write_json(data: Any, path: str | Path) -> None:
    """Write UTF-8 JSON atomically so a killed process never truncates it."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    os.replace(temp, target)
