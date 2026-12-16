"""Seed helpers and full RNG state capture/restore."""

from __future__ import annotations

import os
import random
from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np
import torch


def seed_everything(
    seed: int,
    deterministic: bool = True,
    threads: int | None = None,
) -> None:
    """Seed Python, NumPy and PyTorch, and optionally enforce determinism."""
    seed = int(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if threads is not None and threads > 0:
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(threads)
        except RuntimeError:
            # Inter-op threads can only be configured once per process.
            pass

    torch.use_deterministic_algorithms(bool(deterministic))
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = bool(deterministic)
        torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False


def capture_rng_state() -> dict[str, Any]:
    """Return a picklable snapshot of all RNGs that affect training."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = [
            torch.cuda.get_rng_state(index).clone()
            for index in range(torch.cuda.device_count())
        ]
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore a snapshot produced by :func:`capture_rng_state`."""
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        cpu_state = state["torch_cpu"]
        if not isinstance(cpu_state, torch.Tensor):
            cpu_state = torch.tensor(cpu_state, dtype=torch.uint8)
        torch.set_rng_state(cpu_state.cpu().to(torch.uint8))
    if "torch_cuda" in state and torch.cuda.is_available():
        for index, cuda_state in enumerate(state["torch_cuda"]):
            if index >= torch.cuda.device_count():
                break
            if not isinstance(cuda_state, torch.Tensor):
                cuda_state = torch.tensor(cuda_state, dtype=torch.uint8)
            torch.cuda.set_rng_state(cuda_state.cpu().to(torch.uint8), device=index)


@contextmanager
def preserve_rng_state() -> Iterator[None]:
    """Run a block without changing Python/NumPy/PyTorch RNG state."""
    state = capture_rng_state()
    try:
        yield
    finally:
        restore_rng_state(state)
