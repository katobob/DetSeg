"""Step-based linear warmup followed by cosine decay."""

from __future__ import annotations

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def warmup_cosine_factor(
    step: int,
    total_steps: int,
    warmup_steps: int,
    warmup_start_factor: float = 0.0,
    min_lr_factor: float = 0.0,
) -> float:
    """Learning-rate multiplier at optimizer step ``step``."""
    if total_steps <= 0:
        return float(min_lr_factor)
    if step < 0:
        step = 0
    warmup_steps = max(0, min(int(warmup_steps), total_steps))

    if warmup_steps > 0 and step < warmup_steps:
        progress = step / warmup_steps
        return float(warmup_start_factor + (1.0 - warmup_start_factor) * progress)

    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_factor + (1.0 - min_lr_factor) * cosine)


def build_warmup_cosine_scheduler(
    optimizer: Optimizer,
    total_steps: int,
    warmup_steps: int,
    warmup_start_factor: float = 0.0,
    min_lr_factor: float = 0.0,
) -> LambdaLR:
    """Build a per-optimizer-step ``LambdaLR`` with warmup and cosine decay."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    return LambdaLR(
        optimizer,
        lr_lambda=lambda step: warmup_cosine_factor(
            step,
            total_steps,
            warmup_steps,
            warmup_start_factor,
            min_lr_factor,
        ),
    )
