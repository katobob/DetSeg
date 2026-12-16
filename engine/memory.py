"""A deliberately simple VRAM heuristic, not a CUDA allocator measurement."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VramEstimate:
    batch_size: int
    resolution: int
    model_coeff: float
    amp: bool
    amp_factor: float
    estimated_bytes: float
    estimated_gib: float


def estimate_vram(
    batch_size: int,
    resolution: int,
    model_coeff: float,
    amp: bool = False,
    amp_factor: float = 0.6,
) -> VramEstimate:
    """Estimate activation-dominated VRAM with ``batch * resolution^2 * coeff``.

    Args:
        batch_size: Training batch size.
        resolution: Square input resolution (height == width).
        model_coeff: Heuristic bytes per sample per pixel for FP32 training.
        amp: Whether mixed precision is active.
        amp_factor: Multiplier applied to ``model_coeff`` when AMP is active.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if resolution <= 0:
        raise ValueError("resolution must be positive")
    if model_coeff <= 0:
        raise ValueError("model_coeff must be positive")
    if not 0.0 < amp_factor <= 1.0:
        raise ValueError("amp_factor must be in (0, 1]")

    effective_coeff = model_coeff * (amp_factor if amp else 1.0)
    estimated_bytes = float(batch_size) * float(resolution**2) * effective_coeff
    return VramEstimate(
        batch_size=int(batch_size),
        resolution=int(resolution),
        model_coeff=float(model_coeff),
        amp=bool(amp),
        amp_factor=float(amp_factor),
        estimated_bytes=estimated_bytes,
        estimated_gib=estimated_bytes / float(1024**3),
    )


def estimate_vram_gib(
    batch_size: int,
    resolution: int,
    model_coeff: float,
    amp: bool = False,
    amp_factor: float = 0.6,
) -> float:
    """Convenience wrapper returning only :class:`VramEstimate.estimated_gib`."""
    return estimate_vram(
        batch_size, resolution, model_coeff, amp=amp, amp_factor=amp_factor
    ).estimated_gib
