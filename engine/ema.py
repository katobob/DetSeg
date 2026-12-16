"""An exponential moving average copy of a model."""

from __future__ import annotations

import copy

import torch
from torch import nn


class ModelEma:
    """Maintain a shadow model updated after every optimizer step."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError("decay must be in (0, 1)")
        self.decay = float(decay)
        self.module = copy.deepcopy(model).eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        model_parameters = list(model.parameters())
        ema_parameters = list(self.module.parameters())
        if len(model_parameters) != len(ema_parameters):
            raise ValueError("model and EMA parameter counts differ")
        for ema_param, param in zip(ema_parameters, model_parameters):
            ema_param.mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)
        for ema_buffer, buffer in zip(self.module.buffers(), model.buffers()):
            ema_buffer.copy_(buffer.detach())

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.module.state_dict()

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.module.load_state_dict(state)
