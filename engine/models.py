"""Small configurable model zoo for the CIFAR-10 template."""

from __future__ import annotations

from typing import Any

from torch import nn


def _conv_bn_relu(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SimpleCifarCNN(nn.Module):
    """A compact four-convolution CIFAR-style classifier."""

    def __init__(self, num_classes: int = 10, width: int = 32, dropout: float = 0.0):
        super().__init__()
        self.features = nn.Sequential(
            _conv_bn_relu(3, width),
            nn.MaxPool2d(2),
            _conv_bn_relu(width, width * 2),
            nn.MaxPool2d(2),
            _conv_bn_relu(width * 2, width * 4),
            nn.MaxPool2d(2),
            _conv_bn_relu(width * 4, width * 4),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(width * 4, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def build_model(model_config: dict[str, Any]) -> nn.Module:
    """Instantiate a model from the ``model`` section of the config."""
    name = model_config["name"]
    num_classes = int(model_config["num_classes"])

    if name == "simple_cnn":
        return SimpleCifarCNN(
            num_classes=num_classes,
            width=int(model_config["width"]),
            dropout=float(model_config["dropout"]),
        )
    if name == "resnet18":
        from torchvision.models import resnet18

        return resnet18(weights=None, num_classes=num_classes)

    raise ValueError(f"Unknown model: {name!r}")
