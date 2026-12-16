"""YAML configuration loading, merging and validation."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 42,
    "output_dir": "runs/experiment",
    "data": {
        "name": "cifar10",
        "root": "data/cifar-10",
        "image_size": 32,
        "batch_size": 256,
        "val_batch_size": 512,
        "num_workers": 0,
        "augment": True,
        "drop_last": True,
    },
    "model": {
        "name": "simple_cnn",
        "num_classes": 10,
        "width": 32,
        "dropout": 0.0,
    },
    "optimizer": {
        "name": "sgd",
        "lr": 0.05,
        "momentum": 0.9,
        "weight_decay": 5.0e-4,
    },
    "scheduler": {
        "name": "cosine",
        "warmup_epochs": 1,
        "warmup_start_factor": 0.01,
        "min_lr_factor": 0.0,
    },
    "train": {
        "epochs": 5,
        "amp": True,
        "grad_clip": 1.0,
        "log_every_steps": 25,
        "limit_train_batches": None,
        "deterministic": True,
        "threads": 4,
        "device": "auto",
    },
    "ema": {
        "enabled": True,
        "decay": 0.995,
    },
    "memory": {
        "model_coeff": 6000.0,
        "amp_factor": 0.6,
    },
    "checkpoint": {
        "dir": None,
        "save_every_steps": 25,
    },
    "swanlab": {
        "enabled": True,
        "mode": "offline",
        "project": "DetSeg",
        "name": "cifar10-simple-cnn",
        "log_dir": None,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _check_unknown_keys(
    config: dict[str, Any], defaults: dict[str, Any], prefix: str = ""
) -> None:
    for key, value in config.items():
        if key not in defaults:
            raise ValueError(f"Unknown config key: {prefix}{key}")
        default_value = defaults[key]
        if isinstance(default_value, dict) and isinstance(value, dict):
            _check_unknown_keys(value, default_value, f"{prefix}{key}.")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Invalid config: {message}")


def _validate_config(config: dict[str, Any]) -> None:
    _expect(
        isinstance(config["seed"], int) and config["seed"] >= 0,
        "seed must be a non-negative int",
    )
    _expect(
        isinstance(config["output_dir"], str) and bool(config["output_dir"]),
        "output_dir must be a non-empty string",
    )

    data = config["data"]
    _expect(data["name"] == "cifar10", "data.name must be 'cifar10'")
    _expect(
        isinstance(data["root"], str) and bool(data["root"]),
        "data.root must be a non-empty string",
    )
    _expect(
        _is_int(data["image_size"]) and data["image_size"] == 32,
        "data.image_size must be 32 for CIFAR-10",
    )
    _expect(
        _is_int(data["batch_size"]) and data["batch_size"] > 0,
        "data.batch_size must be a positive int",
    )
    _expect(
        _is_int(data["val_batch_size"]) and data["val_batch_size"] > 0,
        "data.val_batch_size must be a positive int",
    )
    _expect(
        _is_int(data["num_workers"]) and data["num_workers"] >= 0,
        "data.num_workers must be >= 0",
    )
    _expect(isinstance(data["augment"], bool), "data.augment must be a bool")
    _expect(isinstance(data["drop_last"], bool), "data.drop_last must be a bool")

    model = config["model"]
    _expect(
        model["name"] in {"simple_cnn", "resnet18"},
        "model.name must be 'simple_cnn' or 'resnet18'",
    )
    _expect(
        _is_int(model["num_classes"]) and model["num_classes"] == 10,
        "model.num_classes must be 10 for CIFAR-10",
    )
    _expect(
        _is_int(model["width"]) and model["width"] > 0,
        "model.width must be a positive int",
    )
    _expect(
        _is_number(model["dropout"]) and 0.0 <= model["dropout"] < 1.0,
        "model.dropout must be in [0, 1)",
    )

    optimizer = config["optimizer"]
    _expect(
        optimizer["name"] in {"sgd", "adamw"}, "optimizer.name must be 'sgd' or 'adamw'"
    )
    _expect(
        _is_number(optimizer["lr"]) and optimizer["lr"] > 0.0,
        "optimizer.lr must be > 0",
    )
    _expect(
        _is_number(optimizer["weight_decay"]) and optimizer["weight_decay"] >= 0.0,
        "optimizer.weight_decay must be >= 0",
    )
    _expect(
        _is_number(optimizer["momentum"]) and 0.0 <= optimizer["momentum"] <= 1.0,
        "optimizer.momentum must be in [0, 1]",
    )

    scheduler = config["scheduler"]
    _expect(scheduler["name"] == "cosine", "scheduler.name must be 'cosine'")
    _expect(
        _is_number(scheduler["warmup_epochs"]) and scheduler["warmup_epochs"] >= 0.0,
        "scheduler.warmup_epochs must be >= 0",
    )
    _expect(
        _is_number(scheduler["warmup_start_factor"])
        and 0.0 <= scheduler["warmup_start_factor"] <= 1.0,
        "scheduler.warmup_start_factor must be in [0, 1]",
    )
    _expect(
        _is_number(scheduler["min_lr_factor"])
        and 0.0 <= scheduler["min_lr_factor"] <= 1.0,
        "scheduler.min_lr_factor must be in [0, 1]",
    )

    train = config["train"]
    _expect(
        _is_int(train["epochs"]) and train["epochs"] > 0,
        "train.epochs must be a positive int",
    )
    _expect(isinstance(train["amp"], bool), "train.amp must be a bool")
    _expect(
        train["grad_clip"] is None
        or (_is_number(train["grad_clip"]) and train["grad_clip"] >= 0.0),
        "train.grad_clip must be >= 0 or null",
    )
    _expect(
        _is_int(train["log_every_steps"]) and train["log_every_steps"] > 0,
        "train.log_every_steps must be a positive int",
    )
    _expect(
        train["limit_train_batches"] is None
        or (_is_int(train["limit_train_batches"]) and train["limit_train_batches"] > 0),
        "train.limit_train_batches must be a positive int or null",
    )
    _expect(
        isinstance(train["deterministic"], bool), "train.deterministic must be a bool"
    )
    _expect(
        _is_int(train["threads"]) and train["threads"] >= 0,
        "train.threads must be >= 0",
    )
    _expect(
        train["device"] in {"auto", "cpu", "cuda"},
        "train.device must be 'auto', 'cpu' or 'cuda'",
    )

    ema = config["ema"]
    _expect(isinstance(ema["enabled"], bool), "ema.enabled must be a bool")
    _expect(
        _is_number(ema["decay"]) and 0.0 < ema["decay"] < 1.0,
        "ema.decay must be in (0, 1)",
    )

    memory = config["memory"]
    _expect(
        _is_number(memory["model_coeff"]) and memory["model_coeff"] > 0.0,
        "memory.model_coeff must be > 0",
    )
    _expect(
        _is_number(memory["amp_factor"]) and 0.0 < memory["amp_factor"] <= 1.0,
        "memory.amp_factor must be in (0, 1]",
    )

    checkpoint = config["checkpoint"]
    _expect(
        checkpoint["dir"] is None or isinstance(checkpoint["dir"], str),
        "checkpoint.dir must be a string or null",
    )
    _expect(
        _is_int(checkpoint["save_every_steps"]) and checkpoint["save_every_steps"] >= 0,
        "checkpoint.save_every_steps must be >= 0",
    )

    swanlab = config["swanlab"]
    _expect(isinstance(swanlab["enabled"], bool), "swanlab.enabled must be a bool")
    _expect(
        swanlab["mode"] in {"disabled", "offline", "local", "online"},
        "swanlab.mode must be disabled/offline/local/online",
    )
    _expect(
        isinstance(swanlab["project"], str) and bool(swanlab["project"]),
        "swanlab.project must be a non-empty string",
    )
    _expect(
        swanlab["name"] is None
        or (isinstance(swanlab["name"], str) and bool(swanlab["name"])),
        "swanlab.name must be a string or null",
    )
    _expect(
        swanlab["log_dir"] is None or isinstance(swanlab["log_dir"], str),
        "swanlab.log_dir must be a string or null",
    )


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML, merge it with defaults, and validate every value."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config root must be a mapping, got {type(loaded).__name__}")

    config = _deep_merge(copy.deepcopy(DEFAULT_CONFIG), loaded)
    _check_unknown_keys(config, DEFAULT_CONFIG)
    _validate_config(config)
    return config


def resolve_paths(config: dict[str, Any]) -> dict[str, Any]:
    """Fill checkpoint and SwanLab directories from ``output_dir`` when unset."""
    output_dir = Path(config["output_dir"])
    if config["checkpoint"]["dir"] is None:
        config["checkpoint"]["dir"] = str(output_dir / "checkpoints")
    if config["swanlab"]["log_dir"] is None:
        config["swanlab"]["log_dir"] = str(output_dir / "swanlab")
    return config


def save_config(config: dict[str, Any], path: str | Path) -> None:
    """Atomically write the resolved configuration next to run artifacts."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    with open(temp, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
    os.replace(temp, target)
