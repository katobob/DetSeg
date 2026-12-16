"""Config-driven CIFAR-10 training loop with checkpointing and EMA."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from .checkpoint import atomic_torch_save, atomic_write_json, load_torch_checkpoint
from .config import resolve_paths, save_config
from .data import (
    CIFAR10Dataset,
    epoch_indices,
    make_loader,
)
from .ema import ModelEma
from .memory import estimate_vram
from .models import build_model
from .rng import (
    capture_rng_state,
    restore_rng_state,
    seed_everything,
)
from .scheduler import build_warmup_cosine_scheduler
from .swanlab_logger import SwanLabLogger


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("train.device='cuda' was requested but CUDA is unavailable")
    if name not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {name!r}")
    return torch.device(name)


def _build_optimizer(
    config: dict[str, Any], model: torch.nn.Module
) -> torch.optim.Optimizer:
    optimizer_config = config["optimizer"]
    params = model.parameters()
    if optimizer_config["name"] == "sgd":
        return torch.optim.SGD(
            params,
            lr=float(optimizer_config["lr"]),
            momentum=float(optimizer_config["momentum"]),
            weight_decay=float(optimizer_config["weight_decay"]),
        )
    if optimizer_config["name"] == "adamw":
        return torch.optim.AdamW(
            params,
            lr=float(optimizer_config["lr"]),
            weight_decay=float(optimizer_config["weight_decay"]),
        )
    raise ValueError(f"Unsupported optimizer: {optimizer_config['name']!r}")


class Trainer:
    """Trainer whose state is fully captured by ``last.pt``.

    ``fit`` loads a checkpoint before doing any random operation, then restores
    model/optimizer/scheduler/scaler/EMA/RNG state. A mid-epoch checkpoint also
    stores the number of completed batches and the partial epoch accumulators,
    so resume continues at the exact next batch.
    """

    def __init__(
        self,
        config: dict[str, Any],
        resume: str | Path | bool | None = None,
    ) -> None:
        self.cfg = copy.deepcopy(config)
        resolve_paths(self.cfg)

        self.output_dir = Path(self.cfg["output_dir"])
        self.checkpoint_dir = Path(self.cfg["checkpoint"]["dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.device = resolve_device(self.cfg["train"]["device"])
        self.threads = int(self.cfg["train"]["threads"])
        seed_everything(
            self.cfg["seed"],
            deterministic=bool(self.cfg["train"]["deterministic"]),
            threads=self.threads,
        )

        self.train_dataset = CIFAR10Dataset(
            self.cfg["data"]["root"],
            train=True,
            augment=bool(self.cfg["data"]["augment"]),
            seed=self.cfg["seed"],
        )
        self.val_dataset = CIFAR10Dataset(
            self.cfg["data"]["root"],
            train=False,
            augment=False,
            seed=self.cfg["seed"],
        )

        self.batch_size = int(self.cfg["data"]["batch_size"])
        self.drop_last = bool(self.cfg["data"]["drop_last"])
        train_size = len(self.train_dataset)
        full_batches = (
            train_size // self.batch_size
            if self.drop_last
            else math.ceil(train_size / self.batch_size)
        )
        if full_batches <= 0:
            raise ValueError(
                f"batch_size={self.batch_size} yields no training batches for "
                f"{train_size} samples (drop_last={self.drop_last})"
            )
        limit = self.cfg["train"]["limit_train_batches"]
        self.steps_per_epoch = (
            min(full_batches, int(limit)) if limit is not None else full_batches
        )
        self._full_train_batches = full_batches
        self.epochs = int(self.cfg["train"]["epochs"])
        self.total_steps = self.steps_per_epoch * self.epochs

        self.amp_requested = bool(self.cfg["train"]["amp"])
        self.amp_enabled = self.amp_requested and self.device.type == "cuda"
        self.amp_dtype = torch.float16 if self.device.type == "cuda" else torch.bfloat16

        self.model = build_model(self.cfg["model"]).to(self.device)
        self.optimizer = _build_optimizer(self.cfg, self.model)
        warmup_steps = min(
            self.total_steps,
            int(
                round(
                    float(self.cfg["scheduler"]["warmup_epochs"]) * self.steps_per_epoch
                )
            ),
        )
        self.scheduler = build_warmup_cosine_scheduler(
            self.optimizer,
            total_steps=self.total_steps,
            warmup_steps=warmup_steps,
            warmup_start_factor=float(self.cfg["scheduler"]["warmup_start_factor"]),
            min_lr_factor=float(self.cfg["scheduler"]["min_lr_factor"]),
        )
        self.ema = (
            ModelEma(self.model, decay=float(self.cfg["ema"]["decay"]))
            if self.cfg["ema"]["enabled"]
            else None
        )
        self.scaler = torch.cuda.amp.GradScaler(
            enabled=self.amp_enabled,
        )

        pin_memory = self.device.type == "cuda"
        self.val_loader = make_loader(
            self.val_dataset,
            list(range(len(self.val_dataset))),
            self.cfg["data"]["val_batch_size"],
            self.cfg["data"]["num_workers"],
            seed=self.cfg["seed"] + 10_000_000,
            pin_memory=pin_memory,
        )

        self.vram_estimate = estimate_vram(
            batch_size=self.batch_size,
            resolution=int(self.cfg["data"]["image_size"]),
            model_coeff=float(self.cfg["memory"]["model_coeff"]),
            amp=self.amp_enabled,
            amp_factor=float(self.cfg["memory"]["amp_factor"]),
        )
        self.logger = SwanLabLogger(self.cfg)

        self.global_step = 0
        self.start_epoch = 0
        self.start_batch = 0
        self._resumed = False
        self.best_top1 = -1.0
        self.history: list[dict[str, Any]] = []
        self.epoch_loss_sum = 0.0
        self.epoch_correct = 0
        self.epoch_samples = 0
        self._resume_argument = resume

    # ------------------------------------------------------------------ state
    def _reset_epoch_accumulators(self) -> None:
        self.epoch_loss_sum = 0.0
        self.epoch_correct = 0
        self.epoch_samples = 0

    def _checkpoint_state(self, epoch: int, batch_in_epoch: int) -> dict[str, Any]:
        return {
            "format_version": 1,
            "epoch": int(epoch),
            "batch_in_epoch": int(batch_in_epoch),
            "global_step": int(self.global_step),
            "steps_per_epoch": int(self.steps_per_epoch),
            "total_steps": int(self.total_steps),
            "train_samples": len(self.train_dataset),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "ema": self.ema.state_dict() if self.ema is not None else None,
            "best_top1": float(self.best_top1),
            "history": self.history,
            "epoch_loss_sum": float(self.epoch_loss_sum),
            "epoch_correct": int(self.epoch_correct),
            "epoch_samples": int(self.epoch_samples),
            "rng": capture_rng_state(),
            "config": self.cfg,
        }

    def _save_last(self, epoch: int, batch_in_epoch: int) -> Path:
        path = self.checkpoint_dir / "last.pt"
        atomic_torch_save(self._checkpoint_state(epoch, batch_in_epoch), path)
        return path

    def _save_best(self, record: dict[str, Any]) -> Path:
        path = self.checkpoint_dir / "best.pt"
        selected_model = self.ema.module if self.ema is not None else self.model
        state = {
            "format_version": 1,
            "epoch": record["epoch"],
            "global_step": record["global_step"],
            "val": record,
            "model_selection": "ema" if self.ema is not None else "raw",
            # ``model`` is the selected (EMA when enabled) inference model.
            "model": selected_model.state_dict(),
            "raw_model": self.model.state_dict(),
            "config": self.cfg,
        }
        atomic_torch_save(state, path)
        return path

    def _write_metrics(self) -> None:
        last_record = self.history[-1] if self.history else None
        payload = {
            "best_top1": self.best_top1 if self.best_top1 >= 0.0 else None,
            "final": last_record,
            "global_step": self.global_step,
            "history": self.history,
            "vram_estimate_gib": self.vram_estimate.estimated_gib,
        }
        atomic_write_json(payload, self.output_dir / "metrics.json")

    def _resolve_resume_path(self) -> Path | None:
        resume = self._resume_argument
        if resume is None:
            return None
        if resume is True or resume == "auto":
            path = self.checkpoint_dir / "last.pt"
        else:
            path = Path(resume)
        if not path.is_file():
            raise FileNotFoundError(
                f"Resume checkpoint not found: {path}. "
                "Pass --resume PATH or omit --resume for a fresh run."
            )
        return path

    def _load_checkpoint(self, path: Path) -> None:
        state = load_torch_checkpoint(path, map_location=self.device)
        for key in ("model", "optimizer", "scheduler", "epoch", "batch_in_epoch"):
            if key not in state:
                raise RuntimeError(
                    f"{path} is not a full training checkpoint (missing {key!r}). "
                    "Use last.pt for --resume."
                )
        if int(state.get("steps_per_epoch", -1)) != self.steps_per_epoch:
            raise RuntimeError(
                "Checkpoint steps_per_epoch differs from the current config: "
                f"{state.get('steps_per_epoch')} != {self.steps_per_epoch}"
            )
        if int(state.get("train_samples", len(self.train_dataset))) != len(
            self.train_dataset
        ):
            raise RuntimeError(
                "Checkpoint training-set size differs from the current dataset"
            )
        checkpoint_config = state.get("config") or {}
        if checkpoint_config.get("model") not in (None, self.cfg["model"]):
            raise RuntimeError(
                "Checkpoint model configuration differs from the current config"
            )

        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler") is not None:
            self.scaler.load_state_dict(state["scaler"])
        if self.ema is not None:
            if state.get("ema") is None:
                raise RuntimeError("EMA is enabled but the checkpoint has no EMA state")
            self.ema.load_state_dict(state["ema"])

        self.start_epoch = int(state["epoch"])
        self.start_batch = int(state["batch_in_epoch"])
        if self.start_epoch < 0 or self.start_batch < 0:
            raise RuntimeError("Checkpoint has invalid epoch/batch position")
        if self.start_batch > self.steps_per_epoch:
            raise RuntimeError(
                f"Checkpoint batch position {self.start_batch} exceeds "
                f"steps_per_epoch={self.steps_per_epoch}"
            )
        self.global_step = int(state["global_step"])
        self.best_top1 = float(state.get("best_top1", -1.0))
        self.history = list(state.get("history", []))
        self.epoch_loss_sum = float(state.get("epoch_loss_sum", 0.0))
        self.epoch_correct = int(state.get("epoch_correct", 0))
        self.epoch_samples = int(state.get("epoch_samples", 0))
        if "rng" in state:
            restore_rng_state(state["rng"])
        self._resumed = True

        if int(state.get("total_steps", self.total_steps)) != self.total_steps:
            print(
                "[resume] total scheduler steps changed from "
                f"{state.get('total_steps')} to {self.total_steps}; using the "
                "new cosine horizon.",
                flush=True,
            )
        print(
            f"[resume] loaded {path} at epoch={self.start_epoch + 1} "
            f"batch_in_epoch={self.start_batch} global_step={self.global_step}",
            flush=True,
        )

    # --------------------------------------------------------------- training
    def _make_train_loader(self, epoch: int, start_batch: int):
        self.train_dataset.set_epoch(epoch)
        order = epoch_indices(len(self.train_dataset), self.cfg["seed"], epoch)

        if self.drop_last:
            usable = order[: self.steps_per_epoch * self.batch_size]
        elif self.steps_per_epoch >= self._full_train_batches:
            usable = order
        else:
            usable = order[: self.steps_per_epoch * self.batch_size]

        offset = start_batch * self.batch_size
        usable = usable[offset:]
        return make_loader(
            self.train_dataset,
            usable,
            batch_size=self.batch_size,
            num_workers=self.cfg["data"]["num_workers"],
            seed=self.cfg["seed"] + epoch + 10_000_000,
            pin_memory=self.device.type == "cuda",
        )

    def _train_step(
        self, images: torch.Tensor, targets: torch.Tensor
    ) -> dict[str, float | None]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        current_lr = float(self.optimizer.param_groups[0]["lr"])

        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_enabled,
        ):
            logits = self.model(images)
            loss = F.cross_entropy(logits, targets)

        loss_value = float(loss.detach())
        with torch.no_grad():
            batch_correct = int((logits.argmax(dim=1) == targets).sum().item())
        batch_size = int(targets.shape[0])

        grad_norm = None
        if self.scaler.is_enabled():
            self.scaler.scale(loss).backward()
            if self.cfg["train"]["grad_clip"]:
                self.scaler.unscale_(self.optimizer)
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        float(self.cfg["train"]["grad_clip"]),
                    )
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if self.cfg["train"]["grad_clip"]:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        float(self.cfg["train"]["grad_clip"]),
                    )
                )
            self.optimizer.step()

        self.scheduler.step()
        self.global_step += 1
        if self.ema is not None:
            self.ema.update(self.model)

        self.epoch_loss_sum += loss_value * batch_size
        self.epoch_correct += batch_correct
        self.epoch_samples += batch_size

        return {
            "loss": loss_value,
            "top1": 100.0 * batch_correct / max(batch_size, 1),
            "lr": current_lr,
            "grad_norm": grad_norm,
        }

    def _run_epoch(self, epoch: int, start_batch: int) -> None:
        self.model.train()
        if self.ema is not None:
            self.ema.module.eval()

        loader = self._make_train_loader(epoch, start_batch)
        save_every = int(self.cfg["checkpoint"]["save_every_steps"])
        log_every = int(self.cfg["train"]["log_every_steps"])

        for batch_index, (images, targets) in enumerate(loader, start=start_batch):
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            step_metrics = self._train_step(images, targets)

            next_batch = batch_index + 1
            if save_every > 0 and self.global_step % save_every == 0:
                self._save_last(epoch, next_batch)

            is_last_batch = next_batch >= self.steps_per_epoch
            if self.global_step % log_every == 0 or is_last_batch:
                if step_metrics["grad_norm"] is not None:
                    grad_text = f" grad={step_metrics['grad_norm']:.3f}"
                else:
                    grad_text = ""
                print(
                    f"[train] epoch={epoch + 1}/{self.epochs} "
                    f"step={self.global_step}/{self.total_steps} "
                    f"loss={step_metrics['loss']:.4f} "
                    f"top1={step_metrics['top1']:.2f}% "
                    f"lr={step_metrics['lr']:.6g}{grad_text}",
                    flush=True,
                )
                payload = {
                    "train/loss": step_metrics["loss"],
                    "train/top1": step_metrics["top1"],
                    "train/lr": step_metrics["lr"],
                }
                if step_metrics["grad_norm"] is not None:
                    payload["train/grad_norm"] = step_metrics["grad_norm"]
                self.logger.log(payload, step=self.global_step)

    @torch.inference_mode()
    def _validate(self) -> tuple[float, float]:
        model = self.ema.module if self.ema is not None else self.model
        model.eval()
        loss_sum = 0.0
        correct = 0
        total = 0

        for images, targets in self.val_loader:
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp_enabled,
            ):
                logits = model(images)
                loss = F.cross_entropy(logits, targets, reduction="sum")
            loss_sum += float(loss.detach())
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            total += int(targets.shape[0])

        return loss_sum / max(total, 1), 100.0 * correct / max(total, 1)

    # -------------------------------------------------------------------- fit
    def fit(self) -> list[dict[str, Any]]:
        save_config(self.cfg, self.output_dir / "config.yaml")
        resume_path = self._resolve_resume_path()
        if resume_path is not None:
            self._load_checkpoint(resume_path)
            self._write_metrics()

        if self.start_epoch >= self.epochs:
            print(
                "[resume] training already complete: "
                f"completed_epochs={self.start_epoch} epochs={self.epochs}",
                flush=True,
            )
            return self.history

        if self.device.type == "cuda":
            free_mem, total_mem = torch.cuda.mem_get_info()
            gpu_text = (
                f"gpu_free={free_mem / 1024**3:.2f}GiB "
                f"gpu_total={total_mem / 1024**3:.2f}GiB"
            )
        else:
            gpu_text = "gpu=none"

        amp_text = "on (cuda/float16)" if self.amp_enabled else "off"
        if self.amp_requested and not self.amp_enabled:
            amp_text = "off (cuda unavailable; using float32)"
        print(
            "=" * 72,
            flush=True,
        )
        print(
            f"[setup] device={self.device} threads={self.threads} amp={amp_text} "
            f"ema={'on' if self.ema is not None else 'off'} {gpu_text}",
            flush=True,
        )
        print(
            f"[setup] train_samples={len(self.train_dataset)} "
            f"val_samples={len(self.val_dataset)} "
            f"steps_per_epoch={self.steps_per_epoch} total_steps={self.total_steps} "
            f"batch_size={self.batch_size}",
            flush=True,
        )
        print(
            f"[setup] vram_est={self.vram_estimate.estimated_gib:.3f} GiB "
            f"(heuristic: batch*res^2*coeff, coeff={self.cfg['memory']['model_coeff']}, "
            f"amp_factor={self.cfg['memory']['amp_factor']})",
            flush=True,
        )
        print(
            f"[setup] checkpoints={self.checkpoint_dir} "
            f"resume={'yes' if self._resumed else 'no'}",
            flush=True,
        )
        print("=" * 72, flush=True)

        self.logger.start(resume=self._resumed)
        self.logger.log(
            {
                "system/vram_est_gib": self.vram_estimate.estimated_gib,
                "system/amp": 1.0 if self.amp_enabled else 0.0,
            },
            step=0,
        )

        start_epoch = self.start_epoch
        initial_batch = self.start_batch
        try:
            for epoch in range(start_epoch, self.epochs):
                epoch_start = time.perf_counter()
                current_start_batch = initial_batch if epoch == start_epoch else 0
                if not (epoch == start_epoch and current_start_batch > 0):
                    self._reset_epoch_accumulators()

                self._run_epoch(epoch, current_start_batch)

                val_loss, val_top1 = self._validate()
                train_loss = self.epoch_loss_sum / max(self.epoch_samples, 1)
                train_top1 = 100.0 * self.epoch_correct / max(self.epoch_samples, 1)
                record = {
                    "epoch": epoch + 1,
                    "global_step": self.global_step,
                    "train_loss": float(train_loss),
                    "train_top1": float(train_top1),
                    "val_loss": float(val_loss),
                    "val_top1": float(val_top1),
                    "lr": float(self.optimizer.param_groups[0]["lr"]),
                }
                self.history.append(record)
                improved = val_top1 > self.best_top1
                if improved:
                    self.best_top1 = val_top1
                    self._save_best(record)

                self._reset_epoch_accumulators()
                self._save_last(epoch + 1, 0)
                self._write_metrics()

                elapsed = time.perf_counter() - epoch_start
                print(
                    f"[val] epoch={epoch + 1}/{self.epochs} "
                    f"step={self.global_step} "
                    f"train_loss={train_loss:.4f} train_top1={train_top1:.2f}% "
                    f"val_loss={val_loss:.4f} val_top1={val_top1:.2f}% "
                    f"best={self.best_top1:.2f}% time={elapsed:.1f}s"
                    + (" *best*" if improved else ""),
                    flush=True,
                )
                self.logger.log(
                    {
                        "train/epoch_loss": float(train_loss),
                        "train/epoch_top1": float(train_top1),
                        "val/loss": float(val_loss),
                        "val/top1": float(val_top1),
                        "epoch": epoch + 1,
                    },
                    step=self.global_step,
                )

            self.logger.finish(success=True)
        except BaseException:
            self.logger.finish(success=False)
            raise

        final_record = self.history[-1] if self.history else None
        if final_record is not None:
            print(
                f"[done] final val_top1={final_record['val_top1']:.2f}% "
                f"best val_top1={self.best_top1:.2f}% "
                f"metrics={self.output_dir / 'metrics.json'}",
                flush=True,
            )
        self._write_metrics()
        return self.history
