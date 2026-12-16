import pickle
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest
import torch

from engine.checkpoint import load_torch_checkpoint
from engine.config import load_config
from engine.ema import ModelEma
from engine.memory import estimate_vram
from engine.scheduler import warmup_cosine_factor
from engine.trainer import Trainer

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def workspace_tmp():
    """A temporary directory inside the workspace (not the OS temp dir)."""
    base = REPO_ROOT / ".tmp_pytest"
    base.mkdir(exist_ok=True)
    # Avoid tempfile.mkdtemp: its 0o700 mode can be unreadable under some
    # Windows sandboxes even though the creating process owns the directory.
    path = base / f"engine_{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


def _fake_cifar(root: Path, train_samples: int = 16, val_samples: int = 8) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    for filename, count in (
        ("data_batch_1", train_samples),
        ("test_batch", val_samples),
    ):
        payload = {
            b"data": rng.integers(0, 256, size=(count, 3 * 32 * 32), dtype=np.uint8),
            b"labels": rng.integers(0, 10, size=count).astype(np.int64),
        }
        with open(root / filename, "wb") as handle:
            pickle.dump(payload, handle)


def _tiny_config(tmp_path: Path, fake_root: Path) -> dict:
    config = load_config(REPO_ROOT / "configs" / "cifar.yaml")
    config["output_dir"] = str(tmp_path)
    config["data"]["root"] = str(fake_root)
    config["data"]["batch_size"] = 4
    config["data"]["val_batch_size"] = 4
    config["data"]["num_workers"] = 0
    config["data"]["drop_last"] = True
    config["model"]["width"] = 4
    config["model"]["dropout"] = 0.5
    config["train"]["epochs"] = 2
    config["train"]["limit_train_batches"] = 2
    config["train"]["log_every_steps"] = 1
    config["train"]["threads"] = 2
    config["train"]["device"] = "cpu"
    config["ema"]["decay"] = 0.9
    config["checkpoint"]["save_every_steps"] = 1
    config["swanlab"]["enabled"] = False
    return config


def test_config_defaults_and_unknown_key_rejection(workspace_tmp):
    config = load_config(REPO_ROOT / "configs" / "cifar.yaml")
    assert config["seed"] == 42
    assert config["data"]["name"] == "cifar10"
    assert config["swanlab"]["mode"] in {"disabled", "offline", "local", "online"}
    assert config["checkpoint"]["dir"] is None

    bad = workspace_tmp / "bad.yaml"
    bad.write_text("seed: 1\nunknown_section: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config key"):
        load_config(bad)


def test_vram_heuristic_formula_and_amp_factor():
    fp32 = estimate_vram(128, 224, model_coeff=8000.0, amp=False, amp_factor=0.6)
    expected_bytes = 128 * 224**2 * 8000.0
    assert fp32.estimated_bytes == pytest.approx(expected_bytes)
    assert fp32.estimated_gib == pytest.approx(expected_bytes / 1024**3)

    amp = estimate_vram(128, 224, model_coeff=8000.0, amp=True, amp_factor=0.6)
    assert amp.estimated_bytes == pytest.approx(expected_bytes * 0.6)
    assert amp.estimated_gib < fp32.estimated_gib


def test_warmup_cosine_factor_shape():
    total = 20
    warmup = 5
    factors = [
        warmup_cosine_factor(step, total, warmup, 0.1, 0.0) for step in range(total + 1)
    ]
    assert factors[0] == pytest.approx(0.1)
    assert factors[5] == pytest.approx(1.0)
    assert all(factors[index] <= factors[index + 1] + 1e-12 for index in range(warmup))
    assert all(
        factors[index] >= factors[index + 1] - 1e-12 for index in range(warmup, total)
    )
    assert factors[total] == pytest.approx(0.0)


def test_ema_update_moves_weights_and_buffers():
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 4),
        torch.nn.BatchNorm1d(4),
    )
    ema = ModelEma(model, decay=0.9)
    initial = [parameter.detach().clone() for parameter in model.parameters()]

    for parameter in model.parameters():
        with torch.no_grad():
            parameter.fill_(1.0)
    with torch.no_grad():
        model[1].running_mean.fill_(2.0)
    ema.update(model)

    for ema_parameter, initial_parameter in zip(ema.module.parameters(), initial):
        expected = 0.9 * initial_parameter + 0.1
        assert torch.allclose(ema_parameter, expected)
    assert torch.allclose(
        ema.module[1].running_mean, torch.full_like(ema.module[1].running_mean, 2.0)
    )


def test_same_seed_and_kill_resume_are_reproducible(workspace_tmp):
    fake_root = workspace_tmp / "cifar"
    _fake_cifar(fake_root)

    # Two uninterrupted runs with the same seed.
    config_a = _tiny_config(workspace_tmp / "run_a", fake_root)
    trainer_a = Trainer(config_a)
    history_a = trainer_a.fit()

    config_b = _tiny_config(workspace_tmp / "run_b", fake_root)
    history_b = Trainer(config_b).fit()
    assert history_b == history_a

    # Start a third run, let it save at step 1, then abort after step 2.
    config_c = _tiny_config(workspace_tmp / "run_c", fake_root)
    interrupted = Trainer(config_c)
    original_step = interrupted._train_step
    calls = {"count": 0}

    def abort_on_second_step(images, targets):
        result = original_step(images, targets)
        calls["count"] += 1
        if calls["count"] == 2:
            raise KeyboardInterrupt
        return result

    interrupted._train_step = abort_on_second_step
    with pytest.raises(KeyboardInterrupt):
        interrupted.fit()
    assert calls["count"] == 2
    assert (workspace_tmp / "run_c" / "checkpoints" / "last.pt").is_file()

    resumed = Trainer(config_c, resume=True)
    history_c = resumed.fit()
    assert history_c == history_a

    final_a = load_torch_checkpoint(
        workspace_tmp / "run_a" / "checkpoints" / "last.pt", map_location="cpu"
    )
    final_c = load_torch_checkpoint(
        workspace_tmp / "run_c" / "checkpoints" / "last.pt", map_location="cpu"
    )
    for name in final_a["model"]:
        assert torch.equal(final_a["model"][name], final_c["model"][name]), name
    for name in final_a["ema"]:
        assert torch.equal(final_a["ema"][name], final_c["ema"][name]), name
    assert final_a["global_step"] == final_c["global_step"]
