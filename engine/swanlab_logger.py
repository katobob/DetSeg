"""Optional SwanLab experiment logging with a safe offline-friendly wrapper."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
from typing import Any

from .rng import preserve_rng_state


@contextlib.contextmanager
def _quiet_swanlab():
    """Keep SwanLab's emoji-rich console output from breaking GBK terminals.

    Enabling logging should never make training fail just because the host
    console cannot encode a status icon. SwanLab's actual run files are still
    written normally.
    """
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        yield


class SwanLabLogger:
    """Thin wrapper around ``swanlab.init/log/finish``.

    Every SwanLab call is RNG-preserving and failure-tolerant: logging problems
    are reported once and then disabled, while training continues.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.swanlab_config = config["swanlab"]
        self.log_dir = Path(self.swanlab_config["log_dir"])
        self._swanlab = None
        self._run = None
        self._active = False
        self._failure_reported = False

    @property
    def active(self) -> bool:
        return self._active

    def start(self, resume: bool = False) -> None:
        if (
            not self.swanlab_config["enabled"]
            or self.swanlab_config["mode"] == "disabled"
        ):
            return

        try:
            import swanlab
        except Exception as exc:  # keep training usable without the optional package
            self._report_failure(f"import failed: {exc}")
            return

        self.log_dir.mkdir(parents=True, exist_ok=True)
        name = self.swanlab_config["name"] or (
            f"{self.config['data']['name']}-{self.config['model']['name']}"
        )
        if resume:
            name = f"{name}-resume"

        init_kwargs: dict[str, Any] = {
            "project": self.swanlab_config["project"],
            "name": name,
            "mode": self.swanlab_config["mode"],
            "log_dir": str(self.log_dir),
            "config": self.config,
        }
        try:
            with preserve_rng_state(), _quiet_swanlab():
                self._run = swanlab.init(**init_kwargs)
            self._swanlab = swanlab
            self._active = True
        except Exception as exc:
            self._report_failure(f"init failed: {exc}")
            return

        print(
            f"[swanlab] mode={self.swanlab_config['mode']} "
            f"name={name} log_dir={self.log_dir}",
            flush=True,
        )

    def log(self, metrics: dict[str, Any], step: int) -> None:
        if not self._active or self._swanlab is None:
            return
        try:
            with preserve_rng_state(), _quiet_swanlab():
                self._swanlab.log(dict(metrics), step=int(step))
        except Exception as exc:
            self._report_failure(f"log failed: {exc}")
            self._active = False

    def finish(self, success: bool = True) -> None:
        if not self._active or self._swanlab is None:
            return
        try:
            with preserve_rng_state(), _quiet_swanlab():
                self._swanlab.finish(state="success" if success else "crashed")
        except Exception as exc:
            self._report_failure(f"finish failed: {exc}")
        finally:
            self._active = False

    def _report_failure(self, reason: str) -> None:
        if not self._failure_reported:
            print(f"[swanlab] disabled ({reason}); training continues", flush=True)
            self._failure_reported = True
