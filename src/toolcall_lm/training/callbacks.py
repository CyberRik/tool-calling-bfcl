"""Custom TrainerCallbacks.

We add three callbacks:
  CleanLogCallback      — clean per-step log line replacing the HF default noise.
  OverfitSanityCallback — tracks initial/final loss in overfit mode; warns if
                          the loss does not converge near zero, which indicates
                          a masking, tokenizer, or DataCollator bug.
  StatusCallback        — writes runtime/status.json on every training event and
                          fires periodic heartbeat notifications.
"""

from __future__ import annotations

import socket
import time
from datetime import datetime, timezone
from typing import Optional

from transformers import TrainerCallback

from ..utils.logging import get_logger
from ..utils.status_store import StatusStore, query_gpu_memory

log = get_logger(__name__)


class CleanLogCallback(TrainerCallback):
    """Prints a single one-liner per logging step."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        step = state.global_step
        loss = logs.get("loss")
        eval_loss = logs.get("eval_loss")
        lr = logs.get("learning_rate")
        if loss is not None:
            log.info("step=%d  loss=%.4f  lr=%.2e", step, loss, lr or 0.0)
        if eval_loss is not None:
            log.info("step=%d  eval_loss=%.4f", step, eval_loss)


class OverfitSanityCallback(TrainerCallback):
    """Validates masking + continuation supervision in overfit_single_batch mode.

    Expected behavior: loss should approach near-zero (~0.01-0.05) within
    10-20 steps when training repeatedly on a single example. If it plateaus
    above 0.1, the training loop has a wiring problem (wrong labels, wrong
    masking, pad token not excluded, etc.).
    """

    _CONVERGE_THRESHOLD = 0.1

    def __init__(self) -> None:
        self._initial_loss: float | None = None
        self._final_loss: float | None = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        loss = logs.get("loss")
        if loss is None:
            return
        if self._initial_loss is None:
            self._initial_loss = loss
            log.info("OVERFIT SANITY — step=%-3d  initial loss: %.4f", state.global_step, loss)
        else:
            log.info("OVERFIT SANITY — step=%-3d  loss: %.4f", state.global_step, loss)
        self._final_loss = loss

    def on_train_end(self, args, state, control, **kwargs):
        if self._initial_loss is None or self._final_loss is None:
            return
        drop = self._initial_loss - self._final_loss
        log.info(
            "OVERFIT SANITY — final loss: %.4f  (initial: %.4f  dropped: %.4f)",
            self._final_loss,
            self._initial_loss,
            drop,
        )
        if self._final_loss > self._CONVERGE_THRESHOLD:
            log.warning(
                "OVERFIT SANITY — FAIL: final loss %.4f > %.2f after %d steps. "
                "Expected near-zero convergence on a single example. "
                "Likely causes: wrong masking (-100 not applied to non-assistant tokens), "
                "wrong pad token, DataCollator not zeroing pad labels, "
                "or LoRA rank too small.",
                self._final_loss,
                self._CONVERGE_THRESHOLD,
                state.global_step,
            )
        else:
            log.info(
                "OVERFIT SANITY — PASS: loss converged to %.4f (< %.2f threshold). "
                "Masking, tokenization, and training loop are wired correctly.",
                self._final_loss,
                self._CONVERGE_THRESHOLD,
            )


class StatusCallback(TrainerCallback):
    """Writes training state to a StatusStore on every trainer event.

    Also fires periodic heartbeat notifications (Telegram / Discord / webhook)
    when heartbeat_interval_s > 0.

    Parameters
    ----------
    store:
        StatusStore instance (wraps runtime/status.json).
    notifier:
        TrainingNotifier used to send heartbeat messages.
    run_name:
        Identifies the run in status payloads.
    watchdog_active:
        Whether a TrainingWatchdog was started for this run.
    notifications_enabled:
        Whether the notifier is active.
    heartbeat_interval_s:
        How often (in seconds) to send a heartbeat notification.
        0 disables periodic heartbeats.
    """

    def __init__(
        self,
        store: StatusStore,
        notifier,
        run_name: str,
        watchdog_active: bool = False,
        notifications_enabled: bool = False,
        heartbeat_interval_s: float = 0.0,
    ) -> None:
        self._store = store
        self._notifier = notifier
        self._run_name = run_name
        self._watchdog_active = watchdog_active
        self._notifications_enabled = notifications_enabled
        self._heartbeat_interval_s = heartbeat_interval_s
        self._start_time: Optional[float] = None
        self._start_iso: str = ""
        self._last_heartbeat_sent: float = 0.0

    def on_train_begin(self, args, state, control, **kwargs) -> None:
        self._start_time = time.monotonic()
        self._start_iso = datetime.now(timezone.utc).isoformat()
        self._last_heartbeat_sent = time.monotonic()
        used_gb, total_gb = query_gpu_memory()
        self._store.update(
            run_name=self._run_name,
            state="training",
            global_step=state.global_step,
            latest_loss=None,
            start_time=self._start_iso,
            uptime_seconds=0.0,
            last_checkpoint=None,
            last_heartbeat=datetime.now(timezone.utc).isoformat(),
            hostname=socket.gethostname(),
            watchdog_active=self._watchdog_active,
            notifications_enabled=self._notifications_enabled,
            gpu_memory_used_gb=used_gb,
            gpu_memory_total_gb=total_gb,
        )

    def on_log(self, args, state, control, logs=None, **kwargs) -> None:
        if self._start_time is None:
            return
        now_mono = time.monotonic()
        uptime = now_mono - self._start_time
        loss = (logs or {}).get("loss") or (logs or {}).get("eval_loss")
        used_gb, total_gb = query_gpu_memory()
        self._store.update(
            state="training",
            global_step=state.global_step,
            latest_loss=round(loss, 6) if loss is not None else None,
            uptime_seconds=round(uptime, 1),
            last_heartbeat=datetime.now(timezone.utc).isoformat(),
            gpu_memory_used_gb=used_gb,
            gpu_memory_total_gb=total_gb,
        )

        if self._heartbeat_interval_s > 0:
            if now_mono - self._last_heartbeat_sent >= self._heartbeat_interval_s:
                self._send_heartbeat(state.global_step, loss, uptime)
                self._last_heartbeat_sent = now_mono

    def on_save(self, args, state, control, **kwargs) -> None:
        # HF Trainer checkpoint dirs are named checkpoint-{global_step}
        ckpt_name = f"checkpoint-{state.global_step}"
        self._store.update(last_checkpoint=ckpt_name)

    def on_train_end(self, args, state, control, **kwargs) -> None:
        uptime = (time.monotonic() - self._start_time) if self._start_time else 0.0
        self._store.update(state="complete", uptime_seconds=round(uptime, 1))

    def mark_failed(self) -> None:
        """Called from trainer.py except block to record failure state."""
        uptime = (time.monotonic() - self._start_time) if self._start_time else 0.0
        self._store.update(state="failed", uptime_seconds=round(uptime, 1))

    def _send_heartbeat(
        self,
        step: int,
        loss: Optional[float],
        uptime_s: float,
    ) -> None:
        status = self._store.read()
        try:
            self._notifier.send_heartbeat(status)
        except Exception as exc:
            log.debug("[StatusCallback] Heartbeat send error: %s", exc)
