"""Lightweight training watchdog — stall detection via heartbeat thread.

Two cooperating pieces:

  WatchdogCallback  — a HuggingFace TrainerCallback that stamps the shared
                       heartbeat on every meaningful trainer event, including
                       prediction steps during evaluation and checkpoint saves.

  TrainingWatchdog  — daemon thread that polls the heartbeat and uses a
                       two-phase shutdown:
                         1. Signal graceful stop (should_training_stop=True)
                            via WatchdogCallback.on_step_end.
                         2. After grace_period_seconds, if training has not
                            stopped, flush logs and call os._exit(1).

Design invariants:
  - No heartbeat fires are missed: on_log (step logging), on_prediction_step
    (eval loop), and on_save (checkpoint write) all beat.
  - False positives during evaluation are impossible: every prediction step
    during eval resets the stall clock.
  - os._exit(1) is a last resort only — used when the process is truly frozen
    and the graceful stop signal went unacknowledged for grace_period_seconds.
  - Log buffers are flushed before forced exit to avoid losing the last lines.

Usage in trainer.py:
    watchdog = TrainingWatchdog(stall_timeout_minutes=30, fail_on_stall=True)
    callbacks.append(watchdog.callback)
    watchdog.start()          # just before trainer.train()
    try:
        trainer.train(...)
    finally:
        watchdog.stop()
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional

from transformers import TrainerCallback

log = logging.getLogger("toolcall_lm.training.watchdog")

_DEFAULT_POLL_S = 60.0
_WARN_FRACTION = 0.67
_DEFAULT_GRACE_S = 120.0


class _Heartbeat:
    """Thread-safe shared state between WatchdogCallback and TrainingWatchdog."""

    __slots__ = ("_lock", "last_activity", "stopped", "stall_event")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.last_activity: float = time.monotonic()
        self.stopped: bool = False
        # Set by the watchdog thread when a stall is detected and fail_on_stall=True.
        # WatchdogCallback.on_step_end reads this and sets control.should_training_stop.
        self.stall_event: threading.Event = threading.Event()

    def beat(self) -> None:
        with self._lock:
            self.last_activity = time.monotonic()

    def mark_stopped(self) -> None:
        with self._lock:
            self.stopped = True

    def snapshot(self) -> tuple[float, bool]:
        with self._lock:
            return self.last_activity, self.stopped


class WatchdogCallback(TrainerCallback):
    """Registers a heartbeat on every event that proves training is alive.

    Beats on:
      on_train_begin   — reset clock at true training start (after model load)
      on_log           — every logging_steps training steps
      on_prediction_step — every eval batch (prevents false positives during long eval)
      on_save          — checkpoint writes (can take minutes on slow storage)

    Propagates graceful stop:
      on_step_end — checks stall_event; sets control.should_training_stop=True
                    so the trainer exits cleanly after the current step.
    """

    def __init__(self, heartbeat: _Heartbeat) -> None:
        self._hb = heartbeat

    def on_train_begin(self, args, state, control, **kwargs) -> None:
        self._hb.beat()

    def on_log(self, args, state, control, **kwargs) -> None:
        self._hb.beat()

    def on_prediction_step(self, args, state, control, **kwargs) -> None:
        self._hb.beat()

    def on_save(self, args, state, control, **kwargs) -> None:
        self._hb.beat()

    def on_step_end(self, args, state, control, **kwargs):
        if self._hb.stall_event.is_set():
            log.warning(
                "[Watchdog] Graceful stop: setting should_training_stop=True"
            )
            control.should_training_stop = True
        return control

    def on_train_end(self, args, state, control, **kwargs) -> None:
        self._hb.mark_stopped()


class TrainingWatchdog:
    """Background daemon thread that monitors training for stalls.

    Parameters
    ----------
    stall_timeout_minutes:
        How long without a heartbeat before the stall handler fires.
    warn_fraction:
        Fraction of timeout at which a WARNING is emitted (default 0.67).
        For a 30-min timeout: warning at ~20 min, stall at 30 min.
    fail_on_stall:
        If True, use two-phase shutdown on stall detection:
          Phase 1 — set stall_event → WatchdogCallback sets should_training_stop
          Phase 2 — after grace_period_seconds, flush logs and os._exit(1)
        If False — log ERROR and return (no process termination).
    poll_interval_seconds:
        How often the watchdog daemon thread wakes up.
    grace_period_seconds:
        How long to wait for graceful stop before forcing os._exit(1).
        Defaults to 2x poll_interval_seconds.
    notifier:
        Optional TrainingNotifier to call on warning and stall detection.
    """

    def __init__(
        self,
        stall_timeout_minutes: float = 30.0,
        warn_fraction: float = _WARN_FRACTION,
        fail_on_stall: bool = False,
        poll_interval_seconds: float = _DEFAULT_POLL_S,
        grace_period_seconds: Optional[float] = None,
        notifier=None,
    ) -> None:
        self._timeout_s = stall_timeout_minutes * 60.0
        self._warn_s = self._timeout_s * warn_fraction
        self._fail = fail_on_stall
        self._poll = poll_interval_seconds
        self._grace_s = (
            grace_period_seconds
            if grace_period_seconds is not None
            else poll_interval_seconds * 2.0
        )
        self._notifier = notifier
        self._hb = _Heartbeat()
        self._thread: Optional[threading.Thread] = None

    @property
    def callback(self) -> WatchdogCallback:
        """Return the TrainerCallback to register with SFTTrainer."""
        return WatchdogCallback(self._hb)

    def start(self) -> None:
        """Start the watchdog daemon thread. Call just before trainer.train()."""
        self._hb.beat()
        self._thread = threading.Thread(
            target=self._run,
            name="toolcalllm-watchdog",
            daemon=True,
        )
        self._thread.start()
        log.info(
            "[Watchdog] Started  stall_timeout=%.0f min  fail_on_stall=%s  grace=%.0f s",
            self._timeout_s / 60,
            self._fail,
            self._grace_s,
        )

    def stop(self) -> None:
        """Signal the watchdog to exit. Call in a finally block after training."""
        self._hb.mark_stopped()

    def _run(self) -> None:
        warned = False
        stall_signaled = False
        phase2_deadline: Optional[float] = None

        while True:
            time.sleep(self._poll)
            last, stopped = self._hb.snapshot()

            if stopped:
                log.debug("[Watchdog] Stopped cleanly.")
                return

            # --- Phase 2: forced exit after grace period ---
            if phase2_deadline is not None:
                _, stopped = self._hb.snapshot()
                if stopped:
                    log.info("[Watchdog] Graceful stop succeeded.")
                    return
                if time.monotonic() >= phase2_deadline:
                    log.critical(
                        "[Watchdog] Training did not stop within %.0f s grace period — "
                        "flushing logs and calling os._exit(1)",
                        self._grace_s,
                    )
                    _flush_logs()
                    os._exit(1)
                continue  # keep polling during grace window

            elapsed = time.monotonic() - last
            elapsed_min = elapsed / 60.0

            # --- Warning threshold ---
            if not warned and elapsed >= self._warn_s:
                log.warning(
                    "[Watchdog] No training activity detected for %.0f minutes",
                    elapsed_min,
                )
                if self._notifier is not None:
                    try:
                        self._notifier.send_watchdog_warning(elapsed_min)
                    except Exception:
                        pass
                warned = True

            # --- Stall threshold — Phase 1 ---
            if not stall_signaled and elapsed >= self._timeout_s:
                log.error("[Watchdog] Training appears stalled")
                log.error("[Watchdog] Last activity: %.0f minutes ago", elapsed_min)
                if self._notifier is not None:
                    try:
                        self._notifier.send_stall(elapsed_min)
                    except Exception:
                        pass

                stall_signaled = True

                if not self._fail:
                    return  # fail_on_stall=false: log and exit cleanly

                # fail_on_stall=true: attempt graceful stop first
                self._hb.stall_event.set()
                phase2_deadline = time.monotonic() + self._grace_s
                log.warning(
                    "[Watchdog] Graceful stop signaled via should_training_stop. "
                    "Force exit in %.0f s if training is frozen.",
                    self._grace_s,
                )


def _flush_logs() -> None:
    """Best-effort flush of all Python logging handlers before a forced exit."""
    for handler in logging.root.handlers:
        try:
            handler.flush()
        except Exception:
            pass
    for logger in logging.Logger.manager.loggerDict.values():
        if isinstance(logger, logging.Logger):
            for handler in logger.handlers:
                try:
                    handler.flush()
                except Exception:
                    pass
