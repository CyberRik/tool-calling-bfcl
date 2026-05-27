"""Custom TrainerCallbacks.

We add one callback: a clean per-step log printer that's easier to read than
the default. The HF Trainer's default log is fine but mixes engineer-noise
(grad_norm, learning_rate) with the bits you actually want at a glance.
"""

from __future__ import annotations

from transformers import TrainerCallback

from ..utils.logging import get_logger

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
