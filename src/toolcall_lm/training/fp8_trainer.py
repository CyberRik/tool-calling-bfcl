"""FP8-enabled SFTTrainer using NVIDIA Transformer Engine.

Wraps compute_loss in te.fp8_autocast so only te.Linear layers participate in FP8;
all other operations (attention, norms, LoRA adapters) remain in BF16.
Lazy import of transformer_engine means this file can be imported without TE installed -
the BF16 path in trainer.py never touches this module.
"""

from __future__ import annotations

import time
import logging
from typing import Any

from transformers import TrainerCallback
from trl import SFTTrainer

log = logging.getLogger(__name__)


class FP8StepTimerCallback(TrainerCallback):
    """Logs per-step wall time and estimated tokens/sec for FP8 runs.

    Registered as a callback so it is dispatched by the Trainer's callback
    handler (on_step_begin / on_step_end). Defining on_step_end directly on a
    Trainer subclass does NOT work - the callback handler only dispatches to
    registered TrainerCallback instances.
    """

    def __init__(self, max_length: int = 8192) -> None:
        self._step_start: float = 0.0
        self._max_length = max_length

    def on_step_begin(self, args, state, control, **kwargs):
        self._step_start = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        elapsed = time.perf_counter() - self._step_start
        if state.global_step % args.logging_steps == 0 and elapsed > 0:
            tokens = (
                args.per_device_train_batch_size
                * args.gradient_accumulation_steps
                * self._max_length
            )
            log.info(
                "step=%d  step_time=%.2fs  tokens/sec=%.0f",
                state.global_step,
                elapsed,
                tokens / elapsed,
            )


class FP8SFTTrainer(SFTTrainer):
    """SFTTrainer subclass that wraps forward passes with fp8_autocast."""

    def __init__(self, cfg: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._fp8_cfg = getattr(cfg, "fp8", None)
        self._fp8_recipe = self._build_recipe()

        max_len = getattr(self.args, "max_length", None) or 8192
        self.add_callback(FP8StepTimerCallback(max_length=max_len))

        log.info(
            "FP8SFTTrainer initialised - format=%s margin=%d interval=%d",
            getattr(self._fp8_cfg, "fp8_format", "HYBRID"),
            getattr(self._fp8_cfg, "margin", 0),
            getattr(self._fp8_cfg, "interval", 1),
        )

    def _build_recipe(self):
        from transformer_engine.common.recipe import DelayedScaling, Format

        fmt_name = getattr(self._fp8_cfg, "fp8_format", "HYBRID").upper()
        fmt = Format[fmt_name]
        return DelayedScaling(
            margin=getattr(self._fp8_cfg, "margin", 0),
            interval=getattr(self._fp8_cfg, "interval", 1),
            fp8_format=fmt,
            amax_history_len=getattr(self._fp8_cfg, "amax_history_len", 16),
            amax_compute_algo=getattr(self._fp8_cfg, "amax_compute_algo", "most_recent"),
        )

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        from transformer_engine.pytorch import fp8_autocast

        with fp8_autocast(enabled=True, fp8_recipe=self._fp8_recipe):
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
