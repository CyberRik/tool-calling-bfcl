"""Custom TrainerCallbacks.

We add two callbacks:
  CleanLogCallback     — clean per-step log line replacing the HF default noise.
  OverfitSanityCallback — tracks initial/final loss in overfit mode; warns if
                          the loss does not converge near zero, which indicates
                          a masking, tokenizer, or DataCollator bug.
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
