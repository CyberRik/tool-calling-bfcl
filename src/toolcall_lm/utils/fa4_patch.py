"""FlashAttention-4 monkeypatch for Qwen3 on Transformers 4.57.6+.

ARCHITECTURE NOTE (verified 2026-06-04, transformers 4.57.6):
  Transformers 4.57.6 eliminated per-implementation attention subclasses
  (e.g. Qwen3FlashAttention2). There is now a single Qwen3Attention class that
  dispatches through a global registry:

      ALL_ATTENTION_FUNCTIONS[config._attn_implementation](module, q, k, v, mask, ...)

  Three separate registries must be updated before the model is constructed:

    1. ALL_ATTENTION_FUNCTIONS  — routes the actual attention computation.
    2. ALL_MASK_ATTENTION_FUNCTIONS — controls the mask format built by
       create_causal_mask() and passed down to every decoder layer.
    3. lazy_import_flash_attention — called at model __init__ to preload the
       flash_attn package; raises ValueError for unrecognised implementation
       names.  We short-circuit it because our path is self-contained.

TENSOR CONTRACT (verified by tracing a real forward pass):
  The attention_interface callable receives inputs that have already been
  processed by Qwen3Attention.forward:
    - q_proj, k_proj, v_proj applied (includes LoRA adapters transparently)
    - q_norm, k_norm (per-head QK-RMSNorm) applied
    - transposed to (B, num_heads, S, head_dim) layout
    - apply_rotary_pos_emb applied
  → Do NOT apply RoPE or QK-Norm inside this function.

  The attention_interface must return:
    (attn_output, attn_weights)
  where attn_output is (B, S, num_heads, head_dim).
  Qwen3Attention.forward then does: attn_output.reshape(*input_shape, -1).

MASK CONTRACT (verified by tracing create_causal_mask with FA2 handler):
  When the batch contains padding (DataCollatorForSeq2Seq with padding=True):
    attention_mask: (B, S) bool  — True = real token, False = padding
  When no padding token exists in the batch:
    attention_mask: None  — FA4 handles full-sequence causality via causal=True

PEFT/LORA COMPATIBILITY:
  PEFT wraps q_proj/k_proj/v_proj/o_proj as Linear layers; it does not touch
  the attention dispatch function.  Class-level registration in
  ALL_ATTENTION_FUNCTIONS._global_mapping means all model instances, including
  PEFT-wrapped ones, route through FA4 automatically.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)

# Guard: apply_fa4_monkeypatch() is idempotent.
_FA4_PATCHED: bool = False


# ---------------------------------------------------------------------------
# Core attention function — registered as "flash_attention_4" handler
# ---------------------------------------------------------------------------

def fa4_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    sliding_window: Optional[int] = None,
    **kwargs,
) -> Tuple[torch.Tensor, None]:
    """FA4 varlen attention interface, matching ALL_ATTENTION_FUNCTIONS signature.

    Args:
        module: The Qwen3Attention module instance.  Used for .training flag
            and module-level attributes (num_key_value_groups, scaling).
        query:  (B, num_heads,    S, head_dim) — post-RoPE, post-QK-Norm.
        key:    (B, num_kv_heads, S, head_dim) — post-RoPE, post-QK-Norm.
        value:  (B, num_kv_heads, S, head_dim) — post-projection.
        attention_mask: (B, S) bool | None.
            True  = real token (attend to it).
            False = padding token (skip it).
            None  = no padding in this batch (flash_attention_mask short-circuits).
        dropout:  Attention dropout probability (0.0 during eval).
        scaling:  Softmax scale override; defaults to 1/sqrt(head_dim).
        sliding_window: Sliding-window size for Qwen3's sliding_attention layers,
            or None for full attention.  Passed to FA4 as window_size=(w, -1).

    Returns:
        attn_output: (B, S, num_heads, head_dim) — will be reshaped by caller.
        None: attention weights are never materialised.
    """
    try:
        from flash_attn.cute import flash_attn_func
    except ImportError as exc:
        raise ImportError(
            "flash_attn.cute is not importable.  "
            "Install flash-attn-4[cu13] on the DGX Spark host:\n"
            "  pip install flash-attn-4[cu13] --no-build-isolation"
        ) from exc

    # FA4 splits padded and varlen paths into two separate functions,
    # matching the FA2 convention.  flash_attn_func handles the dense
    # (no-padding) case; flash_attn_varlen_func handles unpadded sequences
    # with cu_seqlens.  Try flash_attn.cute first, fall back to the
    # top-level flash_attn namespace (FA2-style compat layer).
    try:
        from flash_attn.cute import flash_attn_varlen_func
    except ImportError:
        try:
            from flash_attn import flash_attn_varlen_func  # type: ignore[no-redef]
        except ImportError as exc2:
            raise ImportError(
                "Could not find flash_attn_varlen_func.  "
                "Tried flash_attn.cute and flash_attn (top-level).  "
                "Ensure flash-attn-4[cu13] is fully installed."
            ) from exc2

    B, num_heads, S, head_dim = query.shape
    num_kv_heads = key.shape[1]

    # ------------------------------------------------------------------
    # dtype guard — PEFT's LoRA adapters or gradient checkpointing can
    # silently upcast activations to float32.  FA4 on Blackwell requires
    # bfloat16.  Cast here rather than asserting so training is resilient.
    # ------------------------------------------------------------------
    if query.dtype != torch.bfloat16:
        query = query.to(torch.bfloat16)
        key   = key.to(torch.bfloat16)
        value = value.to(torch.bfloat16)

    softmax_scale = scaling if scaling is not None else (head_dim ** -0.5)

    # Transpose: (B, heads, S, D) → (B, S, heads, D).
    # FA expects this layout for both the padded and varlen paths.
    q = query.transpose(1, 2)  # (B, S, num_heads, head_dim)
    k = key.transpose(1, 2)    # (B, S, num_kv_heads, head_dim)
    v = value.transpose(1, 2)  # (B, S, num_kv_heads, head_dim)

    # Sliding-window: FA convention is (left_window, right_window).
    # -1 means "no limit".  Full attention = (-1, -1).
    window_size: tuple[int, int] = (sliding_window, -1) if sliding_window is not None else (-1, -1)

    # ------------------------------------------------------------------
    # Branch on whether padding is present.
    # ------------------------------------------------------------------
    if attention_mask is not None:
        attn_output = _fa4_varlen(
            q, k, v,
            attention_mask=attention_mask,
            B=B, S=S, num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
            dropout=dropout,
            softmax_scale=softmax_scale,
            window_size=window_size,
            training=module.training,
            flash_attn_varlen_func=flash_attn_varlen_func,
            query_ref=query,  # for new_zeros device/dtype
        )
    else:
        attn_output = _fa4_dense(
            q, k, v,
            dropout=dropout,
            softmax_scale=softmax_scale,
            window_size=window_size,
            training=module.training,
            flash_attn_func=flash_attn_func,
        )

    # attn_output is (B, S, num_heads, head_dim).
    # Caller does: attn_output.reshape(*input_shape, -1) → (B, S, hidden_size).
    return attn_output, None


def _fa4_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attention_mask: torch.Tensor,
    B: int,
    S: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dropout: float,
    softmax_scale: float,
    window_size: tuple[int, int],
    training: bool,
    flash_attn_varlen_func,
    query_ref: torch.Tensor,
) -> torch.Tensor:
    """Varlen path: strip padding, call FA4 varlen kernel, re-pad.

    attention_mask: (B, S) bool — True = real token, False = padding.
    Returns: (B, S, num_heads, head_dim).
    """
    # Build cumulative sequence lengths from the 2D boolean padding mask.
    #
    # seqlens[i] = number of real (non-padding) tokens in batch item i.
    # cu_seqlens starts at 0 and accumulates: [0, L0, L0+L1, ..., total_real].
    seqlens    = attention_mask.sum(-1, dtype=torch.int32)               # (B,)
    cu_seqlens = F.pad(seqlens.cumsum(0, dtype=torch.int32), (1, 0))     # (B+1,)
    max_seqlen = int(seqlens.max())

    # Flat indices of real tokens in the (B*S,) space.
    # nonzero() returns shape (total_real, 1); squeeze to (total_real,).
    indices = attention_mask.flatten().nonzero(as_tuple=False).squeeze(-1)  # (T,)

    # Unpad: reshape (B, S, heads, D) → (B*S, heads, D), then index real tokens.
    # This is equivalent to flash_attn.bert_padding.unpad_input but dependency-free.
    q_unpad = q.reshape(B * S, num_heads,    head_dim)[indices]  # (T, num_heads, D)
    k_unpad = k.reshape(B * S, num_kv_heads, head_dim)[indices]  # (T, num_kv_heads, D)
    v_unpad = v.reshape(B * S, num_kv_heads, head_dim)[indices]  # (T, num_kv_heads, D)

    # FA4 varlen kernel (flash_attn_varlen_func, not flash_attn_func).
    # flash_attn_func is the padded entry point and does not accept cu_seqlens.
    # flash_attn_varlen_func takes (total_tokens, heads, D) + cu_seqlens.
    # GQA (num_heads != num_kv_heads) is handled natively — no repeat_kv needed.
    # cu_seqlens_q == cu_seqlens_k because this is self-attention.
    out_unpad = flash_attn_varlen_func(
        q_unpad,              # (T, num_heads, head_dim)
        k_unpad,              # (T, num_kv_heads, head_dim)
        v_unpad,              # (T, num_kv_heads, head_dim)
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen,
        max_seqlen_k=max_seqlen,
        dropout_p=dropout if training else 0.0,
        softmax_scale=softmax_scale,
        causal=True,
        window_size=window_size,
    )  # (T, num_heads, head_dim)

    # FA4 may return (out, softmax_lse) or similar; take only the primary tensor.
    if isinstance(out_unpad, tuple):
        out_unpad = out_unpad[0]

    # Re-pad: scatter real-token outputs back into a zero-filled (B*S, heads, D)
    # buffer, then reshape to (B, S, heads, D).  Padding positions stay zero —
    # the loss mask (-100 labels) ensures they never contribute to the gradient.
    out_buf = query_ref.new_zeros(B * S, num_heads, head_dim)
    out_buf[indices] = out_unpad.to(out_buf.dtype)

    return out_buf.reshape(B, S, num_heads, head_dim)


def _fa4_dense(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    dropout: float,
    softmax_scale: float,
    window_size: tuple[int, int],
    training: bool,
    flash_attn_func,
) -> torch.Tensor:
    """Dense path: no padding in batch, single FA4 call.

    q/k/v: (B, S, num_heads, head_dim).
    Returns: (B, S, num_heads, head_dim).
    """
    out = flash_attn_func(
        q, k, v,
        dropout_p=dropout if training else 0.0,
        softmax_scale=softmax_scale,
        causal=True,
        window_size=window_size,
    )  # (B, S, num_heads, head_dim)

    if isinstance(out, tuple):
        out = out[0]

    return out


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def apply_fa4_monkeypatch() -> None:
    """Register flash_attention_4 in all required HF registries.

    Must be called BEFORE AutoModelForCausalLM.from_pretrained().
    Safe to call multiple times (idempotent via _FA4_PATCHED guard).

    Three patches (all verified against transformers 4.57.6):

    Patch 1 — ALL_ATTENTION_FUNCTIONS
        The dispatch registry in Qwen3Attention.forward.  Once registered,
        setting attn_implementation="flash_attention_4" on the model config
        routes every attention layer to fa4_attention_forward.

    Patch 2 — ALL_MASK_ATTENTION_FUNCTIONS
        Controls what mask format create_causal_mask() builds and passes to
        decoder layers.  Without this, the very first model.forward() call
        raises KeyError on the implementation name.
        We reuse the flash_attention_2 handler: it returns None (fully packed
        batch, no padding) or a (B, S) bool mask (padding present), which is
        exactly what _fa4_varlen expects.

    Patch 3 — fau.lazy_import_flash_attention
        Called during PreTrainedModel.__init__ (force_import=True) to preload
        the flash_attn package.  It raises ValueError for any name it doesn't
        recognise as a known kernel or package.
        We replace it with a wrapper that short-circuits for flash_attention_4,
        returning inert stubs.  Our fa4_attention_forward never calls
        _flash_attention_forward, so these stubs are never invoked in normal
        operation; they raise RuntimeError immediately if they ever are, making
        any regression obviously loud.
    """
    global _FA4_PATCHED
    if _FA4_PATCHED:
        log.warning("[FA4] Monkeypatch already applied — skipping duplicate call")
        return

    import transformers.modeling_flash_attention_utils as fau
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

    # ------------------------------------------------------------------
    # Patch 1: Attention dispatch registry
    # ------------------------------------------------------------------
    ALL_ATTENTION_FUNCTIONS.register("flash_attention_4", fa4_attention_forward)
    log.info("[FA4] Patch 1/3: fa4_attention_forward registered in ALL_ATTENTION_FUNCTIONS")

    # ------------------------------------------------------------------
    # Patch 2: Mask creation registry
    # ------------------------------------------------------------------
    # flash_attention_2's mask handler (flash_attention_mask) returns:
    #   None            when attention_mask.all() — fully packed, no padding
    #   (B, S) bool     sliced to kv_length — padding present
    # This is the exact format our varlen path branches on.
    fa2_mask_handler = ALL_MASK_ATTENTION_FUNCTIONS["flash_attention_2"]
    ALL_MASK_ATTENTION_FUNCTIONS.register("flash_attention_4", fa2_mask_handler)
    log.info("[FA4] Patch 2/3: registered in ALL_MASK_ATTENTION_FUNCTIONS (FA2 mask handler reused)")

    # ------------------------------------------------------------------
    # Patch 3: lazy_import_flash_attention bypass
    # ------------------------------------------------------------------
    _orig_lazy_import = fau.lazy_import_flash_attention

    def _patched_lazy_import(implementation: str, force_import: bool = False):
        if implementation != "flash_attention_4":
            return _orig_lazy_import(implementation, force_import)

        # fa4_attention_forward is self-contained; _flash_attention_forward is
        # never called on this path.  Return loud stubs so any accidental
        # routing through the old path is immediately visible.
        def _fa4_wrong_path(*args, **kwargs):
            raise RuntimeError(
                "[FA4 monkeypatch] _flash_attention_forward was called on the "
                "flash_attention_4 path.  This is a bug — fa4_attention_forward "
                "should be handling all attention computation."
            )

        # _lazy_define_process_function inspects the varlen stub's signature to
        # decide which kwargs to forward.  We bypass it entirely by returning our
        # own no-op process-kwargs function, which matches the expected callable
        # contract: (**hf_kwargs) → dict[str, Any] of fa-kernel kwargs.
        def _noop_process_kwargs(**hf_kwargs) -> dict:
            return {}

        return (
            _fa4_wrong_path,   # flash_fn        (never called)
            _fa4_wrong_path,   # flash_varlen_fn (never called)
            fau._pad_input,    # pad_fn          (transformers built-in, safe fallback)
            fau._unpad_input,  # unpad_fn        (transformers built-in, safe fallback)
        ), _noop_process_kwargs

    fau.lazy_import_flash_attention = _patched_lazy_import
    log.info("[FA4] Patch 3/3: patched fau.lazy_import_flash_attention to bypass package check")

    _FA4_PATCHED = True
    log.info(
        "[FA4] Monkeypatch complete.  "
        "Call AutoModelForCausalLM.from_pretrained with "
        "attn_implementation='flash_attention_4'."
    )
