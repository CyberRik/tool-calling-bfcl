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

FA4 CUTE DSL API NOTES:
  The CuTe DSL kernels expose a minimal, evolving API.  We must NOT assume
  which optional kwargs (dropout_p, softmax_scale, window_size, …) exist.
  _probe_fa4_api() inspects both function signatures at patch time and caches
  the accepted parameter sets.  _filter_kwargs() then strips anything the
  kernel doesn't accept before every call, so a missing kwarg never crashes
  training again.  The probe also logs the exact signatures for diagnostics.

PEFT/LORA COMPATIBILITY:
  PEFT wraps q_proj/k_proj/v_proj/o_proj as Linear layers; it does not touch
  the attention dispatch function.  Class-level registration in
  ALL_ATTENTION_FUNCTIONS._global_mapping means all model instances, including
  PEFT-wrapped ones, route through FA4 automatically.
"""

from __future__ import annotations

import inspect
import logging
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level cache — populated by _probe_fa4_api() inside
# apply_fa4_monkeypatch().  Using None so any call before patching fails
# loudly instead of silently producing wrong results.
# ---------------------------------------------------------------------------
_FA4_PATCHED: bool = False
_FA4_DENSE_FUNC = None    # flash_attn_func   — padded path (B, S, H, D)
_FA4_VARLEN_FUNC = None   # flash_attn_varlen_func — unpadded path (T, H, D)
_FA4_DENSE_ACCEPTED: frozenset = frozenset()
_FA4_VARLEN_ACCEPTED: frozenset = frozenset()


def _probe_fa4_api() -> None:
    """Import flash_attn.cute, record function references, inspect signatures.

    Called once from apply_fa4_monkeypatch().  Caches everything at the
    module level so fa4_attention_forward never re-imports on the hot path.

    Two functions are located:
      flash_attn_func        — padded (B, S, H, D), no cu_seqlens
      flash_attn_varlen_func — unpadded (T, H, D) + cu_seqlens

    For each function the full parameter name set is stored in
    _FA4_{DENSE,VARLEN}_ACCEPTED.  The sentinel frozenset({"*"}) is used
    when the function accepts **kwargs (pass everything through).
    """
    global _FA4_DENSE_FUNC, _FA4_VARLEN_FUNC
    global _FA4_DENSE_ACCEPTED, _FA4_VARLEN_ACCEPTED

    try:
        from flash_attn.cute import flash_attn_func as dense_fn
    except ImportError as exc:
        raise ImportError(
            "flash_attn.cute is not importable.  "
            "Install flash-attn-4[cu13] on the DGX Spark host:\n"
            "  pip install flash-attn-4[cu13] --no-build-isolation"
        ) from exc

    # FA4 splits padded and varlen into two functions (same as FA2).
    # Try flash_attn.cute first; fall back to the top-level flash_attn
    # namespace which FA4 packages expose as a compat shim.
    try:
        from flash_attn.cute import flash_attn_varlen_func as varlen_fn
    except ImportError:
        try:
            from flash_attn import flash_attn_varlen_func as varlen_fn  # type: ignore
        except ImportError as exc2:
            raise ImportError(
                "Could not find flash_attn_varlen_func.  "
                "Tried flash_attn.cute and flash_attn (top-level).  "
                "Ensure flash-attn-4[cu13] is fully installed."
            ) from exc2

    _FA4_DENSE_FUNC = dense_fn
    _FA4_VARLEN_FUNC = varlen_fn

    def _accepted_params(fn) -> frozenset:
        sig = inspect.signature(fn)
        # If the function takes **kwargs it accepts any keyword argument.
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in sig.parameters.values()
        )
        if has_var_kw:
            return frozenset({"*"})
        return frozenset(sig.parameters.keys())

    _FA4_DENSE_ACCEPTED = _accepted_params(dense_fn)
    _FA4_VARLEN_ACCEPTED = _accepted_params(varlen_fn)

    log.info(
        "[FA4] flash_attn_func        accepted params: %s",
        sorted(_FA4_DENSE_ACCEPTED),
    )
    log.info(
        "[FA4] flash_attn_varlen_func accepted params: %s",
        sorted(_FA4_VARLEN_ACCEPTED),
    )


def _filter_kwargs(accepted: frozenset, **kwargs) -> dict:
    """Return only the kwargs present in `accepted`.

    If accepted == frozenset({"*"}) the function takes **kwargs and we pass
    everything.  Otherwise we silently drop unrecognised keys — each one
    that gets dropped is an optional FA2 kwarg (dropout_p, window_size, …)
    that this FA4 build doesn't expose.
    """
    if "*" in accepted:
        return kwargs
    filtered = {k: v for k, v in kwargs.items() if k in accepted}
    dropped = set(kwargs) - set(filtered)
    if dropped:
        # Log once per unique dropped-set so the user can see what FA4 ignores.
        log.debug("[FA4] kernel call dropped unsupported kwargs: %s", sorted(dropped))
    return filtered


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
        module: The Qwen3Attention module instance.
        query:  (B, num_heads,    S, head_dim) — post-RoPE, post-QK-Norm.
        key:    (B, num_kv_heads, S, head_dim) — post-RoPE, post-QK-Norm.
        value:  (B, num_kv_heads, S, head_dim) — post-projection.
        attention_mask: (B, S) bool | None.
            True  = real token.  False = padding.  None = no padding.
        dropout:  Attention dropout probability (0.0 during eval).
        scaling:  Softmax scale override; defaults to 1/sqrt(head_dim).
        sliding_window: Sliding-window size for Qwen3's sliding_attention
            layers, or None for full attention.

    Returns:
        attn_output: (B, S, num_heads, head_dim) — will be reshaped by caller.
        None: attention weights are never materialised.
    """
    if _FA4_DENSE_FUNC is None or _FA4_VARLEN_FUNC is None:
        raise RuntimeError(
            "[FA4] apply_fa4_monkeypatch() was not called before the first "
            "forward pass.  Call it before AutoModelForCausalLM.from_pretrained()."
        )

    B, num_heads, S, head_dim = query.shape
    num_kv_heads = key.shape[1]

    # ------------------------------------------------------------------
    # dtype guard — PEFT/LoRA or gradient checkpointing can silently
    # upcast to float32.  FA4 on Blackwell requires bfloat16.
    # ------------------------------------------------------------------
    if query.dtype != torch.bfloat16:
        query = query.to(torch.bfloat16)
        key   = key.to(torch.bfloat16)
        value = value.to(torch.bfloat16)

    softmax_scale = scaling if scaling is not None else (head_dim ** -0.5)

    # Transpose: (B, heads, S, D) → (B, S, heads, D).
    q = query.transpose(1, 2)  # (B, S, num_heads, head_dim)
    k = key.transpose(1, 2)    # (B, S, num_kv_heads, head_dim)
    v = value.transpose(1, 2)  # (B, S, num_kv_heads, head_dim)

    # Sliding-window convention: (left, right), -1 = no limit.
    window_size: tuple[int, int] = (
        (sliding_window, -1) if sliding_window is not None else (-1, -1)
    )

    if attention_mask is not None:
        attn_output = _fa4_varlen(
            q, k, v,
            attention_mask=attention_mask,
            B=B, S=S,
            num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
            dropout=dropout,
            softmax_scale=softmax_scale,
            window_size=window_size,
            training=module.training,
            query_ref=query,
        )
    else:
        attn_output = _fa4_dense(
            q, k, v,
            dropout=dropout,
            softmax_scale=softmax_scale,
            window_size=window_size,
            training=module.training,
        )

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
    query_ref: torch.Tensor,
) -> torch.Tensor:
    """Varlen path: strip padding, call FA4 varlen kernel, re-pad.

    attention_mask: (B, S) bool — True = real token, False = padding.
    Returns: (B, S, num_heads, head_dim).
    """
    # Build cu_seqlens from the 2D boolean padding mask.
    seqlens    = attention_mask.sum(-1, dtype=torch.int32)               # (B,)
    cu_seqlens = F.pad(seqlens.cumsum(0, dtype=torch.int32), (1, 0))     # (B+1,)
    max_seqlen = int(seqlens.max())

    # Flat indices of real (non-padding) tokens.
    indices = attention_mask.flatten().nonzero(as_tuple=False).squeeze(-1)  # (T,)

    # Unpad: (B, S, heads, D) → (B*S, heads, D) → select real → (T, heads, D)
    q_unpad = q.reshape(B * S, num_heads,    head_dim)[indices]
    k_unpad = k.reshape(B * S, num_kv_heads, head_dim)[indices]
    v_unpad = v.reshape(B * S, num_kv_heads, head_dim)[indices]

    # Build the full set of desired kwargs, then strip any the FA4 build
    # doesn't expose.  This handles FA4's evolving minimal API without
    # crashing on unrecognised argument names.
    desired_kwargs = dict(
        cu_seqlens_q  = cu_seqlens,
        cu_seqlens_k  = cu_seqlens,   # self-attn: Q and K share the same mask
        max_seqlen_q  = max_seqlen,
        max_seqlen_k  = max_seqlen,
        dropout_p     = dropout if training else 0.0,
        softmax_scale = softmax_scale,
        causal        = True,
        window_size   = window_size,
    )
    call_kwargs = _filter_kwargs(_FA4_VARLEN_ACCEPTED, **desired_kwargs)

    out_unpad = _FA4_VARLEN_FUNC(q_unpad, k_unpad, v_unpad, **call_kwargs)

    if isinstance(out_unpad, tuple):
        out_unpad = out_unpad[0]

    # Re-pad: scatter real-token outputs into a zero-filled (B*S, heads, D)
    # buffer, reshape to (B, S, heads, D).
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
) -> torch.Tensor:
    """Dense path: no padding, single FA4 call.

    q/k/v: (B, S, num_heads, head_dim).
    Returns: (B, S, num_heads, head_dim).
    """
    desired_kwargs = dict(
        dropout_p     = dropout if training else 0.0,
        softmax_scale = softmax_scale,
        causal        = True,
        window_size   = window_size,
    )
    call_kwargs = _filter_kwargs(_FA4_DENSE_ACCEPTED, **desired_kwargs)

    out = _FA4_DENSE_FUNC(q, k, v, **call_kwargs)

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
        setting attn_implementation="flash_attention_4" routes every layer
        to fa4_attention_forward.

    Patch 2 — ALL_MASK_ATTENTION_FUNCTIONS
        Controls what mask create_causal_mask() builds.  Without this the
        first model.forward() raises KeyError.  We reuse the FA2 handler:
        returns None (no padding) or (B, S) bool (padding present).

    Patch 3 — fau.lazy_import_flash_attention
        Called at PreTrainedModel.__init__ to preload the flash_attn package.
        Raises ValueError for unknown implementation names.  We bypass it for
        flash_attention_4 since our path never calls _flash_attention_forward.
    """
    global _FA4_PATCHED
    if _FA4_PATCHED:
        log.warning("[FA4] Monkeypatch already applied — skipping duplicate call")
        return

    # Probe the actual FA4 API first so signatures are logged before the
    # model starts loading (makes debugging easier).
    _probe_fa4_api()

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

        def _fa4_wrong_path(*args, **kwargs):
            raise RuntimeError(
                "[FA4 monkeypatch] _flash_attention_forward was called on the "
                "flash_attention_4 path.  This is a bug — fa4_attention_forward "
                "should be handling all attention computation."
            )

        def _noop_process_kwargs(**hf_kwargs) -> dict:
            return {}

        return (
            _fa4_wrong_path,   # flash_fn        (never called)
            _fa4_wrong_path,   # flash_varlen_fn (never called)
            fau._pad_input,    # pad_fn
            fau._unpad_input,  # unpad_fn
        ), _noop_process_kwargs

    fau.lazy_import_flash_attention = _patched_lazy_import
    log.info("[FA4] Patch 3/3: patched fau.lazy_import_flash_attention to bypass package check")

    _FA4_PATCHED = True
    log.info(
        "[FA4] Monkeypatch complete.  "
        "Call AutoModelForCausalLM.from_pretrained with "
        "attn_implementation='flash_attention_4'."
    )
