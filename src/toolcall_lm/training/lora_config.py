"""Build PEFT LoraConfig + optional BitsAndBytesConfig from YAML.

These are the two pieces that determine the *parameter-efficient* part of
training:
  - LoraConfig: where adapters get inserted, what rank, etc.
  - BitsAndBytesConfig: 4-bit / 8-bit quant of the base weights (QLoRA).
"""

from __future__ import annotations

import logging
from typing import Any

from peft import LoraConfig, TaskType

log = logging.getLogger(__name__)


def build_lora_config(
    lora_cfg: dict[str, Any],
    quant_cfg: dict[str, Any] | None = None,
) -> LoraConfig:
    """Construct a PEFT LoraConfig from the YAML ``lora:`` block.

    Args:
        lora_cfg: The YAML ``lora:`` section. All LoraConfig fields are
            forwarded verbatim. Short-names ``alpha`` and ``dropout`` are
            mapped to ``lora_alpha`` / ``lora_dropout``. Set
            ``use_dora: true`` to enable DoRA (Weight-Decomposed Low-Rank
            Adaptation, arxiv:2402.09353). Requires PEFT >= 0.12.0.
        quant_cfg: Optional YAML ``quantization:`` section. When provided,
            enables a compatibility check: if ``use_dora`` is active alongside
            a non-none quantization mode a warning is logged (DoRA + quantized
            base weights is experimental; merge accuracy may degrade).
    """
    import inspect
    valid_lora_keys = set(inspect.signature(LoraConfig.__init__).parameters.keys())
    
    kwargs: dict[str, Any] = {}
    
    # Map our custom short-names to HF LoraConfig keys
    mapping = {
        "alpha": "lora_alpha",
        "dropout": "lora_dropout",
    }
    
    for k, v in lora_cfg.items():
        mapped_k = mapping.get(k, k)
        
        if mapped_k in valid_lora_keys:
            if mapped_k == "target_modules" and isinstance(v, (list, tuple)):
                kwargs[mapped_k] = list(v)
            elif mapped_k == "modules_to_save" and isinstance(v, (list, tuple)):
                kwargs[mapped_k] = list(v)
            elif mapped_k == "task_type":
                kwargs[mapped_k] = TaskType[v]
            else:
                kwargs[mapped_k] = v
                
    # Ensure defaults are set if missing from config
    if "bias" not in kwargs:
        kwargs["bias"] = "none"
    if "task_type" not in kwargs:
        kwargs["task_type"] = TaskType["CAUSAL_LM"]

    # DoRA + quantization compatibility warning (non-blocking)
    if kwargs.get("use_dora"):
        quant_mode = (quant_cfg or {}).get("mode", "none")
        if quant_mode != "none":
            log.warning(
                "DoRA (use_dora=true) with quantization mode=%s is experimental. "
                "Merging and unloading a DoRA adapter on a quantized base may "
                "degrade weight accuracy. Set quantization.mode: none for a "
                "clean DoRA vs LoRA comparison.",
                quant_mode,
            )

    return LoraConfig(**kwargs)


def build_bnb_config(quant_cfg: dict[str, Any]):
    """Return a BitsAndBytesConfig, or None when quantization is disabled.

    We import bitsandbytes / its config class LAZILY because some DGX Spark
    setups don't have bitsandbytes available, and we don't want plain LoRA
    training to fail just because the import line at the top of this file
    crashes.
    """
    mode = quant_cfg.get("mode", "none")
    if mode == "none":
        return None

    # Lazy import — fail with a helpful message instead of ImportError.
    try:
        import torch
        from transformers import BitsAndBytesConfig
    except ImportError as e:
        raise RuntimeError(
            "Quantization requested but transformers/bitsandbytes import failed. "
            "Install bitsandbytes (see TROUBLESHOOTING.md for ARM notes), or set "
            "quantization.mode: none in your config."
        ) from e

    if mode == "nf4":
        kwargs: dict[str, Any] = {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": quant_cfg.get("double_quant", True),
            "bnb_4bit_compute_dtype": getattr(
                torch, quant_cfg.get("compute_dtype", "bfloat16")
            ),
        }
        if "quant_storage" in quant_cfg:
            kwargs["bnb_4bit_quant_storage"] = quant_cfg["quant_storage"]
        if "llm_int8_enable_fp32_cpu_offload" in quant_cfg:
            kwargs["llm_int8_enable_fp32_cpu_offload"] = quant_cfg["llm_int8_enable_fp32_cpu_offload"]
        return BitsAndBytesConfig(**kwargs)
    if mode == "int8":
        kwargs: dict[str, Any] = {
            "load_in_8bit": True,
        }
        if "llm_int8_enable_fp32_cpu_offload" in quant_cfg:
            kwargs["llm_int8_enable_fp32_cpu_offload"] = quant_cfg["llm_int8_enable_fp32_cpu_offload"]
        return BitsAndBytesConfig(**kwargs)
    raise ValueError(f"Unknown quantization mode: {mode}")
