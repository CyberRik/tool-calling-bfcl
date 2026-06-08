"""Build PEFT LoraConfig + optional BitsAndBytesConfig from YAML.

These are the two pieces that determine the *parameter-efficient* part of
training:
  - LoraConfig: where adapters get inserted, what rank, etc.
  - BitsAndBytesConfig: 4-bit / 8-bit quant of the base weights (QLoRA).
"""

from __future__ import annotations

from typing import Any

from peft import LoraConfig, TaskType


def build_lora_config(lora_cfg: dict[str, Any]) -> LoraConfig:
    """Construct a PEFT LoraConfig from the YAML `lora:` block."""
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
        return BitsAndBytesConfig(**kwargs)
    if mode == "int8":
        return BitsAndBytesConfig(load_in_8bit=True)
    raise ValueError(f"Unknown quantization mode: {mode}")
