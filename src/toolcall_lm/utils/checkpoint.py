"""Adapter + tokenizer checkpoint helpers.

For LoRA training we only save the small adapter (and tokenizer); reloading
attaches it to a freshly-loaded base model. This keeps checkpoints tiny —
typically <500 MB regardless of base-model size.
"""

from __future__ import annotations

from pathlib import Path

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

from .logging import get_logger

log = get_logger(__name__)


def save_adapter(
    model: PeftModel, tokenizer, output_dir: str | Path
) -> Path:
    """Save the PEFT adapter weights + tokenizer to `output_dir`.

    We deliberately do NOT save the full model — that would defeat the
    purpose of LoRA. To get a merged full-precision model, use the
    `merge_and_save_full` helper below at the end of training.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)        # writes adapter_config.json + safetensors
    tokenizer.save_pretrained(output_dir)
    log.info("Saved adapter + tokenizer to %s", output_dir)
    return output_dir


def load_model_with_adapter(
    base_model_name: str,
    adapter_path: str | Path | None,
    torch_dtype="bfloat16",
    attn_implementation: str = "sdpa",
    device_map: str = "auto",
    trust_remote_code: bool = True,
    merge: bool = False,
    tokenizer=None,
):
    """Load base model and (optionally) attach a LoRA adapter.

    Args:
        base_model_name: HF identifier.
        adapter_path: path to a saved PEFT adapter, or None for base only.
        torch_dtype: "bfloat16" / "float16" / "float32" or a torch dtype.
        attn_implementation: "sdpa", "flash_attention_2", "eager".
        device_map: "auto" lets accelerate place layers across devices.
        merge: if True, merge LoRA weights into the base model and discard
            the adapter graph. Faster at inference, costs more memory at
            load time and prevents further LoRA training.
        tokenizer: if provided, resize the model embeddings to match the
            tokenizer's vocabulary size (padded to a multiple of 64).
            This is required if the adapter was trained with added tokens
            and used `modules_to_save` for embeddings.
    """
    import torch

    if isinstance(torch_dtype, str):
        torch_dtype = getattr(torch, torch_dtype)

    log.info("Loading base model: %s", base_model_name)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
    )

    if adapter_path is not None:
        if tokenizer is not None:
            # Match the training-time resize (multiple of 64).
            log.info("Resizing model embeddings to match tokenizer (%d tokens)", len(tokenizer))
            model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=64)

        log.info("Attaching adapter from: %s", adapter_path)
        model = PeftModel.from_pretrained(model, str(adapter_path))
        if merge:
            log.info("Merging adapter weights into base model")
            model = model.merge_and_unload()

    return model


def load_tokenizer(
    base_model_name: str,
    adapter_path: str | Path | None = None,
    padding_side: str = "left",
    trust_remote_code: bool = True,
):
    """Load the tokenizer from the adapter dir if present, else from the base.

    Loading from the adapter dir preserves any special-token additions you
    may have made during training. If the adapter dir wasn't saved with the
    tokenizer (e.g. older training runs), we silently fall back to base.
    """
    src = str(adapter_path) if adapter_path and Path(adapter_path).exists() else base_model_name
    tok = AutoTokenizer.from_pretrained(src, trust_remote_code=trust_remote_code)
    tok.padding_side = padding_side
    if tok.pad_token is None:
        # Most decoder-only LMs ship without a pad token. Reusing EOS is
        # the standard trick; the attention mask still distinguishes them.
        tok.pad_token = tok.eos_token
    return tok


def merge_and_save_full(
    base_model_name: str,
    adapter_path: str | Path,
    output_dir: str | Path,
    torch_dtype: str = "bfloat16",
) -> Path:
    """Merge LoRA into base and save the resulting full model.

    Use this when you want to deploy the model to vLLM or any runtime that
    doesn't speak PEFT. Output directory will be ~16 GB for Qwen3-8B.
    """
    tokenizer = load_tokenizer(base_model_name, adapter_path)
    model = load_model_with_adapter(
        base_model_name=base_model_name,
        adapter_path=adapter_path,
        torch_dtype=torch_dtype,
        device_map="cpu",            # do the merge on CPU to save GPU memory
        merge=True,
        tokenizer=tokenizer,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    log.info("Merged full model saved to %s", output_dir)
    return output_dir
