"""Merge a LoRA adapter into its base model and save the full checkpoint.

    python scripts/merge_adapter.py BASE ADAPTER OUTPUT [--resize-embeddings auto|always|never]

Embedding resize is the subtle part. Older adapters that added vocab rows store
embed_tokens / lm_head in `modules_to_save`; for those the base must be resized
to len(tokenizer) BEFORE the adapter is attached. The current Unsloth "Option B"
adapters (and the legacy BF16/QLoRA path) reuse <|endoftext|> as pad with no
modules_to_save, so the embeddings were never resized during training — resizing
at merge time would shrink the native base vocab (e.g. 151936 -> 151680) away
from what the frozen base used, corrupting the merge.

`--resize-embeddings auto` (default) inspects adapter_config.json and resizes
only when the adapter actually trained embedding rows. Use `always`/`never` to
override.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# Reuse training's resize logic so the merge reproduces the EXACT embedding
# size the adapter was trained against (len(tokenizer) padded to a multiple of
# 64), instead of a hard-coded magic number that can silently drift.
from toolcall_lm.training.tokenizer_setup import (
    adapter_needs_embedding_resize,
    resize_model_embeddings,
)


def _load_adapter_config(adapter_path: str) -> dict:
    cfg_path = Path(adapter_path) / "adapter_config.json"
    if not cfg_path.exists():
        # Not fatal: treat a missing config as "no embedding modules" so we fall
        # back to the safe no-resize behaviour rather than guessing.
        print(f"WARNING: {cfg_path} not found; assuming no embedding modules_to_save.")
        return {}
    with open(cfg_path, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", help="Base model path or Hub id (e.g. Qwen/Qwen3-8B)")
    ap.add_argument("adapter", help="LoRA adapter directory")
    ap.add_argument("output", help="Where to write the merged model")
    ap.add_argument(
        "--resize-embeddings",
        choices=["auto", "always", "never"],
        default="auto",
        help="auto: resize only if the adapter saved embedding modules (default).",
    )
    args = ap.parse_args()

    print(f"Loading tokenizer from {args.adapter}...")
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True)

    print(f"Loading base model from {args.base}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True
    )

    # Decide whether to resize. Default 'auto' inspects adapter_config.json so an
    # Option-B adapter (no modules_to_save) keeps the native base vocab.
    if args.resize_embeddings == "always":
        do_resize = True
        reason = "forced by --resize-embeddings always"
    elif args.resize_embeddings == "never":
        do_resize = False
        reason = "forced by --resize-embeddings never"
    else:
        adapter_cfg = _load_adapter_config(args.adapter)
        do_resize = adapter_needs_embedding_resize(adapter_cfg)
        reason = (
            "adapter saved embedding modules"
            if do_resize
            else "no embedding modules_to_save in adapter"
        )

    if do_resize:
        # Resize to match the adapter's tokenizer using the same
        # pad_to_multiple_of=64 that training used. Must happen BEFORE
        # PeftModel.from_pretrained so the base vocab dim matches the adapter
        # (and any saved embedding modules) on load.
        before = base_model.get_input_embeddings().weight.shape[0]
        resize_model_embeddings(base_model, tokenizer)
        after = base_model.get_input_embeddings().weight.shape[0]
        print(
            f"Resized token embeddings: {before} -> {after} "
            f"(len(tokenizer)={len(tokenizer)}; {reason})"
        )
    else:
        rows = base_model.get_input_embeddings().weight.shape[0]
        print(
            f"Skipping embedding resize ({reason}); keeping base vocab "
            f"rows={rows} (len(tokenizer)={len(tokenizer)})."
        )

    print(f"Loading adapter from {args.adapter}...")
    model = PeftModel.from_pretrained(base_model, args.adapter)

    print("Merging weights...")
    model = model.merge_and_unload()

    print(f"Saving merged model to {args.output}...")
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print("Done!")


if __name__ == "__main__":
    main()
