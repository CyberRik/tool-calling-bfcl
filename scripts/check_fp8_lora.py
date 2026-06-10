"""Verify whether Accelerate's FP8 (TE) convert_model swapped LoRA adapters.

Run UNDER accelerate with the FP8 config so the same convert_model path the
trainer uses is exercised:

    accelerate launch --config_file configs/accelerate_fp8_te.yaml \
        scripts/check_fp8_lora.py --config configs/train_fp8.yaml

It loads the model exactly like trainer.py (base load -> LoRA attach), runs
accelerator.prepare(model), then reports the concrete module class of every
base_layer / lora_A / lora_B. If lora_A/lora_B print as `te.Linear` (rank 16 is
divisible by 16, so convert_model qualifies them), PEFT adapters were converted.
"""

from __future__ import annotations

import typer
import torch
from accelerate import Accelerator
from peft import get_peft_model
from transformers import AutoModelForCausalLM

from toolcall_lm.utils.config import apply_env_overrides, load_config
from toolcall_lm.training.lora_config import build_lora_config

app = typer.Typer(add_completion=False)


@app.command()
def main(config: str = typer.Option(..., "--config", "-c")):
    cfg = apply_env_overrides(load_config(config))

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        torch_dtype=getattr(torch, cfg.model.dtype),
        attn_implementation=cfg.model.get("attn_implementation", "sdpa"),
        trust_remote_code=cfg.model.trust_remote_code,
        device_map={"": 0},
    )
    model = get_peft_model(model, build_lora_config(dict(cfg.lora), quant_cfg={}))

    accelerator = Accelerator()
    print(f"[check] accelerator.mixed_precision = {accelerator.mixed_precision}")
    model = accelerator.prepare(model)

    seen = {"base_layer": set(), "lora_A": set(), "lora_B": set()}
    for name, module in model.named_modules():
        for key in seen:
            if name.endswith(key) or f".{key}." in name + ".":
                seen[key].add(type(module).__name__)

    print("\n[check] module classes after accelerator.prepare():")
    for key, classes in seen.items():
        print(f"  {key:11s}: {sorted(classes) or '(none found)'}")

    converted = any("Linear" in c and "te" in c.lower()
                    or c == "Linear" and "transformer_engine" in str(seen)
                    for c in seen["lora_A"] | seen["lora_B"])
    te_swapped = any("transformer_engine" in type(m).__module__
                     for n, m in model.named_modules()
                     if n.endswith(("lora_A.default", "lora_B.default")))
    print(f"\n[check] LoRA adapters converted to te.Linear: {te_swapped}")
    if te_swapped:
        print("[check] ACTION: adapters are FP8-converted. Either keep them BF16 by "
              "excluding from convert_model, or accept FP8 adapters after the 100-step run is green.")


if __name__ == "__main__":
    app()
