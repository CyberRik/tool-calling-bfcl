"""Standalone performance-audit microbenchmark for ToolCallLM on DGX Spark (GB10).

Isolates ONE variable at a time (quantization, gradient checkpointing, batch,
seq) inside a single harness so kernels / attention / optimizer / masking are
held identical. Run ONE config per process (fresh container) so peak unified
memory is measured cleanly — NVML is blind on GB10, so we sample /proc/meminfo.

Usage (inside the toolcall-unsloth container):
    python scripts/perf_audit_bench.py \
        --model /home/team-a/Desktop/qwen3 \
        --quant nf4 --gc true --batch 4 --seq 8192 \
        --warmup 3 --timed 6 --out runtime/perf_audit.jsonl --tag nf4_gc_b4

Reports median forward+backward+step seconds, tokens/sec (batch*seq/step),
and peak host (unified) memory = MemTotal - min(MemAvailable) sampled @5Hz.
"""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
from pathlib import Path

# NOTE: unsloth is imported lazily inside main() only for --engine unsloth, so
# the plain-HF BF16 path does not trigger Unsloth's transformers patching (which
# gates on torchao>=0.16 and fails on the production image's torchao 0.14).
import torch

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]


def _meminfo_kb(key: str) -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith(key):
                return int(line.split()[1])
    return -1


class MemSampler(threading.Thread):
    """Tracks min MemAvailable (-> peak usage) AND hard-aborts before the box
    hangs. On GB10 CPU+GPU share one pool, so an OOM does NOT raise a Python
    error — it freezes the whole host (the unified-mem hang class). We bail with
    os._exit() while a few GiB remain so the process dies instead of the box.
    """

    def __init__(self, interval: float = 0.2, floor_gib: float = 6.0):
        super().__init__(daemon=True)
        self.interval = interval
        self.floor_kb = int(floor_gib * 1024 * 1024)
        self._run = True
        self.min_avail = _meminfo_kb("MemAvailable")
        self.aborted = False

    def run(self):
        import os
        while self._run:
            a = _meminfo_kb("MemAvailable")
            if 0 < a < self.min_avail:
                self.min_avail = a
            if 0 < a < self.floor_kb:
                self.aborted = True
                print(f"MEMGUARD abort: MemAvailable={a/1024/1024:.1f} GiB "
                      f"< floor; killing process to protect the host.", flush=True)
                os._exit(75)  # EX_TEMPFAIL — distinct from OOM-killer / hang
            time.sleep(self.interval)

    def stop(self):
        self._run = False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/team-a/Desktop/qwen3")
    ap.add_argument("--quant", choices=["nf4", "bf16"], required=True)
    ap.add_argument("--engine", choices=["unsloth", "hf"], default="unsloth",
                    help="hf = plain transformers+PEFT (BF16 fallback; avoids "
                         "Unsloth's torchao gate on the 16-bit load path).")
    ap.add_argument("--gc", choices=["unsloth", "true", "false"], default="true")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=8192)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--timed", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--attn", default="flash_attention_2")
    ap.add_argument("--out", default="runtime/perf_audit.jsonl")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    mem_total_kb = _meminfo_kb("MemTotal")
    avail_start_kb = _meminfo_kb("MemAvailable")
    sampler = MemSampler()
    sampler.start()

    torch.manual_seed(42)

    gc_val = {"true": True, "false": False, "unsloth": "unsloth"}[args.gc]

    t_load0 = time.time()
    if args.engine == "unsloth":
        import unsloth  # noqa: F401  (patches transformers/trl on import)
        from unsloth import FastLanguageModel
        load_kwargs = dict(
            model_name=args.model, max_seq_length=args.seq,
            full_finetuning=False, device_map={"": 0},
            attn_implementation=args.attn,
        )
        if args.quant == "nf4":
            load_kwargs.update(load_in_4bit=True, dtype=None)
        else:
            load_kwargs.update(load_in_4bit=False, dtype=torch.bfloat16)
        model, tokenizer = FastLanguageModel.from_pretrained(**load_kwargs)
        model = FastLanguageModel.get_peft_model(
            model, r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            target_modules=TARGET_MODULES,
            use_gradient_checkpointing=gc_val, random_state=42,
        )
    else:  # plain HF transformers + PEFT (BF16 fallback)
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        hf_kwargs = dict(torch_dtype=torch.bfloat16, attn_implementation=args.attn,
                         device_map={"": 0}, trust_remote_code=True)
        if args.quant == "nf4":
            hf_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(args.model, **hf_kwargs)
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            target_modules=TARGET_MODULES, task_type="CAUSAL_LM"))
        if gc_val:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    load_s = time.time() - t_load0

    avail_after_load_kb = _meminfo_kb("MemAvailable")

    # Fixed-shape synthetic batch: worst-case full-length compute, fully
    # reproducible, isolates compute from dataloader/padding effects.
    vocab = int(model.config.vocab_size)
    ids = torch.randint(0, vocab, (args.batch, args.seq), device="cuda")
    attn = torch.ones_like(ids)
    labels = ids.clone()

    from bitsandbytes.optim import AdamW8bit
    opt = AdamW8bit([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    def step() -> float:
        torch.cuda.synchronize()
        t0 = time.time()
        out = model(input_ids=ids, attention_mask=attn, labels=labels)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        return time.time() - t0

    for _ in range(args.warmup):
        step()
    times = [step() for _ in range(args.timed)]

    sampler.stop()
    time.sleep(0.3)
    min_avail_kb = sampler.min_avail

    med = statistics.median(times)
    toks = args.batch * args.seq
    result = {
        "tag": args.tag,
        "engine": args.engine,
        "quant": args.quant,
        "gc": args.gc,
        "batch": args.batch,
        "seq": args.seq,
        "attn": args.attn,
        "load_s": round(load_s, 1),
        "step_s_median": round(med, 3),
        "step_s_min": round(min(times), 3),
        "step_s_max": round(max(times), 3),
        "tokens_per_step": toks,
        "tokens_per_s": round(toks / med, 1),
        "peak_mem_gib": round((mem_total_kb - min_avail_kb) / 1024 / 1024, 1),
        "model_mem_gib": round((avail_start_kb - avail_after_load_kb) / 1024 / 1024, 1),
        "mem_total_gib": round(mem_total_kb / 1024 / 1024, 1),
        "raw_times": [round(t, 3) for t in times],
    }
    print("RESULT " + json.dumps(result))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
