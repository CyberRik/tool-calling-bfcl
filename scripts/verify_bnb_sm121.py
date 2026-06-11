"""Blocker 4 — bitsandbytes SM121 (GB10 / DGX Spark) verification.

RUN THIS ON THE GB10 BOX (it requires a CUDA GPU; it is a no-op on CPU hosts).

DETERMINATION (from bitsandbytes' official install matrix, 2026-06):
    Linux aarch64, CUDA 12.8-13.0 wheels target:
        sm75, sm80, sm90, sm100, sm110, sm120, sm121   <-- GB10 is sm_121
    Linux aarch64, CUDA 11.8-12.6 wheels target sm75/80/90 ONLY (NO sm_121).

    => Use bitsandbytes >= 0.49.0 (latest stable). It (a) ships the sm_121
       aarch64-sbsa cubins when built against CUDA 12.8-13.0, (b) clears
       Unsloth's `!=0.46.0,!=0.48.0` exclusion, and (c) contains the 0.48.x
       regression fixes (int8 device-move, blockwise-index, offload).
       Plain `pip install -U bitsandbytes` on the GB10 (CUDA 13) host pulls
       the correct sbsa/CUDA-13 wheel. DGX Spark is server-class sbsa ARM, so
       the standard wheel applies (the Jetson/L4T source-build caveat does NOT).

This script proves the installed wheel actually executes a 4-bit GEMM on the
GB10 GPU — i.e. that sm_121 cubins are present and load — by quantizing and
running a forward pass of a small Qwen3 model in NF4. No training, no Unsloth.

    python scripts/verify_bnb_sm121.py            # uses Qwen/Qwen3-0.6B
    python scripts/verify_bnb_sm121.py --model Qwen/Qwen3-8B
"""

from __future__ import annotations

import argparse
import sys


def _section(title: str) -> None:
    print("\n" + "=" * 64)
    print(f"  {title}")
    print("=" * 64)


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify bitsandbytes NF4 on GB10 sm_121.")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="Small model to NF4-load")
    args = ap.parse_args()

    checks: list[tuple[str, bool, str]] = []

    # 1. torch + device --------------------------------------------------------
    _section("1. torch / CUDA device")
    import torch

    has_cuda = torch.cuda.is_available()
    print(f"  torch        : {torch.__version__}")
    print(f"  cuda built   : {torch.version.cuda}")
    print(f"  cuda runtime : {has_cuda}")
    if not has_cuda:
        print("\n  ABORT: no CUDA device. Run this on the GB10 box, not a CPU host.")
        sys.exit(2)
    cap = torch.cuda.get_device_capability(0)
    name = torch.cuda.get_device_name(0)
    cap_str = f"sm_{cap[0]}{cap[1]}"
    print(f"  device       : {name}")
    print(f"  capability   : {cap_str}  (GB10 expected sm_121)")
    checks.append(("CUDA device present", True, name))
    checks.append((f"compute capability {cap_str}", cap == (12, 1),
                   "GB10 sm_121" if cap == (12, 1) else f"got {cap_str}, expected sm_121"))

    # 2. bitsandbytes import + version + binary -------------------------------
    _section("2. bitsandbytes import / version / binary")
    import bitsandbytes as bnb

    ver = getattr(bnb, "__version__", "unknown")
    print(f"  bitsandbytes : {ver}")
    blacklisted = ver in {"0.46.0", "0.48.0"}
    ok_ver = (not blacklisted) and ver != "unknown"
    print(f"  blacklisted by Unsloth (0.46.0/0.48.0): {blacklisted}")
    # Best-effort: where the compiled binary lives + which CUDA it targets.
    try:
        import bitsandbytes.cextension as cext  # noqa
        lib = getattr(cext, "BNB_BACKEND", None) or getattr(cext, "lib", None)
        print(f"  cext backend : {lib}")
    except Exception as e:  # pragma: no cover
        print(f"  cext backend : (could not introspect: {e})")
    checks.append((f"bitsandbytes version {ver} not blacklisted", ok_ver,
                   "use >=0.49.0" if not ok_ver else "ok"))

    # 3. NF4 4-bit load + forward (the real sm_121 kernel test) ---------------
    _section("3. NF4 quantized load + forward (exercises sm_121 4-bit GEMM)")
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    print(f"  loading {args.model} in NF4 ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_cfg,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    n_4bit = sum(1 for _, m in model.named_modules()
                 if m.__class__.__name__ in {"Linear4bit", "Params4bit"})
    print(f"  Linear4bit modules present: {n_4bit > 0} (count~{n_4bit})")

    ids = tok("Call a weather tool for Tokyo.", return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model(**ids)
    forward_ok = bool(out.logits.shape[-1] > 0) and torch.isfinite(out.logits).all().item()
    print(f"  forward logits shape: {tuple(out.logits.shape)}  finite={forward_ok}")
    vram = torch.cuda.max_memory_allocated() / 1e9
    print(f"  peak VRAM during NF4 forward: {vram:.2f} GB")
    checks.append(("NF4 4-bit forward runs (sm_121 kernels load)", forward_ok,
                   f"{tuple(out.logits.shape)}"))

    # Summary -----------------------------------------------------------------
    _section("SUMMARY")
    allok = True
    for label, ok, detail in checks:
        allok = allok and ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:48s} {detail}")
    print("\n  RESULT:", "ALL PASS — bnb NF4 works on this GPU" if allok else "FAIL — see above")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
