# Troubleshooting

DGX Spark is ARM64 (Grace + Blackwell). Many ML packages that are pip-installable
on x86 need a source build or a different wheel index on ARM. The notes below
catch the most common issues.

## CUDA / torch

The PyTorch wheels on PyPI are not the right ones for DGX Spark. Use the
NVIDIA-provided ARM CUDA wheel index:

```bash
pip install --index-url https://download.pytorch.org/whl/cu124 \
    torch torchvision torchaudio
```

Or use the DGX OS-bundled environment if it's already configured. Verify:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
```

Expected: `2.x.x  True  12.x`.

## bitsandbytes on ARM

The pip wheel may not work. Two options:

1. **Skip QLoRA.** Use `configs/train_lora_bf16.yaml` (no bitsandbytes needed).
   Qwen3-8B at BF16 + LoRA fits in <30 GB; DGX Spark has 128 GB unified memory.

2. **Build from source.** From a clean clone:

   ```bash
   git clone https://github.com/bitsandbytes-foundation/bitsandbytes.git
   cd bitsandbytes
   cmake -DCOMPUTE_BACKEND=cuda -S .
   make -j
   pip install .
   ```

Verify:

```bash
python -m bitsandbytes
```

If it prints "PyTorch settings found: ... CUDA SETUP: ... binary found" you're good.

## Windows: TRL `UnicodeDecodeError` (cp1252 / charmap)

TRL 1.4.x reads bundled ``.jinja`` chat templates at import time with
``Path.read_text()`` and no ``encoding=``. On Windows the default locale
encoding is often cp1252, which fails on UTF-8 characters in templates such as
``deepseekv3.jinja``.

**In this repo:** importing ``toolcall_lm`` patches ``Path.read_text`` to
default to UTF-8 on Windows before TRL loads. Training via
``python scripts/train.py`` is covered automatically.

**Bare ``import trl``** (no ToolCallLM import) still needs one of:

```powershell
$env:PYTHONUTF8 = "1"
python -c "from trl import SFTTrainer; print('OK')"
```

or:

```powershell
python -X utf8 -c "from trl import SFTTrainer; print('OK')"
```

``PYTHONUTF8`` must be set **before** starting Python (``.env`` via
``load_dotenv()`` is too late for the same process).

## flash-attn

Optional. If the import fails or the build doesn't work on ARM, leave
`attn_implementation: sdpa` in `base.yaml` and ignore. SDPA is fast enough
for our 8B-class workloads.

## "Processed file not found"

Run `python scripts/preprocess_data.py --config configs/base.yaml`.
It reads from `$DATA_DIR/train/raw/*.jsonl`. If you don't have any training
data yet, drop a few example rows in that directory in any of the three
accepted shapes (see `docs/DATA_FORMAT.md`).

## "BFCL data dir not found"

Run `bash scripts/download_bfcl.sh`. It expects `git` and ~200 MB free.

## "Pad token is None" warnings during training

The trainer copies EOS into `pad_token` automatically — those warnings can
be ignored. Only worry if loss stays NaN, in which case re-check the chat
template output (`python scripts/inspect_data.py`).

## Loss is NaN

Most common causes:
1. fp16 instead of bf16 with QLoRA — use bf16.
2. Gradient explosion — lower `max_grad_norm` to 0.3.
3. Bad data — re-run `inspect_data.py`, look for rows with empty messages.

## OOM during training

In order, try:
1. `gradient_checkpointing: true` (already on by default).
2. Lower `per_device_train_batch_size`, raise `gradient_accumulation_steps`
   so the effective batch stays the same.
3. Switch to `configs/train_qlora.yaml`.
4. Lower `max_seq_length` to 2048.

## OOM at inference

`merge_adapter: false` is the lighter mode. Also `dtype: bfloat16`.

## "I trained but my outputs look identical to the base model"

Likely the adapter isn't being loaded. Check:

- `configs/inference.yaml` -> `inference.adapter_path` points at the
  `final/` subdir of your run.
- Log messages from `InferenceEngine.__init__` should say
  `"Attaching adapter from: ..."`. If they don't, the path is wrong.
- The `final/` directory should contain `adapter_config.json` and
  `adapter_model.safetensors`.

## "RuntimeError: size mismatch" when loading adapter

This happens if the adapter was trained with a different vocabulary size than the
base model you are currently loading. Common causes:

1. **New special tokens.** If you added tokens (like a dedicated pad token)
   during training, the model embeddings were resized. You must load the
   tokenizer that includes these tokens *before* attaching the adapter so that
   the model is resized to match.
2. **Padding differences.** Training often pads the vocabulary to a multiple
   of 64 for speed. If inference loads the base model without this padding,
   the sizes won't match.

**Fix:** Ensure your inference code passes the `tokenizer` to `load_model_with_adapter`.
The `InferenceEngine` does this automatically. If you are using custom scripts,
follow the pattern in `engine.py`.

## API server returns 500 with "Generation failed"

Check the server logs — the underlying exception is logged with full
traceback. The most common cause is a malformed `tools` list in the
request; validate it conforms to the OpenAI shape.

## "I don't know if my changes helped"

Run `scripts/compare_runs.py` with two BFCL summary.json files. Green deltas
are wins, red deltas are regressions.
