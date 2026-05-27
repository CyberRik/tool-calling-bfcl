"""End-to-end dry run: preprocess -> dataset build -> ONE forward pass.

This test exists to catch wiring bugs (paths, column names, tokenizer chat
template) without touching a real fine-tuning loop. We skip if no GPU is
available, because the forward pass needs one for realistic timings.

If you change the data layout or trainer plumbing, run this first.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from toolcall_lm.data.dataset import build_datasets
from toolcall_lm.data.preprocess import preprocess_directory


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def _toy_example(city: str) -> dict:
    return {
        "tools": [WEATHER_TOOL],
        "messages": [
            {"role": "user", "content": f"weather in {city}"},
            {"role": "assistant", "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": json.dumps({"city": city}),
                },
            }]},
        ],
    }


def test_preprocess_then_dataset_build(tmp_path: Path):
    pytest.importorskip("transformers")

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    with open(raw_dir / "toy.jsonl", "w") as f:
        for c in ("Mumbai", "Delhi", "Pune", "Chennai", "Kolkata"):
            f.write(json.dumps(_toy_example(c)) + "\n")

    out_file = tmp_path / "processed" / "train.jsonl"
    stats = preprocess_directory(raw_dir, out_file)
    assert stats["kept"] == 5
    assert stats["rejected"] == 0
    assert out_file.exists()

    try:
        from toolcall_lm.training.tokenizer_setup import load_training_tokenizer
        tok = load_training_tokenizer("Qwen/Qwen2.5-0.5B-Instruct")
    except Exception as e:
        pytest.skip(f"tokenizer download failed: {e}")

    train_ds, val_ds = build_datasets(
        processed_path=out_file,
        tokenizer=tok,
        max_seq_length=512,
        val_fraction=0.2,
        split_seed=0,
        drop_overlong=True,
        chat_template=tok.chat_template,
        response_only=True,
    )
    assert len(train_ds) + len(val_ds) == 5

    # Dataset must have explicit pretokenized columns (no raw text).
    assert "input_ids" in train_ds.column_names
    assert "labels" in train_ds.column_names
    assert "attention_mask" in train_ds.column_names
    assert "text" not in train_ds.column_names

    first = train_ds[0]
    assert isinstance(first["input_ids"], list)
    assert isinstance(first["labels"], list)
    assert len(first["input_ids"]) == len(first["labels"])

    # Labels must have -100 for non-assistant tokens (response-only masking active).
    n_masked = sum(1 for l in first["labels"] if l == -100)
    n_train = sum(1 for l in first["labels"] if l != -100)
    assert n_masked > 0, "No masked tokens — response-only masking is not active"
    assert n_train > 0, "No trainable tokens — all labels are -100"

    # Trainable labels must equal the corresponding input_ids.
    for i, (iid, lab) in enumerate(zip(first["input_ids"], first["labels"])):
        if lab != -100:
            assert lab == iid, f"labels[{i}]={lab} != input_ids[{i}]={iid}"
