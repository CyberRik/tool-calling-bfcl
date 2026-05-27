"""Token-level investigation of Qwen3 chat templates and assistant masking.

Run: python scripts/investigate_qwen3_masking.py [--model Qwen/Qwen3-8B]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# UTF-8 on Windows (TRL chat template files contain non-ASCII)
os.environ.setdefault("PYTHONUTF8", "1")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from toolcall_lm.data.masking_examples import (  # noqa: E402
    EXAMPLE_ASSISTANT_REFUSAL,
    EXAMPLE_ASSISTANT_TEXT,
    EXAMPLE_MULTI_TURN_TOOLS,
    EXAMPLE_SINGLE_TOOL_CALL,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    try:
        from trl.chat_template_utils import get_training_chat_template, qwen3_chat_template
    except ImportError:
        get_training_chat_template = None
        qwen3_chat_template = None

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    print(f"Model: {args.model}")
    print(f"eos_token={tok.eos_token!r} id={tok.eos_token_id}")
    print(f"pad_token={tok.pad_token!r} id={tok.pad_token_id}")
    native_has_gen = "{% generation %}" in (tok.chat_template or "")
    print(f"native template has generation markers: {native_has_gen}")

    training_template = None
    if get_training_chat_template is not None:
        try:
            training_template = get_training_chat_template(tok)
            print("TRL training template available: yes")
        except Exception as e:
            print(f"TRL training template available: no ({e})")

    from toolcall_lm.data.masking import (
        build_boundary_assistant_mask,
        build_generation_assistant_mask,
        labels_from_mask,
        tokenize_conversation,
    )
    from toolcall_lm.training.tokenizer_setup import load_training_tokenizer

    tok_pad = load_training_tokenizer(args.model)
    print(f"after pad add: pad={tok_pad.pad_token!r} id={tok_pad.pad_token_id} eos_id={tok_pad.eos_token_id}")

    examples = {
        "single_tool_call": EXAMPLE_SINGLE_TOOL_CALL,
        "multi_turn_tools": EXAMPLE_MULTI_TURN_TOOLS,
        "assistant_text": EXAMPLE_ASSISTANT_TEXT,
        "assistant_refusal": EXAMPLE_ASSISTANT_REFUSAL,
    }

    for name, ex in examples.items():
        print("\n" + "=" * 80)
        print(f"EXAMPLE: {name}")
        messages = ex["messages"]
        tools = ex.get("tools")

        for template_name, chat_template in [
            ("native", None),
            ("training", training_template),
        ]:
            if template_name == "training" and chat_template is None:
                continue
            print(f"\n--- template={template_name} ---")
            try:
                packed = tokenize_conversation(
                    messages,
                    tok_pad,
                    tools=tools,
                    chat_template=chat_template,
                )
            except Exception as e:
                print(f"  SKIP: {e}")
                continue

            input_ids = packed["input_ids"]
            gen_mask = packed.get("assistant_mask")
            boundary_mask = build_boundary_assistant_mask(
                messages, tok_pad, tools=tools, chat_template=chat_template
            )
            labels = packed["labels"]

            n_train = sum(1 for x in labels if x != -100)
            n_gen = sum(gen_mask) if gen_mask else 0
            n_bound = sum(boundary_mask)
            print(f"  seq_len={len(input_ids)} trainable={n_train} gen_mask={n_gen} boundary={n_bound}")
            if gen_mask and n_gen != n_bound:
                mism = [i for i, (a, b) in enumerate(zip(gen_mask, boundary_mask)) if a != b]
                print(f"  MASK MISMATCH at {len(mism)} positions (first 10): {mism[:10]}")

            # Role attribution for trainable tokens
            _print_token_audit(tok_pad, input_ids, labels, messages, tools, chat_template)

            # EOS trainability
            eos_id = tok_pad.eos_token_id
            im_end_variants = []
            for piece in ("", "<|im_end|>"):
                tid = tok_pad.convert_tokens_to_ids(piece)
                if tid != tok_pad.unk_token_id:
                    im_end_variants.append((piece, tid))
            for label, tid in [("eos", eos_id)] + im_end_variants:
                positions = [i for i, t in enumerate(input_ids) if t == tid]
                if not positions:
                    continue
                for pos in positions:
                    lab = labels[pos]
                    print(
                        f"  {label} id={tid} pos={pos} label={'TRAIN' if lab != -100 else 'MASKED'} "
                        f"token={tok_pad.decode([tid])!r}"
                    )


def _print_token_audit(tok, input_ids, labels, messages, tools, chat_template):
    """Show a compact view of masked vs trainable spans."""
    train_spans: list[tuple[int, int]] = []
    i = 0
    while i < len(labels):
        if labels[i] != -100:
            start = i
            while i < len(labels) and labels[i] != -100:
                i += 1
            train_spans.append((start, i))
        else:
            i += 1

    print(f"  trainable spans ({len(train_spans)}):")
    for start, end in train_spans:
        snippet = tok.decode(input_ids[start:end], skip_special_tokens=False)
        snippet = snippet.replace("\n", "\\n")
        if len(snippet) > 120:
            snippet = snippet[:117] + "..."
        print(f"    [{start}:{end}] ({end-start} tok) {snippet!r}")

    # Verify no trainable token appears in non-assistant rendered prefixes
    for idx, msg in enumerate(messages):
        if msg["role"] == "assistant":
            continue
        prefix = messages[:idx]
        if not prefix:
            continue
        prefix_ids = tok.apply_chat_template(
            prefix,
            tools=tools or None,
            tokenize=True,
            add_generation_prompt=False,
            chat_template=chat_template,
        )
        overlap = [p for p in range(len(prefix_ids)) if labels[p] != -100]
        if overlap:
            print(
                f"  WARNING: {len(overlap)} trainable tokens inside prefix before msg[{idx}] "
                f"role={msg['role']}"
            )


if __name__ == "__main__":
    main()
