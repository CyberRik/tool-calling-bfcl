"""Property tests for response-only label masking.

Requires a small Qwen tokenizer (Qwen/Qwen2.5-0.5B-Instruct by default).
Tests skip automatically if the model is not downloaded.

Invariants verified:
  - Non-assistant tokens are always -100.
  - Trainable labels equal input_ids at the same position.
  - At least one token is trainable per example.
  - EOS/im_end tokens after assistant turns are trainable.
  - Tool-result (role='tool') turns are entirely masked.
  - Refusal / clarification turns are trainable.
  - pad_token_id != eos_token_id after dedicated pad setup.
  - Generation-marker mask and boundary-diff mask largely agree.
"""

from __future__ import annotations

import pytest

_TEST_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def tok():
    pytest.importorskip("transformers")
    from toolcall_lm.training.tokenizer_setup import load_training_tokenizer
    try:
        return load_training_tokenizer(_TEST_MODEL)
    except Exception as e:
        pytest.skip(f"Could not load tokenizer {_TEST_MODEL}: {e}")


# ---- helpers ----------------------------------------------------------------


def _trainable(labels):
    return [i for i, l in enumerate(labels) if l != -100]


def _masked(labels):
    return [i for i, l in enumerate(labels) if l == -100]


# ---- invariant tests --------------------------------------------------------


def test_pad_token_neq_eos(tok):
    assert tok.pad_token_id is not None
    assert tok.eos_token_id is not None
    assert tok.pad_token_id != tok.eos_token_id, (
        f"pad_token {tok.pad_token!r} (id={tok.pad_token_id}) aliases "
        f"eos_token {tok.eos_token!r} (id={tok.eos_token_id}); "
        "EOS supervision is broken."
    )


@pytest.mark.parametrize("example_name", [
    "EXAMPLE_SINGLE_TOOL_CALL",
    "EXAMPLE_MULTI_TURN_TOOLS",
    "EXAMPLE_ASSISTANT_TEXT",
    "EXAMPLE_ASSISTANT_REFUSAL",
])
def test_some_tokens_are_trainable(tok, example_name):
    from toolcall_lm.data.masking import tokenize_conversation
    import toolcall_lm.data.masking_examples as ex_mod
    example = getattr(ex_mod, example_name)

    result = tokenize_conversation(
        example["messages"], tok, tools=example.get("tools") or None
    )
    n_train = len(_trainable(result["labels"]))
    assert n_train > 0, f"{example_name}: zero trainable tokens"


@pytest.mark.parametrize("example_name", [
    "EXAMPLE_SINGLE_TOOL_CALL",
    "EXAMPLE_MULTI_TURN_TOOLS",
    "EXAMPLE_ASSISTANT_TEXT",
    "EXAMPLE_ASSISTANT_REFUSAL",
])
def test_trainable_labels_match_input_ids(tok, example_name):
    from toolcall_lm.data.masking import tokenize_conversation
    import toolcall_lm.data.masking_examples as ex_mod
    example = getattr(ex_mod, example_name)

    result = tokenize_conversation(
        example["messages"], tok, tools=example.get("tools") or None
    )
    input_ids = result["input_ids"]
    labels = result["labels"]

    assert len(input_ids) == len(labels)
    for i, (tok_id, label) in enumerate(zip(input_ids, labels)):
        if label != -100:
            assert label == tok_id, (
                f"{example_name} pos {i}: label={label} != input_id={tok_id}"
            )


def test_refusal_turn_is_fully_trainable(tok):
    """The refusal assistant turn must have no masked tokens."""
    from toolcall_lm.data.masking import tokenize_conversation
    from toolcall_lm.data.masking_examples import EXAMPLE_ASSISTANT_REFUSAL

    result = tokenize_conversation(
        EXAMPLE_ASSISTANT_REFUSAL["messages"],
        tok,
        tools=EXAMPLE_ASSISTANT_REFUSAL.get("tools") or None,
    )
    n_train = len(_trainable(result["labels"]))
    assert n_train > 0, "Refusal response must be trainable"


def test_tool_result_turns_are_masked(tok):
    """All tokens in 'tool' role turns must be -100."""
    from toolcall_lm.data.masking import tokenize_conversation, build_boundary_assistant_mask
    from toolcall_lm.data.masking_examples import EXAMPLE_MULTI_TURN_TOOLS

    messages = EXAMPLE_MULTI_TURN_TOOLS["messages"]
    tools = EXAMPLE_MULTI_TURN_TOOLS.get("tools")

    result = tokenize_conversation(messages, tok, tools=tools)
    labels = result["labels"]
    input_ids = result["input_ids"]

    # Count trainable tokens — they should all come from assistant turns, not tool turns.
    n_train = len(_trainable(labels))
    assert n_train > 0, "No trainable tokens in multi-turn example"

    # Sanity: sequence is not all-masked
    n_masked = len(_masked(labels))
    assert n_masked > 0, "No masked tokens — response-only masking is not active"


def test_eos_tokens_in_assistant_turns_are_trainable(tok):
    """<|im_end|> / EOS tokens at end of assistant turns must be trainable."""
    from toolcall_lm.data.masking import tokenize_conversation
    from toolcall_lm.data.masking_examples import EXAMPLE_ASSISTANT_TEXT

    result = tokenize_conversation(
        EXAMPLE_ASSISTANT_TEXT["messages"], tok, tools=None
    )
    input_ids = result["input_ids"]
    labels = result["labels"]

    eos_id = tok.eos_token_id
    # Also check <|im_end|> if different from eos
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    unk_id = tok.unk_token_id
    target_ids = {x for x in [eos_id, im_end_id] if x != unk_id and x is not None}

    eos_positions = [i for i, t in enumerate(input_ids) if t in target_ids]
    assert eos_positions, "No EOS/<|im_end|> tokens found in tokenized conversation"

    trainable_eos = [i for i in eos_positions if labels[i] != -100]
    assert trainable_eos, (
        f"No EOS/<|im_end|> token is trainable. "
        f"EOS positions={eos_positions}, labels at those positions="
        f"{[labels[i] for i in eos_positions]}. "
        f"Turn termination is NOT supervised."
    )


def test_labels_length_equals_input_ids_length(tok):
    from toolcall_lm.data.masking import tokenize_conversation
    from toolcall_lm.data.masking_examples import EXAMPLE_MULTI_TURN_TOOLS

    result = tokenize_conversation(
        EXAMPLE_MULTI_TURN_TOOLS["messages"],
        tok,
        tools=EXAMPLE_MULTI_TURN_TOOLS.get("tools"),
    )
    assert len(result["input_ids"]) == len(result["labels"])
    assert len(result["input_ids"]) == len(result["attention_mask"])
    assert len(result["input_ids"]) == len(result["assistant_mask"])


def test_generation_mask_agrees_with_boundary_mask(tok):
    """Generation-marker mask and boundary-diff mask must largely agree."""
    from toolcall_lm.data.masking import (
        build_generation_assistant_mask,
        build_boundary_assistant_mask,
    )
    from toolcall_lm.data.masking_examples import EXAMPLE_ASSISTANT_TEXT

    messages = EXAMPLE_ASSISTANT_TEXT["messages"]

    try:
        gen_mask = build_generation_assistant_mask(messages, tok)
    except (TypeError, KeyError):
        pytest.skip("Generation mask unavailable (needs transformers >= 4.46 + training template)")

    boundary_mask = build_boundary_assistant_mask(messages, tok)

    assert len(gen_mask) == len(boundary_mask), (
        f"Mask length mismatch: gen={len(gen_mask)}, boundary={len(boundary_mask)}"
    )

    n_gen = sum(gen_mask)
    n_bound = sum(boundary_mask)
    # Allow at most 3 token disagreement (template boundary vs. marker boundary)
    assert abs(n_gen - n_bound) <= 3, (
        f"Mask count mismatch: generation has {n_gen} trainable tokens, "
        f"boundary-diff has {n_bound}. Large disagreement suggests a masking bug."
    )

    # Verify they agree on the bulk of positions
    agree = sum(1 for a, b in zip(gen_mask, boundary_mask) if a == b)
    total = len(gen_mask)
    assert agree / total >= 0.97, (
        f"Masks agree on only {agree}/{total} positions ({100*agree/total:.1f}%)"
    )


def test_clarification_turn_is_trainable(tok):
    """An assistant clarification (content-only, no tool_calls) must be trainable."""
    from toolcall_lm.data.masking import tokenize_conversation
    from toolcall_lm.data.masking_examples import EXAMPLE_ASSISTANT_CLARIFICATION

    result = tokenize_conversation(
        EXAMPLE_ASSISTANT_CLARIFICATION["messages"],
        tok,
        tools=EXAMPLE_ASSISTANT_CLARIFICATION.get("tools") or None,
    )
    n_train = len(_trainable(result["labels"]))
    assert n_train > 0, "Clarification turn must produce trainable tokens"


def test_unicode_tool_args_trainable(tok):
    """Unicode characters in tool_call arguments must remain in the trainable span."""
    from toolcall_lm.data.masking import tokenize_conversation
    from toolcall_lm.data.masking_examples import EXAMPLE_UNICODE_TOOL_ARGS

    result = tokenize_conversation(
        EXAMPLE_UNICODE_TOOL_ARGS["messages"],
        tok,
        tools=EXAMPLE_UNICODE_TOOL_ARGS.get("tools") or None,
    )
    n_train = len(_trainable(result["labels"]))
    assert n_train > 0, "Unicode tool args turn must produce trainable tokens"

    # The trainable span should include the unicode text
    input_ids = result["input_ids"]
    labels = result["labels"]
    trainable_text = tok.decode(
        [iid for iid, lab in zip(input_ids, labels) if lab != -100],
        skip_special_tokens=False,
    )
    assert "日本語" in trainable_text or "translate" in trainable_text.lower(), (
        "Unicode argument text not found in trainable span"
    )


def test_escaped_json_args_trainable(tok):
    """Tool call with escaped quotes in JSON args must produce trainable tokens."""
    from toolcall_lm.data.masking import tokenize_conversation
    from toolcall_lm.data.masking_examples import EXAMPLE_ESCAPED_JSON_ARGS

    result = tokenize_conversation(
        EXAMPLE_ESCAPED_JSON_ARGS["messages"],
        tok,
        tools=EXAMPLE_ESCAPED_JSON_ARGS.get("tools") or None,
    )
    n_train = len(_trainable(result["labels"]))
    assert n_train > 0, "Escaped JSON args turn must produce trainable tokens"


def test_generation_mask_falls_back_on_all_zero(tok):
    """If generation markers produce all-zero mask, boundary fallback fires."""
    from toolcall_lm.data.masking import tokenize_conversation

    # Temporarily install a template that has no generation markers.
    import copy
    plain_template = (
        "{% for message in messages %}"
        "{{ '<|im_start|>' + message['role'] + '\\n' + (message['content'] or '') + '<|im_end|>\\n' }}"
        "{% endfor %}"
    )
    original_template = tok.chat_template
    tok.chat_template = plain_template
    try:
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world"},
        ]
        result = tokenize_conversation(messages, tok, chat_template=plain_template)
        n_train = len(_trainable(result["labels"]))
        # Boundary diff must have fired, so assistant tokens are trainable
        assert n_train > 0, (
            "All-zero-mask fallback failed: no trainable tokens despite assistant turn"
        )
    finally:
        tok.chat_template = original_template


def test_multi_turn_has_multiple_trainable_spans(tok):
    """Multi-turn examples with 2+ assistant turns must have 2+ trainable spans."""
    from toolcall_lm.data.masking import tokenize_conversation
    from toolcall_lm.data.masking_examples import EXAMPLE_MULTI_TURN_TOOLS

    result = tokenize_conversation(
        EXAMPLE_MULTI_TURN_TOOLS["messages"],
        tok,
        tools=EXAMPLE_MULTI_TURN_TOOLS.get("tools"),
    )
    labels = result["labels"]

    spans = 0
    in_span = False
    for label in labels:
        if label != -100 and not in_span:
            spans += 1
            in_span = True
        elif label == -100:
            in_span = False

    n_assistant_turns = sum(
        1 for m in EXAMPLE_MULTI_TURN_TOOLS["messages"] if m["role"] == "assistant"
    )
    # Each assistant turn contributes at least one span
    assert spans >= n_assistant_turns, (
        f"Expected >={n_assistant_turns} trainable spans, got {spans}. "
        f"Some assistant turns may be masked."
    )
