"""Tokenizer and embedding setup for response-only SFT.

Qwen decoder models ship without a pad token. Reusing EOS as pad is common for
inference, but it breaks down in training when collators mask pad positions in
labels: any EOS token id equal to pad_token_id can be incorrectly excluded from
loss. We add a dedicated pad token and resize embeddings before attaching LoRA.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from transformers import AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from ..utils.logging import get_logger

log = get_logger(__name__)

# Must not collide with Qwen special tokens; not present in base vocab.
# Changed from "<|ft_pad|>" to "<|endoftext|>" to avoid vocabulary resizing
# and save ~12GB of VRAM by keeping embeddings frozen during LoRA.
DEFAULT_PAD_TOKEN = "<|endoftext|>"


def add_dedicated_pad_token(
    tokenizer: PreTrainedTokenizerBase,
    pad_token: str = DEFAULT_PAD_TOKEN,
) -> PreTrainedTokenizerBase:
    """Ensure tokenizer has a pad token distinct from EOS."""
    if tokenizer.pad_token == pad_token and tokenizer.pad_token_id != tokenizer.eos_token_id:
        log.info(
            "Tokenizer already uses training pad token %r (id=%s)",
            tokenizer.pad_token,
            tokenizer.pad_token_id,
        )
        return tokenizer

    if tokenizer.pad_token is not None and tokenizer.pad_token_id == tokenizer.eos_token_id:
        log.warning(
            "Tokenizer pad_token %r aliases eos (id=%s); adding a dedicated pad token",
            tokenizer.pad_token,
            tokenizer.eos_token_id,
        )
    elif tokenizer.pad_token is not None and tokenizer.pad_token != pad_token:
        log.info(
            "Replacing tokenizer pad %r (id=%s) with training pad %r",
            tokenizer.pad_token,
            tokenizer.pad_token_id,
            pad_token,
        )

    if pad_token in tokenizer.get_vocab():
        tokenizer.pad_token = pad_token
        tokenizer.pad_token_id = tokenizer.get_vocab()[pad_token]
        log.info("Reusing existing vocab entry %r as pad token", pad_token)
        return tokenizer

    added = tokenizer.add_special_tokens({"pad_token": pad_token})
    if added == 0 and tokenizer.pad_token_id == tokenizer.eos_token_id:
        raise RuntimeError(
            f"Failed to add pad token {pad_token!r}; pad still aliases eos "
            f"(id={tokenizer.eos_token_id})"
        )
    log.info(
        "Added pad token %r (id=%s); eos remains %r (id=%s)",
        tokenizer.pad_token,
        tokenizer.pad_token_id,
        tokenizer.eos_token,
        tokenizer.eos_token_id,
    )
    return tokenizer


def resolve_training_chat_template(tokenizer: PreTrainedTokenizerBase) -> str:
    """Return a prefix-preserving Qwen3 training template with generation markers.

    Prefer the model's native template when it already exposes `{% generation %}`.
    Otherwise load TRL's `qwen3_training.jinja` directly from the TRL package
    directory using explicit UTF-8 encoding.

    NOTE: We do NOT import `trl.chat_template_utils` because on Windows it reads
    every bundled Jinja file at module-import time without specifying `encoding=`,
    which crashes when any template contains non-cp1252 characters (e.g. the →
    arrow in deepseekv3_chat_template.jinja). Loading the file directly avoids
    this Windows-specific encoding bug entirely.
    """
    template = tokenizer.chat_template or ""
    if "{% generation %}" in template:
        log.info("Using native chat template (already has generation markers)")
        return template

    # Locate TRL's chat_templates directory without importing the broken module.
    try:
        import trl as _trl
        from pathlib import Path as _Path

        trl_dir = _Path(_trl.__file__).parent
        template_path = trl_dir / "chat_templates" / "qwen3_training.jinja"
        if not template_path.exists():
            raise FileNotFoundError(
                f"qwen3_training.jinja not found in TRL package: {template_path}"
            )
        training = template_path.read_text(encoding="utf-8")
        if "{% generation %}" not in training:
            raise RuntimeError(
                f"qwen3_training.jinja loaded from {template_path} does not contain "
                "{% generation %} markers — TRL version may be incompatible"
            )
        log.info(
            "Installed TRL Qwen3 training chat template from %s", template_path
        )
        return training
    except Exception as e:
        raise RuntimeError(
            "Chat template lacks {% generation %} markers and TRL training template "
            f"could not be resolved: {e}"
        ) from e


def install_training_chat_template(tokenizer: PreTrainedTokenizerBase) -> str:
    """Set tokenizer.chat_template and return the template string."""
    training = resolve_training_chat_template(tokenizer)
    tokenizer.chat_template = training
    return training


def resize_model_embeddings(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    *,
    pad_to_multiple_of: int | None = 64,
) -> int:
    """Resize token embeddings after adding special tokens."""
    target = len(tokenizer)
    if model.get_input_embeddings().weight.shape[0] == target:
        return 0
    before = model.get_input_embeddings().weight.shape[0]
    model.resize_token_embeddings(
        target,
        pad_to_multiple_of=pad_to_multiple_of,
    )
    after = model.get_input_embeddings().weight.shape[0]
    log.info("Resized embeddings %d -> %d", before, after)
    return after - before


def _assert_model_path_exists(model_name: str) -> None:
    """Raise a clear error when model_name looks like a local path that doesn't exist.

    Newer huggingface_hub validates the path string as a Hub repo ID. Absolute
    paths (e.g. /home/user/Desktop/foo/model) have multiple slashes and fail
    that validation. When transformers falls through to hub download for a
    non-existent local path, the resulting error is completely misleading.
    This check surfaces the real problem early.
    """
    p = Path(model_name)
    if p.is_absolute() and not p.is_dir():
        raise FileNotFoundError(
            f"BASE_MODEL path does not exist on this machine: {model_name!r}\n"
            "Options:\n"
            "  1. Fix the path in .env: BASE_MODEL=<correct local directory>\n"
            "  2. Use a Hub ID instead: BASE_MODEL=Qwen/Qwen3-8B\n"
            "To find where the model was cached:\n"
            "  find ~ -name 'config.json' -path '*/Qwen3*' 2>/dev/null | head -5"
        )


def load_training_tokenizer(
    model_name: str,
    *,
    trust_remote_code: bool = True,
    padding_side: str = "right",
    pad_token: str = DEFAULT_PAD_TOKEN,
    use_training_template: bool = True,
) -> PreTrainedTokenizerBase:
    """Load tokenizer, add pad token, optionally install training chat template."""
    _assert_model_path_exists(model_name)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
    )
    tokenizer.padding_side = padding_side
    add_dedicated_pad_token(tokenizer, pad_token=pad_token)
    if use_training_template:
        install_training_chat_template(tokenizer)
    return tokenizer


def extra_lora_modules_to_save(tokenizer: PreTrainedTokenizerBase) -> list[str]:
    """Modules that must be saved when pad / embedding rows were added.

    Disabled: We are reusing <|endoftext|> as the pad token, so we do not
    resize the embeddings. We return [] to keep embed_tokens and lm_head
    frozen, saving ~12GB VRAM.
    """
    return []


# Module-name substrings that mean the adapter carries trained embedding rows.
_EMBEDDING_MODULE_HINTS = ("embed_tokens", "lm_head", "embed", "wte")


def adapter_needs_embedding_resize(adapter_config: dict) -> bool:
    """Decide whether merging an adapter requires resizing the base embeddings.

    An adapter only needs the base vocab resized when it *itself* trained new
    embedding rows — i.e. it lists an embedding module in ``modules_to_save``.
    In that case the merge base must be resized to ``len(tokenizer)`` so the
    saved embed/lm_head tensors line up on load.

    The current EXP4/EXP5 Unsloth path ("Option B") and the legacy BF16/QLoRA
    path both reuse ``<|endoftext|>`` as the pad token with ``modules_to_save``
    empty, so the embeddings were never resized during training. Resizing at
    merge time would then *shrink* the native base vocab (e.g. 151936 -> 151680)
    away from what the frozen base used during training, corrupting the merged
    model. For those adapters this returns ``False`` and the merge keeps the
    base embeddings untouched.

    Args:
        adapter_config: the parsed ``adapter_config.json`` dict.

    Returns:
        True iff ``modules_to_save`` references an embedding/lm_head module.
    """
    mods = adapter_config.get("modules_to_save") or []
    if isinstance(mods, str):
        mods = [mods]
    return any(
        any(hint in str(m) for hint in _EMBEDDING_MODULE_HINTS) for m in mods
    )