"""InferenceEngine — load once, serve many.

Construction is expensive (model + tokenizer download/load); calls are
cheap. Both the CLI and the FastAPI server share a single engine instance.

The engine is thread-safe for sequential `chat()` calls but does NOT
support concurrent generation in a single process (the underlying HF
`model.generate` holds the GPU). If you need concurrency, put the engine
behind vLLM or run multiple workers.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Iterator

import torch
from transformers import TextIteratorStreamer

from ..prompt.templates import render_prompt
from ..utils.checkpoint import load_model_with_adapter, load_tokenizer
from ..utils.config import DotDict
from ..utils.logging import get_logger
from ..validators.json_parser import ToolCallCandidate, parse_tool_calls
from ..validators.tool_call_validator import ValidationResult, validate_call

log = get_logger(__name__)

# Cache compiled FSM logit processors keyed by (tool_schema_hash, seed).
# Avoids recompiling the same schema on every call.
_fsm_cache: dict[tuple[str, int], tuple] = {}


@dataclass
class ChatResult:
    """A single non-streaming chat response."""

    text: str                                  # raw decoded text
    tool_calls: list[ToolCallCandidate]        # extracted calls, possibly empty
    validations: list[ValidationResult]        # per-call validation outcome
    prompt_tokens: int
    completion_tokens: int
    # EOS bailout instrumentation
    eos_hit: bool = False                      # generation stopped at EOS token
    truncated_at_max_tokens: bool = False      # hit max_new_tokens limit
    has_unterminated_tool_call: bool = False   # <tool_call> opened but not closed


class InferenceEngine:
    """Stateful wrapper around an HF model + tokenizer."""

    def __init__(self, cfg: DotDict):
        self.cfg = cfg
        self._gen_lock = threading.Lock()      # one generate at a time

        self.tokenizer = load_tokenizer(
            base_model_name=cfg.model.name,
            adapter_path=cfg.inference.adapter_path,
            padding_side=cfg.tokenizer.padding_side_infer,
            trust_remote_code=cfg.model.trust_remote_code,
        )
        self.model = load_model_with_adapter(
            base_model_name=cfg.model.name,
            adapter_path=cfg.inference.adapter_path,
            torch_dtype=cfg.model.dtype,
            attn_implementation=cfg.model.attn_implementation,
            device_map="auto",
            trust_remote_code=cfg.model.trust_remote_code,
            merge=cfg.inference.merge_adapter,
            tokenizer=self.tokenizer,
        )
        self.model.eval()

    # ------------------------------------------------------------------ chat
    @torch.inference_mode()
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ) -> ChatResult:
        """Run one generation and return raw text + parsed tool calls."""
        prompt = render_prompt(
            self.tokenizer, messages, tools=tools, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        gen_kwargs = self._gen_kwargs(max_new_tokens, temperature)

        with self._gen_lock:
            gen_kwargs = self._gen_kwargs(max_new_tokens, temperature, tools=tools)
            output = self.model.generate(**inputs, **gen_kwargs)

        completion_ids = output[0][inputs.input_ids.shape[1]:]
        text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)

        candidates = parse_tool_calls(text)
        validations = [validate_call(c, tools or []) for c in candidates]

        # EOS bailout detection
        n_completion = int(completion_ids.shape[0])
        max_new = gen_kwargs["max_new_tokens"]
        eos_id = self.tokenizer.eos_token_id
        eos_hit = (
            n_completion > 0
            and eos_id is not None
            and completion_ids[-1].item() == eos_id
        )
        truncated = n_completion >= max_new
        unterminated = "<tool_call>" in text and "</tool_call>" not in text

        if unterminated:
            log.warning(
                "Unterminated <tool_call> in response (%d completion tokens); "
                "likely hit max_new_tokens=%d mid-JSON",
                n_completion, max_new,
            )
        elif truncated and not eos_hit:
            log.warning(
                "Response truncated at max_new_tokens=%d without EOS; "
                "output may be incomplete",
                max_new,
            )

        return ChatResult(
            text=text,
            tool_calls=candidates,
            validations=validations,
            prompt_tokens=int(inputs.input_ids.shape[1]),
            completion_tokens=n_completion,
            eos_hit=eos_hit,
            truncated_at_max_tokens=truncated,
            has_unterminated_tool_call=unterminated,
        )

    # ----------------------------------------------------------- streaming
    def chat_stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Iterator[str]:
        """Yield decoded token chunks as they're generated.

        Implementation: TextIteratorStreamer + a background thread running
        generate(). The streamer pushes new text into a queue which the
        iterator drains. This is the simplest way to get SSE output from
        transformers without writing a custom logits processor.
        """
        prompt = render_prompt(
            self.tokenizer, messages, tools=tools, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        gen_kwargs = {
            **self._gen_kwargs(max_new_tokens, temperature),
            "streamer": streamer,
            **inputs,
        }

        # Lock acquired for the duration of generate(), so concurrent
        # streaming requests are serialized.
        self._gen_lock.acquire()
        thread = threading.Thread(target=self._run_generate, args=(gen_kwargs,))
        thread.start()
        try:
            for chunk in streamer:
                yield chunk
        finally:
            thread.join()
            self._gen_lock.release()

    def _run_generate(self, gen_kwargs: dict) -> None:
        try:
            with torch.inference_mode():
                self.model.generate(**gen_kwargs)
        except Exception as e:
            log.exception("Generation thread failed: %s", e)

    # --------------------------------------------------------------- helpers
    def _gen_kwargs(self, max_new_tokens, temperature, *, tools=None):
        inf = self.cfg.inference
        max_new = max_new_tokens if max_new_tokens is not None else inf.max_new_tokens
        temp = temperature if temperature is not None else inf.temperature
        sample = inf.do_sample if temp == 0.0 else True
        base_kwargs = {
            "max_new_tokens": max_new,
            "do_sample": sample,
            "temperature": temp if sample else 1.0,
            "top_p": inf.top_p,
            "repetition_penalty": inf.repetition_penalty,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }

        if not inf.get("use_constrained_decoding", False):
            return base_kwargs

        return {
            **base_kwargs,
            "logits_processor": self._get_constrained_logits_processor(tools or []),
        }

    def _get_constrained_logits_processor(self, tools):
        """Build or retrieve a cached logits processor for schema-constrained decoding.

        Compiles the provided tool schemas into a regex-based FSM using outlines.
        The resulting processor forces every generated token to remain in a valid
        state for the overall JSON output format:

            {"name": "<tool_name>", "arguments": {...}}

        Returns None if outlines is unavailable or compilation fails, so the
        call falls back to unconstrained generation.
        """
        schema_key = str(hash(json.dumps(tools, sort_keys=True, default=str)))
        seed = self.cfg.get("seed", 42)
        cache_key = (schema_key, seed)

        processor = _fsm_cache.get(cache_key)
        if processor is not None:
            return processor

        try:
            from outlines import fsm
            from outlines.processors import RegexLogitsProcessor
        except ImportError:
            log.warning(
                "use_constrained_decoding is true but the 'outlines' package is "
                "not installed. Falling back to unconstrained generation. "
                "Install with: pip install outlines"
            )
            _fsm_cache[cache_key] = None
            return None

        try:
            # Build a JSON schema that describes valid tool-call output.
            # We constrain: name must be one of the registered tool names,
            # arguments must be a JSON object (any keys allowed).
            tool_names = []
            for tool in tools:
                fn = tool.get("function") or tool
                tool_names.append(fn.get("name", ""))

            combined_schema = {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "enum": tool_names},
                    "arguments": {"type": "object", "additionalProperties": True},
                },
                "required": ["name", "arguments"],
                "additionalProperties": False,
            }

            # Use outlines to build an FSM from the JSON schema
            json_fsm = fsm.from_json(combined_schema)

            # Derive the regex representation from the FSM
            from outlines.fsm.regex import fsm_to_regex
            pattern, _ = fsm_to_regex(json_fsm, None)

            processor = RegexLogitsProcessor(pattern=pattern, tokenizer=self.tokenizer)
            _fsm_cache[cache_key] = processor

        except (ImportError, AttributeError, Exception) as e:
            log.warning(
                "Constrained decoding compilation failed (%s); falling back to "
                "unconstrained generation.",
                e,
            )
            _fsm_cache[cache_key] = None
            return None

        return processor

