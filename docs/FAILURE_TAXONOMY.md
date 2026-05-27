# Failure Taxonomy V2

A lightweight, extensible classification system for characterizing tool-calling model failures.
Additive on top of the existing V1 `failure_analysis.py` infrastructure — no existing outputs change.

---

## Overview

The taxonomy system has three layers:

```
Raw model output
     |
     v
validators/json_parser.py          <-- ToolCallCandidate + strategy/failure metadata
     |
     v
validators/tool_call_validator.py  <-- ValidationResult + semantic failure metadata
     |
     v
eval/failure_analysis.py           <-- FailureRecord list (V2) + V1 string list (compat)
     |
     +---> failure_analysis.json   (summary.json shape preserved)
     +---> taxonomy_v2 section     (additive V2 counters)
     +---> event_log/*.jsonl       (optional, structured per-example events)
```

---

## Failure Categories (FailureCategory enum)

All values are lowercase strings that serialize directly to JSON.

### Parser-layer failures

| Category | Value | Description |
|---|---|---|
| `MALFORMED_JSON` | `malformed_json` | A JSON blob was found but `json.loads` failed. Parse error position is in the first 70% of the string. |
| `PARTIAL_JSON` | `partial_json` | JSON appears truncated: opener without matching closer, or parse error in the last 30% (suggests EOS or `max_tokens` cutoff mid-JSON). |
| `NO_TOOL_CALL` | `no_tool_call` | Model produced text but no JSON-shaped blob at all. |
| `PARSER_EXCEPTION` | `parser_exception` | Unexpected exception during extraction/normalization. |

### Schema / semantic failures

| Category | Value | Description |
|---|---|---|
| `WRONG_TOOL` | `wrong_tool` | Called a tool that exists in the available list but was not the expected one. |
| `TOOL_HALLUCINATION` | `tool_hallucination` | Called a tool name not in the available list at all. `FailureRecord.tool_name` captures the hallucinated name. |
| `ARGUMENT_DRIFT` | `argument_drift` | Provided arguments not declared in the tool schema (hallucinated parameters). |
| `MISSING_ARGUMENTS` | `missing_arguments` | Omitted one or more required parameters. `FailureRecord.field_path` names the missing field. |
| `TYPE_MISMATCH` | `type_mismatch` | Argument value type does not match the JSON Schema type. |
| `FORMAT_DRIFT` | `format_drift` | Output format violated expectations: unnecessary prose, wrong wrapper format. |

### Behavioral / decision failures

| Category | Value | Description |
|---|---|---|
| `EOS_BAILOUT` | `eos_bailout` | Generation stopped at EOS mid-JSON (`ChatResult.has_unterminated_tool_call`). Currently classified at the inference layer; not yet wired into `_classify_row_v2`. |
| `SHOULD_HAVE_CLARIFIED` | `should_have_clarified` | Called a tool when the expected action was a clarifying question. |
| `SHOULD_HAVE_REFUSED` | `should_have_refused` | Called a tool when the expected action was refusal. |

### Future-compatible stubs

| Category | Value | Notes |
|---|---|---|
| `TRAJECTORY_COLLAPSE` | `trajectory_collapse` | Multi-turn: model abandoned a valid trajectory. Placeholder — classification not yet implemented. |
| `INSTRUCTION_DILUTION` | `instruction_dilution` | Long-context: key instruction forgotten under retrieval pressure. Placeholder. |

### Fallback

| Category | Value | Description |
|---|---|---|
| `UNKNOWN` | `unknown` | Could not be mapped to any above category. |

---

## V1 → V2 Backwards Compatibility

The V1 string categories used in `failure_analysis.json` are preserved unchanged.
V2 categories map back to V1 strings via `v1_category()`:

| V2 Category | V1 String |
|---|---|
| `MALFORMED_JSON`, `PARTIAL_JSON`, `PARSER_EXCEPTION` | `invalid_json` |
| `WRONG_TOOL`, `TOOL_HALLUCINATION` | `wrong_tool` |
| `ARGUMENT_DRIFT` | `hallucinated_arguments` |
| `MISSING_ARGUMENTS` | `missing_arguments` |
| `TYPE_MISMATCH` | `type_mismatch` |
| `FORMAT_DRIFT` | `format_drift` |
| `SHOULD_HAVE_CLARIFIED` | `should_have_clarified` |
| `SHOULD_HAVE_REFUSED` | `should_have_refused` |
| All others | same as V2 value |

`records_to_v1_categories(records)` performs this projection with deduplication.
`_classify_row()` calls `_classify_row_v2()` and applies this projection, so its
`list[str]` return type is unchanged.

---

## Parser Metadata Fields (ToolCallCandidate)

Added to `validators/json_parser.py`. All fields are `str | None`; `None` means
the candidate was produced by pre-V2 code.

| Field | Type | Values | Description |
|---|---|---|---|
| `strategy_used` | `str \| None` | `qwen_tag`, `fenced_block`, `bare_json` | Which extraction strategy produced this candidate. |
| `failure_type` | `str \| None` | `malformed_json`, `partial_json`, `missing_name`, `bad_type`, `arguments_not_json`, `parser_exception` | Fine-grained reason for parse failure. `None` on success. |
| `parser_stage` | `str \| None` | `extraction`, `json_parse`, `normalization`, `success` | Stage at which parsing stopped. |

### Example: successful Qwen-tag parse

```python
candidate = parse_tool_calls('<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>')[0]
candidate.strategy_used   # "qwen_tag"
candidate.parser_stage    # "success"
candidate.failure_type    # None
```

### Example: truncated JSON

```python
candidate = parse_tool_calls('<tool_call>{"name": "get_weather", "arguments": {"city": "Lo</tool_call>')[0]
candidate.strategy_used   # "qwen_tag"
candidate.failure_type    # "partial_json"
candidate.parser_stage    # "json_parse"
candidate.error           # "Unterminated string starting at: ..."
```

---

## Validation Metadata Fields (ValidationResult)

Added to `validators/tool_call_validator.py`. All fields are `str | None`.

| Field | Type | Description |
|---|---|---|
| `hallucinated_tool_name` | `str \| None` | Set when the called tool is not in the available tool list. Enables per-tool hallucination frequency counting. |
| `normalized_tool_name` | `str \| None` | The canonical tool name from the matched spec. Set when a tool was found in the list (regardless of expected match). |
| `schema_failure_type` | `str \| None` | First schema violation type: `wrong_tool_hallucinated`, `wrong_tool_expected`, `missing_required`, `extra_argument`, `type_error`. |

### Example: tool hallucination

```python
result = validate_call(candidate, tools=[get_weather_tool])
result.hallucinated_tool_name  # "fly_to_moon"
result.schema_failure_type     # "wrong_tool_hallucinated"
result.categories              # ["wrong_tool"]  (V1 unchanged)
```

---

## FailureRecord Structure

```python
@dataclass
class FailureRecord:
    category: FailureCategory     # V2 enum value
    detail: str | None            # human-readable context
    tool_name: str | None         # for tool-level failures
    field_path: str | None        # for schema failures (e.g. "params.location")
    parser_strategy: str | None   # extraction strategy active at failure

    @property
    def v1_category(self) -> str: ...  # backwards-compatible V1 string
    def to_dict(self) -> dict: ...     # JSON-safe plain dict
```

### Example: tool hallucination record

```json
{
  "category": "tool_hallucination",
  "detail": "tool 'fly_to_moon' is not in the available tools",
  "tool_name": "fly_to_moon",
  "field_path": null,
  "parser_strategy": "bare_json",
  "v1_category": "wrong_tool"
}
```

---

## JSONL Event Log Format

Event files are written to `<log_dir>/` when an `EventLogger` instance is passed to `analyze_results()`.

### parser_events.jsonl

One line per `parse_tool_calls()` call.

```json
{
  "event_type": "parser",
  "ts": "2026-05-27T04:17:00.123456+00:00",
  "example_id": "ex_042",
  "n_candidates": 1,
  "n_parsed": 1,
  "raw_text_len": 78,
  "candidates": [
    {
      "raw_span_len": 52,
      "parsed": true,
      "error": null,
      "strategy_used": "qwen_tag",
      "failure_type": null,
      "parser_stage": "success"
    }
  ]
}
```

### validation_events.jsonl

One line per `validate_call()` call (or batch of calls for one example).

```json
{
  "event_type": "validation",
  "ts": "2026-05-27T04:17:00.124000+00:00",
  "example_id": "ex_042",
  "n_results": 1,
  "n_valid": 0,
  "results": [
    {
      "valid": false,
      "categories": ["wrong_tool"],
      "matched_tool": "fly_to_moon",
      "hallucinated_tool_name": "fly_to_moon",
      "normalized_tool_name": null,
      "schema_failure_type": "wrong_tool_hallucinated"
    }
  ]
}
```

### failure_events.jsonl

One line per classified example row.

```json
{
  "event_type": "failure",
  "ts": "2026-05-27T04:17:00.125000+00:00",
  "example_id": "ex_042",
  "source_file": "BFCL_v4_multi_turn_base_result.json",
  "n_failures": 1,
  "categories": ["tool_hallucination"],
  "v1_categories": ["wrong_tool"],
  "records": [
    {
      "category": "tool_hallucination",
      "detail": "tool 'fly_to_moon' is not in the available tools",
      "tool_name": "fly_to_moon",
      "field_path": null,
      "parser_strategy": "bare_json",
      "v1_category": "wrong_tool"
    }
  ]
}
```

### Enabling event logging from CLI

```python
# In scripts/failure_analysis.py or a custom script:
from pathlib import Path
from toolcall_lm.eval.event_log import EventLogger
from toolcall_lm.eval.failure_analysis import analyze_results

logger = EventLogger(log_dir=Path("outputs/run_001/events"))
report = analyze_results(
    results_dir=Path("outputs/bfcl_results_baseline/Qwen_Qwen3-8B/multi_turn"),
    out_path=Path("outputs/bfcl_metrics_baseline/failure_analysis.json"),
    event_log=logger,
)
```

---

## failure_analysis.json Changes

The V2 system adds one key to the report dict. Existing keys are unchanged.

```json
{
  "total_examples_seen": 120,
  "by_category": {
    "wrong_tool": 14,
    "invalid_json": 8,
    "missing_arguments": 5
  },
  "examples": [
    {
      "file": "BFCL_v4_multi_turn_base_result.json",
      "id": "live_simple_0",
      "categories": ["wrong_tool"],
      "failure_records": [
        {
          "category": "tool_hallucination",
          "detail": "tool 'ghost_fn' is not in the available tools",
          "tool_name": "ghost_fn",
          "field_path": null,
          "parser_strategy": "qwen_tag",
          "v1_category": "wrong_tool"
        }
      ],
      "expected": [{"name": "get_weather", ...}],
      "got": "..."
    }
  ],
  "taxonomy_v2": {
    "by_v2_category": {
      "tool_hallucination": 11,
      "wrong_tool": 3,
      "malformed_json": 6,
      "partial_json": 2,
      "missing_arguments": 5
    }
  }
}
```

`compare_runs.py` reads only `per_category` from `summary.json` (not `failure_analysis.json`),
so it is unaffected by this change.

---

## Extension Philosophy

### Adding a new failure category

1. Add the enum value to `FailureCategory` in `eval/taxonomy.py`.
2. If it maps to an existing V1 string, update `_V1_TO_V2`, `_INVALID_JSON_COMPAT`,
   `_WRONG_TOOL_COMPAT`, or `_HALLUCINATED_ARGS_COMPAT` as appropriate.
3. Add a detection branch in `_classify_row_v2()` in `eval/failure_analysis.py`.
4. Add a test in `tests/test_taxonomy.py`.

### Adding a new parser failure type

1. Add a `PARSER_FAILURE_*` constant in `validators/json_parser.py`.
2. Populate it in the relevant `_parse_blob()` / `_normalize()` branch.
3. Map it to a `FailureCategory` in `_classify_row_v2()` if needed.

### Wiring EOS bailout into the taxonomy

`ChatResult.eos_hit` and `has_unterminated_tool_call` are already captured in
`inference/engine.py`.  To propagate them into the taxonomy:

1. Pass `ChatResult` fields alongside the model output to `_classify_row_v2()`.
2. Check `has_unterminated_tool_call` before the `parse_tool_calls()` call and
   prepend a `FailureRecord(FailureCategory.EOS_BAILOUT)` if true.
3. The `PARTIAL_JSON` heuristic already catches many EOS cases via the late-error
   position check in `_classify_json_error()`.

### Trajectory-level analysis (future)

`TRAJECTORY_COLLAPSE` and `INSTRUCTION_DILUTION` are defined but not yet classified.
When multi-turn trajectory grouping is added to `analyze_results()`:

1. Group the `examples` list by conversation ID after per-row classification.
2. Detect collapse (all turns fail) or dilution (first turns pass, later fail on
   context-dependent instruction) at the trajectory level.
3. Emit `FailureRecord(FailureCategory.TRAJECTORY_COLLAPSE)` for the trajectory
   as a whole, in addition to per-turn records.

---

## Current Limitations

1. **EOS bailout not wired from `ChatResult`** — `PARTIAL_JSON` is a heuristic proxy
   (parse error in the last 30% of the string). The definitive signal lives in
   `InferenceEngine.chat()` but BFCL runs its own generation loop.

2. **Trajectory structure discarded** — `_classify_row_v2()` operates row-by-row.
   `TRAJECTORY_COLLAPSE` and `INSTRUCTION_DILUTION` cannot be populated without
   a grouping pass.

3. **BFCL generation is a subprocess** — parser and validation telemetry only apply
   to the post-hoc failure analysis pass, not during BFCL's internal generation.

4. **`classify_output` / `classify_output_v2` require a row format** — the `tools`
   parameter expects OpenAI-format specs; BFCL's raw `function` field needs
   `_wrap_tools()` which is currently internal to `failure_analysis.py`.

5. **Schema drift analysis not yet implemented** — no comparison of tool schema
   distributions between training data and BFCL eval data.
