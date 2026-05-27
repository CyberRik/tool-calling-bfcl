# Training data format

All training rows, after preprocessing, look like this:

```json
{
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {
          "type": "object",
          "properties": {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
          },
          "required": ["city"]
        }
      }
    }
  ],
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Weather in Mumbai please."},
    {"role": "assistant", "tool_calls": [{
      "id": "call_0",
      "type": "function",
      "function": {
        "name": "get_weather",
        "arguments": "{\"city\": \"Mumbai\", \"unit\": \"celsius\"}"
      }
    }]},
    {"role": "tool", "tool_call_id": "call_0",
     "content": "{\"temp\": 32, \"unit\": \"celsius\"}"},
    {"role": "assistant",
     "content": "It's 32°C in Mumbai right now."}
  ]
}
```

## Rules enforced by `src/toolcall_lm/data/schema.py`

| Field | Rule |
|---|---|
| `tools[].type` | must be `"function"` |
| `tools[].function.name` | string, non-empty |
| `tools[].function.parameters` | a JSON Schema object |
| `messages[].role` | one of `system`, `user`, `assistant`, `tool` |
| system / user message | must have `content` |
| assistant message | must have `content` OR `tool_calls` |
| tool message | must have `content` and `tool_call_id` |
| `tool_calls[].function.arguments` | a **string** containing valid JSON object |

The arguments-as-string requirement is what the chat template wants. We
validate that the string is parseable JSON.

## Accepted raw inputs

`scripts/preprocess_data.py` accepts files in any of:

1. **Already in our shape** (`{tools, messages}`) — passes through.
2. **ShareGPT** (`{conversations: [{from, value}, ...]}`) — `from` maps to role.
3. **Alpaca-with-tool-call** (`{instruction, input, output}` where `output`
   is a JSON `{name, arguments}` blob) — converted to a 2-turn conversation.

To add a new format, edit `_normalize_row` in
`src/toolcall_lm/data/preprocess.py` and add a `_convert_<name>` function.

## Where to put files

```
$DATA_DIR/train/raw/*.jsonl        # any of the three accepted shapes
$DATA_DIR/train/processed/         # populated by `make preprocess`
                  train.jsonl      # unified shape, what the trainer reads
$DATA_DIR/bfcl/                    # populated by `make download`
```
