"""Prompt rendering layer.

Two ideas, kept separate:
  - `templates.py`  : applies the model's HF chat template (the model-specific
                      way of laying out messages as a single string).
  - `tool_format.py`: knows how to serialize a tool spec list into a string
                      block we can show to the model when its template
                      doesn't natively render tools.

For Qwen3 / Qwen2.5 / Llama3.x we use the native template; for models whose
template ignores `tools=`, we fall back to a manual block via tool_format.
"""
