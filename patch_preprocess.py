import re

with open("src/toolcall_lm/data/preprocess.py", "r") as f:
    content = f.read()

old_block = """    if "messages" in row and "tools" in row:
        norm = _convert_openai_chat(row)
    if "query" in row and "answers" in row:
        # xLAM Salesforce/xlam-function-calling-60k format
        norm = _convert_xlam(row)
    if "conversations" in row and "system" in row and _is_toolace(row):
        # ToolACE Team-ACE/ToolACE format (system prompt embeds tools as JSON)
        norm = _convert_toolace(row)
    if "conversations" in row:
        norm = _convert_sharegpt(row)
    if "instruction" in row and "output" in row:
        norm = _convert_alpaca_toolcall(row)"""

new_block = """    if "messages" in row and "tools" in row:
        norm = _convert_openai_chat(row)
    elif "query" in row and "answers" in row:
        # xLAM Salesforce/xlam-function-calling-60k format
        norm = _convert_xlam(row)
    elif "conversations" in row and "system" in row and _is_toolace(row):
        # ToolACE Team-ACE/ToolACE format (system prompt embeds tools as JSON)
        norm = _convert_toolace(row)
    elif "conversations" in row:
        norm = _convert_sharegpt(row)
    elif "instruction" in row and "output" in row:
        norm = _convert_alpaca_toolcall(row)"""

content = content.replace(old_block, new_block)

with open("src/toolcall_lm/data/preprocess.py", "w") as f:
    f.write(content)
