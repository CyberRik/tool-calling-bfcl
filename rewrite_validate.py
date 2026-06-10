import re

with open("synthetic_data_gen/generate_synthetic_multiturn.py", "r") as f:
    content = f.read()

# Update argparse default
content = content.replace('default="recovery"', 'default="clarify"')
content = content.replace('recovery\\n                             (error->corrective call), miss_param (ask then \\n                             call), miss_func (decline absent tool, then act)', 'clarify (ask for param), stop_loop (break infinite loop), abstain (decline absent tool)')

# Update _validate
old_validate = '''    # Completion sentinel: BFCL convention, and preprocess expects it.
    last = msgs[-1]
    if last.get("role") != "assistant" or str(last.get("content", "")).strip() != "[]":
        return "final assistant message must be content '[]'"

    # Mode-specific structure: miss_* must clarify/decline (a talk turn) BEFORE
    # acting — that "ask minimally, then act" shape is the whole point.
    if mode in ("miss_param", "miss_func") and not talk_turn_before_call:
        return f"{mode} needs an assistant talk-turn before the first tool call"
    if mode == "miss_param":
        # The clarifying turn should be a short single question.
        ask = next(
            (m.get("content", "") for m in msgs
             if m.get("role") == "assistant"
             and m.get("content") not in (None, "", "[]")
             and not m.get("tool_calls")),
            "",
        )
        if "?" not in ask:
            return "miss_param clarifying turn is not a question"
        if len(ask) > 300:
            return "miss_param clarifying turn too long (should be one sentence)"'''

new_validate = '''    last = msgs[-1]
    if mode in ("clarify", "abstain"):
        # Completion sentinel: BFCL convention, and preprocess expects it.
        if last.get("role") != "assistant" or str(last.get("content", "")).strip() != "[]":
            return "final assistant message must be content '[]'"
        
        if not talk_turn_before_call:
            return f"{mode} needs an assistant talk-turn before the first tool call"
            
        if mode == "clarify":
            # The clarifying turn should be a short single question.
            ask = next(
                (m.get("content", "") for m in msgs
                 if m.get("role") == "assistant"
                 and m.get("content") not in (None, "", "[]")
                 and not m.get("tool_calls")),
                "",
            )
            if "?" not in ask:
                return "clarify clarifying turn is not a question"
    
    elif mode == "stop_loop":
        if last.get("role") != "assistant" or last.get("tool_calls"):
            return "final message must be an assistant talk turn, not a tool call"
        if last.get("content", "").strip() == "[]":
            return "stop_loop must not end with empty completion []"'''

content = content.replace(old_validate, new_validate)

with open("synthetic_data_gen/generate_synthetic_multiturn.py", "w") as f:
    f.write(content)
