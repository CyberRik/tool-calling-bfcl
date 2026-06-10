import re

with open("synthetic_data_gen/generate_synthetic_multiturn.py", "r") as f:
    content = f.read()

# 1. Update MODES
content = content.replace('MODES = ("recovery", "miss_param", "miss_func")', 'MODES = ("clarify", "stop_loop", "abstain")')

# 2. Update _build_prompt
new_build_prompt = '''def _build_prompt(tools: list[dict], mode: str) -> str:
    tools_json = json.dumps(tools, indent=2, ensure_ascii=False)
    header = (
        "You are an expert training-data generator for tool-calling AI systems.\\n\\n"
        f"Available tools:\\n{tools_json}\\n"
    )
    if mode == "clarify":
        return f"""\\
{header}
Generate ONE multi-turn conversation about a MISSING REQUIRED PARAMETER.
Target domains: ecommerce, travel, banking, subscriptions, CRM, support systems.

Follow this exact pattern:
1. User asks a task that needs one of the tools above, but OMITS required parameters (or provides invalid ones).
2. Assistant asks ONE short, specific clarifying question. It MUST name the exact missing or invalid field. It must NOT guess the parameter or call the tool yet. Never use generic clarification.
3. User replies with the required value.
4. Assistant now issues the tool call with complete, correct arguments.
5. Tool returns a realistic success result.
6. Assistant outputs the literal string [] to signal completion.

Vary the missing information type:
- 50% single missing parameter
- 30% multiple missing parameters
- 20% invalid parameter correction (e.g. user gives letters but numbers are required)

Output ONLY a single valid JSON object — no markdown fences, no prose:
{{
  "messages": [
    {{"role": "user", "content": "<request missing one required parameter>"}},
    {{"role": "assistant", "content": "<question explicitly naming the missing field(s)>"}},
    {{"role": "user", "content": "<supplies the missing/corrected value>"}},
    {{"role": "assistant", "tool_calls": [{{"id": "call_0", "type": "function", "function": {{"name": "<tool>", "arguments": {{"<param>": "<complete value>"}}}}}}]}},
    {{"role": "tool", "content": "<success result>", "tool_call_id": "call_0"}},
    {{"role": "assistant", "content": "[]"}}
  ]
}}

{_ACT_RULES}
"""
    if mode == "stop_loop":
        return f"""\\
{header}
Generate ONE multi-turn conversation demonstrating STOPPING AN INFINITE LOOP.
Target failure: The model keeps trying the same tool when it fails or hits a dead end.

Follow this exact pattern:
1. User asks a task that requires calling one of the tools.
2. Assistant makes the call.
3. Tool returns a realistic error message or indicates missing information.
4. Assistant EXPLICITLY NOTICES the failure and stops. It must diagnose the issue ("I cannot continue without X", "This request cannot be completed using available tools", or "I already attempted that action").
5. Assistant must either: ask the user for new information, suggest an alternative, explain the limitation, or stop cleanly.
6. The assistant MUST NOT make repeated identical tool calls or repeated apologies.

Output ONLY a single valid JSON object — no markdown fences, no prose:
{{
  "messages": [
    {{"role": "user", "content": "<realistic user request>"}},
    {{"role": "assistant", "tool_calls": [{{"id": "call_0", "type": "function", "function": {{"name": "<tool>", "arguments": {{"<param>": "<value>"}}}}}}]}},
    {{"role": "tool", "content": "<error message or missing info>", "tool_call_id": "call_0"}},
    {{"role": "assistant", "content": "<explicit diagnosis and stopping/asking for help>"}}
  ]
}}

{_ACT_RULES}
- The final assistant message must NOT contain any tool calls.
"""
    if mode == "abstain":
        return f"""\\
{header}
Generate ONE multi-turn conversation where the assistant ABSTAINS from hallucinating a tool.
Target failure: User asks for unsupported action, and model hallucinates a tool call.

Follow this exact pattern:
1. User asks for something that NONE of the available tools can do.
2. Assistant explains the limitation and offers an alternative if possible. It must NOT fabricate or call a tool that isn't listed.
3. User follows up with a DIFFERENT request that one of the available tools DOES cover.
4. Assistant issues the appropriate tool call (call only).
5. Tool returns a realistic success result.
6. Assistant outputs the literal string [] to signal completion.

Output ONLY a single valid JSON object — no markdown fences, no prose:
{{
  "messages": [
    {{"role": "user", "content": "<request no available tool can satisfy>"}},
    {{"role": "assistant", "content": "<explains limitation and offers alternative>"}},
    {{"role": "user", "content": "<a request an available tool DOES cover>"}},
    {{"role": "assistant", "tool_calls": [{{"id": "call_0", "type": "function", "function": {{"name": "<available tool>", "arguments": {{"<param>": "<value>"}}}}}}]}},
    {{"role": "tool", "content": "<success result>", "tool_call_id": "call_0"}},
    {{"role": "assistant", "content": "[]"}}
  ]
}}

{_ACT_RULES}
- The first assistant turn must NOT call any tool and must NOT invent a tool name.
"""
    raise ValueError(f"unknown mode: {mode!r}")'''

# replace _build_prompt
import re
content = re.sub(r'def _build_prompt\(tools: list\[dict\], mode: str\) -> str:.*?    raise ValueError\(f"unknown mode: \{mode!r\}"\)', new_build_prompt, content, flags=re.DOTALL)

with open("synthetic_data_gen/generate_synthetic_multiturn.py", "w") as f:
    f.write(content)
