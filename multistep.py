import json
from categorize_v2 import classify

data = json.load(open('outputs/taubench_exp3_final/retail/tool-calling-merged_toolmind_exp3_final-0.0_range_0--1_user-merged_toolmind_exp3_final-llm_0609113110.json'))

missing_info = 0
incomplete_wf = 0
inability_chain = 0
stop_after_first = 0

for task in data:
    if task.get('reward') == 1.0:
        continue
    cat, _ = classify(task)
    
    if cat in ("D. INVALID_PARAMETER", "K. POLICY_OR_CONSTRAINT_FAILURE"):
        missing_info += 1
    if cat == "H. PREMATURE_TERMINATION":
        incomplete_wf += 1
    if cat == "A. WRONG_TOOL":
        inability_chain += 1
        
    tool_calls = []
    for msg in task.get('traj', []):
        if msg.get('role') == 'assistant' and msg.get('tool_calls'):
            tool_calls.append(msg)
            
    if len(tool_calls) == 1 and cat == "H. PREMATURE_TERMINATION":
        stop_after_first += 1

print(f"Missing information gathering: {missing_info}")
print(f"Incomplete workflows: {incomplete_wf}")
print(f"Inability to chain tools: {inability_chain}")
print(f"Stopping after first tool: {stop_after_first}")
