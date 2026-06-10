import json
import csv

data = json.load(open('outputs/taubench_exp3_final/retail/tool-calling-merged_toolmind_exp3_final-0.0_range_0--1_user-merged_toolmind_exp3_final-llm_0609113110.json'))

results = []

def classify(task):
    traj = task.get('traj', [])
    if not traj:
        return "H. PREMATURE_TERMINATION", "Trajectory is completely empty (likely environment or context length failure)."

    messages = []
    tool_calls = []
    
    for msg in traj:
        role = msg.get('role')
        content = msg.get('content', '') or ''
        if '<think>' in content:
            content = content.split('</think>')[-1].strip()
            
        if role == 'user':
            messages.append(('U', content))
        elif role == 'assistant':
            if msg.get('tool_calls'):
                for tc in msg['tool_calls']:
                    try:
                        args = tc['function']['arguments']
                        name = tc['function']['name']
                        messages.append(('M-TOOL', name, args))
                        tool_calls.append((name, args))
                    except:
                        pass
            else:
                messages.append(('M', content))
        elif role == 'tool':
            messages.append(('T', content))

    # 1. Check for infinite loops
    for i in range(1, len(messages)):
        if messages[i][0] == 'M' and messages[i-1][0] == 'U':
            if messages[i][1] == messages[i-1][1]:
                return "I. INFINITE_OR_REDUNDANT_LOOP", "Model exactly repeated the user's message."
            if "apologize for the inconvenience" in messages[i][1] and "apologize for the inconvenience" in messages[i-1][1]:
                return "I. INFINITE_OR_REDUNDANT_LOOP", "Model stuck in an apology loop with user."
        if messages[i][0] == 'M-TOOL' and messages[i-1][0] == 'M-TOOL':
             if messages[i][1] == messages[i-1][1] and messages[i][2] == messages[i-1][2]:
                 # Sometimes repeated tool calls due to errors
                 pass

    # 2. Check for Hallucinated parameters
    hallucinated_markers = ["#W000", "00000", "100829", "example.com", "Doe", "Smith", "12345", "test@"]
    for name, args in tool_calls:
        for marker in hallucinated_markers:
            if marker in args:
                return "D. INVALID_PARAMETER", f"Model hallucinated placeholder value '{marker}' for {name}."

    # 3. Check for Wrong Tool (Premature transfer)
    if tool_calls and tool_calls[0][0] == 'transfer_to_human_agents':
        return "A. WRONG_TOOL", "Model immediately transferred to a human agent without attempting the task."

    # 4. Check for Policy Failure (Did not authenticate)
    auth_tools = ['find_user_id_by_email', 'find_user_id_by_name_zip']
    used_auth = any(t[0] in auth_tools for t in tool_calls)
    if not used_auth and tool_calls:
        return "K. POLICY_OR_CONSTRAINT_FAILURE", "Model failed to authenticate the user as required by policy."

    # 5. Check missing tool calls
    if not tool_calls and len(messages) > 3:
        return "B. MISSING_TOOL_CALL", "Model engaged in conversation but never used required tools."
        
    # 6. Infinite Tool loops (more than 10 tool calls without ending)
    if len(tool_calls) >= 10:
        return "I. INFINITE_OR_REDUNDANT_LOOP", "Model made excessive tool calls without progress."

    if any("###STOP###" in m[1] for m in messages if m[0] == 'U'):
        return "H. PREMATURE_TERMINATION", "The user simulator terminated the conversation early."

    # Fallback to Other
    return "M. OTHER", "Failed due to unclassified interaction pattern."

for task in data:
    if task.get('reward') == 1.0:
        continue
    cat, exp = classify(task)
    results.append({
        'task_id': task.get('task_id'),
        'category': cat,
        'explanation': exp
    })

import collections
counts = collections.Counter([r['category'] for r in results])
print("Failure Breakdown:")
for k, v in counts.most_common():
    print(f"{k}: {v}")

with open('failure_examples.json', 'w') as f:
    json.dump(results, f, indent=2)

with open('failure_breakdown.csv', 'w') as f:
    writer = csv.writer(f)
    writer.writerow(['Category', 'Count', 'Percent'])
    for k, v in counts.most_common():
        writer.writerow([k, v, round(v/len(results)*100, 2)])
