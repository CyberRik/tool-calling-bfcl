import json

data = json.load(open('outputs/taubench_exp3_final/retail/tool-calling-merged_toolmind_exp3_final-0.0_range_0--1_user-merged_toolmind_exp3_final-llm_0609113110.json'))

failures = []

def get_category_and_explanation(task):
    traj = task.get('traj', [])
    messages = []
    tool_calls = []
    
    # Pre-process trajectory
    for msg in traj:
        role = msg.get('role')
        content = msg.get('content', '')
        if content and '<think>' in content:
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

    # Heuristics
    if len(messages) == 0:
        return "M. OTHER", "Empty trajectory"
        
    # Check for infinite loop / repetition
    for i in range(1, len(messages)):
        if messages[i][0] == 'M' and messages[i-1][0] == 'U':
            if messages[i][1] == messages[i-1][1]:
                return "I. INFINITE_OR_REDUNDANT_LOOP", "Model exactly repeated the user's message, causing a loop."
            if "I apologize for the inconvenience" in messages[i][1] and "I apologize for the inconvenience" in messages[i-1][1]:
                return "I. INFINITE_OR_REDUNDANT_LOOP", "Model and user got stuck in an apology loop."

    # Check for hallucinated parameters (#W0000000, etc)
    for name, args in tool_calls:
        if "#W000" in args or "100829" in args or "0000" in args:
            return "D. INVALID_PARAMETER", f"Model hallucinated placeholder values for parameters in {name}."
            
    # Check for transfer to human early
    if tool_calls and tool_calls[0][0] == 'transfer_to_human_agents':
        return "A. WRONG_TOOL", "Model prematurely transferred to a human agent instead of handling the task."

    # Check if failed to authenticate (policy failure)
    auth_tools = ['find_user_id_by_email', 'find_user_id_by_name_zip']
    used_auth = any(t[0] in auth_tools for t in tool_calls)
    if not used_auth and tool_calls:
        return "K. POLICY_OR_CONSTRAINT_FAILURE", "Model failed to authenticate the user at the start of the conversation."

    if not tool_calls and len(messages) > 3:
        return "B. MISSING_TOOL_CALL", "Model engaged in conversation but never called any tools."

    # General redundancy
    if len(tool_calls) > 10:
        return "I. INFINITE_OR_REDUNDANT_LOOP", "Model made excessive tool calls without resolving the task."
        
    if "###STOP###" in str(messages):
        return "H. PREMATURE_TERMINATION", "The conversation ended prematurely before the task was completed."

    return "M. OTHER", "Failed for unknown reasons not caught by simple heuristics."

results = []
for task in data:
    if task.get('reward') == 1.0:
        continue
    
    cat, exp = get_category_and_explanation(task)
    results.append({
        'task_id': task.get('task_id'),
        'category': cat,
        'explanation': exp,
        'expected_actions': [a['name'] for a in task.get('info', {}).get('task', {}).get('actions', [])]
    })

with open('heuristic_results.json', 'w') as f:
    json.dump(results, f, indent=2)

# Print summary
from collections import Counter
counts = Counter([r['category'] for r in results])
for k, v in counts.most_common():
    print(f"{k}: {v}")
