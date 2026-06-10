import json

data = json.load(open('outputs/taubench_exp3_final/retail/tool-calling-merged_toolmind_exp3_final-0.0_range_0--1_user-merged_toolmind_exp3_final-llm_0609113110.json'))

out_lines = []
for idx, task in enumerate(data):
    if task.get('reward') == 1.0:
        continue
        
    out_lines.append(f"=== Task ID: {task.get('task_id')} ===")
    
    # Just grab first 6 messages
    for msg in task.get('traj', [])[:10]:
        role = msg.get('role')
        content = msg.get('content', '')
        if content and '<think>' in content:
            content = content.split('</think>')[-1].strip()
            
        if role == 'user':
            out_lines.append(f"U: {content}")
        elif role == 'assistant':
            if msg.get('tool_calls'):
                for tc in msg['tool_calls']:
                    try:
                        args = tc['function']['arguments']
                        name = tc['function']['name']
                        out_lines.append(f"M-TOOL: {name}({args})")
                    except:
                        pass
            else:
                out_lines.append(f"M: {content}")
        elif role == 'tool':
            out_lines.append(f"T: {content[:100]}...")
    
    out_lines.append("\n")
    if len(out_lines) > 200:
        break

with open('preview.txt', 'w') as f:
    f.write("\n".join(out_lines))
