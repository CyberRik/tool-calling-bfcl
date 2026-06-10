import json

def condense_trajectory(task):
    out = []
    out.append(f"Task ID: {task.get('task_id')}")
    
    messages = task.get('traj', [])
    
    # Process messages
    seen_messages = set()
    for msg in messages:
        role = msg.get('role')
        content = msg.get('content', '')
        
        # remove think tag for cleaner printing
        if content and '<think>' in content:
            content = content.split('</think>')[-1].strip()
            
        if role == 'user':
            text = f"User: {content}"
            if text not in seen_messages:
                out.append(text)
                seen_messages.add(text)
        elif role == 'assistant':
            if msg.get('tool_calls'):
                for tc in msg['tool_calls']:
                    try:
                        args = tc['function']['arguments']
                        name = tc['function']['name']
                        text = f"Model calls {name}({args})"
                        if text not in seen_messages:
                            out.append(text)
                            seen_messages.add(text)
                    except:
                        pass
            else:
                text = f"Model: {content}"
                if text not in seen_messages:
                    out.append(text)
                    seen_messages.add(text)
        elif role == 'tool':
            text = f"Tool {msg.get('name')} returns: {content[:100]}..."
            if text not in seen_messages:
                out.append(text)
                seen_messages.add(text)
            
    out.append("---")
    return "\n".join(out)

data = json.load(open('outputs/taubench_exp3_final/retail/tool-calling-merged_toolmind_exp3_final-0.0_range_0--1_user-merged_toolmind_exp3_final-llm_0609113110.json'))

failed_tasks = []
for d in data:
    if d.get('reward') != 1.0:
        failed_tasks.append(d)

with open('condensed_dedup.txt', 'w') as f:
    for t in failed_tasks[:10]: # Just look at the first 10 for now
        f.write(condense_trajectory(t) + "\n")
