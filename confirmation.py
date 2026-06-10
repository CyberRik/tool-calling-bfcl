import json

data = json.load(open('outputs/taubench_exp3_final/retail/tool-calling-merged_toolmind_exp3_final-0.0_range_0--1_user-merged_toolmind_exp3_final-llm_0609113110.json'))

confirmation_required_tools = {'cancel_pending_order', 'modify_pending_order_items', 'modify_pending_order_payment', 'modify_pending_order_address', 'return_delivered_order_items', 'exchange_delivered_order_items', 'modify_user_address'}

req_count = 0
requested_count = 0
skipped_count = 0

for task in data:
    expected_actions = [a['name'] for a in task.get('info', {}).get('task', {}).get('actions', [])]
    needs_confirm = any(a in confirmation_required_tools for a in expected_actions)
    
    if needs_confirm:
        req_count += 1
        
    tool_calls = []
    messages = []
    for msg in task.get('traj', []):
        if msg.get('role') == 'assistant':
            if msg.get('tool_calls'):
                for tc in msg['tool_calls']:
                    try:
                        tool_calls.append(tc['function']['name'])
                    except:
                        pass
            else:
                messages.append(msg.get('content', '').lower())
                
    called_confirm_tool = any(t in confirmation_required_tools for t in tool_calls)
    if called_confirm_tool:
        # Check if asked for confirmation before
        asked = any('confirm' in m or 'proceed' in m or 'yes' in m for m in messages)
        if asked:
            requested_count += 1
        else:
            skipped_count += 1

print(f"Tasks where confirmation was required (based on expected actions): {req_count}")
print(f"Tasks where confirmation was requested before calling a modifying tool: {requested_count}")
print(f"Tasks where modifying tool was called and confirmation was skipped: {skipped_count}")
