import json

data = json.load(open('outputs/taubench_exp3_final/retail/tool-calling-merged_toolmind_exp3_final-0.0_range_0--1_user-merged_toolmind_exp3_final-llm_0609113110.json'))

total_tasks = len(data)
solved_tasks = sum(1 for d in data if d.get('reward') == 1.0)
failed_tasks = total_tasks - solved_tasks

tasks_with_tools = 0
tool_counts = []

tool_usage_stats = {} 

for task in data:
    tool_calls = []
    for msg in task.get('traj', []):
        if msg.get('role') == 'assistant' and msg.get('tool_calls'):
            for tc in msg['tool_calls']:
                try:
                    name = tc['function']['name']
                    tool_calls.append(name)
                except:
                    pass
    
    if tool_calls:
        tasks_with_tools += 1
    tool_counts.append(len(tool_calls))
    
    unique_tools = set(tool_calls)
    for t in unique_tools:
        if t not in tool_usage_stats:
            tool_usage_stats[t] = {'count': 0, 'successes': 0}
        tool_usage_stats[t]['count'] += 1
        if task.get('reward') == 1.0:
            tool_usage_stats[t]['successes'] += 1

print(f"Total tasks: {total_tasks}")
print(f"Solved tasks: {solved_tasks}")
print(f"Failed tasks: {failed_tasks}")
print(f"Tasks with tool usage: {tasks_with_tools}")
print(f"Tasks without tool usage: {total_tasks - tasks_with_tools}")
print(f"Average number of tool calls per task: {sum(tool_counts)/len(tool_counts):.2f}")

print("\nTool Usage:")
for t, stats in sorted(tool_usage_stats.items(), key=lambda x: x[1]['count'], reverse=True):
    print(f"{t}: Used in {stats['count']} tasks, Success rate {stats['successes']/stats['count']*100:.1f}%")
