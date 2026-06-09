import json
from collections import Counter

def classify(row):
    tools = row.get('tools', [])
    num_tools = len(tools)
    
    max_tc_len = 0
    max_unique_tc = 0
    for m in row.get('messages', []):
        if m.get('role') == 'assistant' and m.get('tool_calls'):
            tc_list = m['tool_calls']
            tc_len = len(tc_list)
            unique_tc = len(set(tc['function']['name'] for tc in tc_list))
            if tc_len > max_tc_len:
                max_tc_len = tc_len
            if unique_tc > max_unique_tc:
                max_unique_tc = unique_tc

    if num_tools == 1:
        if max_tc_len == 1:
            return "simple_python"
        elif max_tc_len > 1:
            return "parallel"
        else:
            return "other"
    elif num_tools > 1:
        if max_tc_len == 1:
            return "multiple"
        elif max_tc_len > 1:
            if max_unique_tc > 1:
                return "parallel_multiple"
            else:
                return "parallel" # wait, if num_tools > 1 and unique called = 1 but max_tc_len > 1, is it parallel or parallel_multiple?
        else:
            return "other"
    else:
        return "other"

counts = Counter()
with open('data/train/processed/train.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        cat = classify(row)
        counts[cat] += 1

print(counts)
