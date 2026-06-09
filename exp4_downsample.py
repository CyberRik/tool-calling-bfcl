import json
import random
from collections import defaultdict, Counter

def classify(row):
    tc_len = 0
    unique_tc = 0
    
    for msg in row.get("messages", []):
        if msg.get("role") == "assistant" and "tool_calls" in msg:
            tc_list = msg["tool_calls"]
            if len(tc_list) > tc_len:
                tc_len = len(tc_list)
                unique_tc = len(set(tc["function"]["name"] for tc in tc_list))
                
    if tc_len > 1:
        if unique_tc > 1:
            if tc_len > unique_tc:
                return "parallel_multiple"
            else:
                return "multiple"
        else:
            return "parallel"
    elif tc_len == 1:
        return "simple_python"
    else:
        return "other"

def get_tool_names(row):
    return tuple(sorted(t["function"]["name"] for t in row.get("tools", [])))

def round_robin_sample(rows, target_count):
    if target_count >= len(rows):
        return rows
        
    # Group by tool combination to preserve diversity
    groups = defaultdict(list)
    for row in rows:
        groups[get_tool_names(row)].append(row)
        
    # Sort groups internally deterministically
    for key in groups:
        groups[key].sort(key=lambda x: str(x.get('messages', [])))
        
    # Sort group keys by size ascending (rarest first), then alphabetically to break ties deterministically
    group_keys = sorted(list(groups.keys()), key=lambda k: (len(groups[k]), str(k)))
    
    sampled = []
    group_indices = {k: 0 for k in group_keys}
    
    # Keep pulling one from each group in a round-robin fashion
    while len(sampled) < target_count:
        added_this_round = False
        for k in group_keys:
            if len(sampled) >= target_count:
                break
            if group_indices[k] < len(groups[k]):
                sampled.append(groups[k][group_indices[k]])
                group_indices[k] += 1
                added_this_round = True
        
        if not added_this_round:
            # Should never happen if target_count < len(rows)
            break
            
    return sampled

def main():
    input_file = 'data/train/processed/train.jsonl'
    output_file = 'exp4_base_30k.jsonl'
    
    rows = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                
    cat_to_rows = defaultdict(list)
    for row in rows:
        cat_to_rows[classify(row)].append(row)
        
    print("=== Original Counts ===")
    for cat, r in cat_to_rows.items():
        print(f"{cat}: {len(r)}")
        
    # Target 30k downsampling
    # 1. Keep 100% of parallel_multiple
    # 2. Keep at least 90% of parallel
    # 3. Keep at least 90% of multiple
    # 4. Remove primarily from simple_python
    
    # Let's do exactly 90% for parallel and multiple to leave maximum room for simple_python
    targets = {
        "parallel_multiple": len(cat_to_rows["parallel_multiple"]),
        "other": len(cat_to_rows["other"]),
        "parallel": int(len(cat_to_rows["parallel"]) * 0.90),
        "multiple": int(len(cat_to_rows["multiple"]) * 0.90),
    }
    
    remaining = 30000 - sum(targets.values())
    targets["simple_python"] = remaining
    
    print("\n=== Target Counts & Expected Retained Percentages ===")
    for cat, target in targets.items():
        pct = (target / len(cat_to_rows[cat]) * 100) if cat_to_rows[cat] else 0
        print(f"{cat}: {target} ({pct:.2f}% retained)")
        
    final_rows = []
    for cat in targets:
        sampled = round_robin_sample(cat_to_rows[cat], targets[cat])
        final_rows.extend(sampled)
        
    assert len(final_rows) == 30000, f"Expected 30000 rows, got {len(final_rows)}"
    
    # Final deterministic sort
    final_rows.sort(key=lambda x: str(x.get('messages', [])))
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for row in final_rows:
            f.write(json.dumps(row) + '\n')
            
    print(f"\nSuccessfully wrote {len(final_rows)} to {output_file}")
    
    # Validation
    final_cat_counts = Counter()
    for row in final_rows:
        final_cat_counts[classify(row)] += 1
        
    print("\n=== Final Validation Counts ===")
    for cat, count in final_cat_counts.items():
        print(f"{cat}: {count}")

if __name__ == '__main__':
    main()