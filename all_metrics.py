import json, os

BASE = '/home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM'

def read_metrics(met_dir, label):
    print("=== " + label + " ===")
    if not os.path.exists(met_dir):
        print("  NOT FOUND")
        return
    files = os.listdir(met_dir)
    print("  Files: " + str(files[:8]))

    summ = met_dir + '/summary.json'
    if os.path.exists(summ):
        with open(summ) as f:
            d = json.load(f)
        print("  Summary: " + str(d))
        return

    for root, dirs, fnames in os.walk(met_dir):
        for fname in fnames:
            if 'score' in fname and fname.endswith('.json'):
                path = root + '/' + fname
                with open(path) as f:
                    lines = [l for l in f if l.strip()]
                if lines:
                    d = json.loads(lines[0])
                    print("  " + fname + ": acc=" + str(d.get('accuracy')) +
                          " correct=" + str(d.get('correct_count')) +
                          "/" + str(d.get('total_count')))

dirs_to_check = [
    (BASE + '/outputs/bfcl_metrics_blended_exp2_fc_handler', 'FC Handler (Exp1 - blended model)'),
    (BASE + '/outputs/bfcl_metrics_fc_mode_test', 'FC Mode Test (my script)'),
    (BASE + '/outputs/bfcl_metrics_bfcl_format_test', 'BFCL Format FT (Exp2 - my run)'),
    (BASE + '/outputs/bfcl_metrics_blended_exp2_multiturn', 'Baseline Blended (old run)'),
]
for d, label in dirs_to_check:
    read_metrics(d, label)
    print()

print("=== FC RESULT ANALYSIS (turn count vs expected) ===")
fc_dir = BASE + '/outputs/bfcl_results_blended_exp2_fc_handler/Qwen_Qwen3-8B-FC/multi_turn'
expected_by_cat = {'multi_turn_base': 4, 'multi_turn_miss_func': 5}

for fname in sorted(os.listdir(fc_dir)):
    path = fc_dir + '/' + fname
    with open(path) as f:
        lines = [l for l in f if l.strip()]
    cat = fname.replace('BFCL_v4_', '').replace('_result.json', '')
    exp = expected_by_cat.get(cat, '?')

    turn_counts = {}
    total = 0
    for l in lines:
        d = json.loads(l)
        result = d.get('result', [])
        n = len(result)
        turn_counts[n] = turn_counts.get(n, 0) + 1
        total += 1

    print(cat + " (n=" + str(total) + ", expected=" + str(exp) + " turns):")
    for k in sorted(turn_counts):
        pct = turn_counts[k] / total * 100
        print("  " + str(k) + " turns: " + str(turn_counts[k]) + " (" + str(round(pct, 1)) + "%)")
