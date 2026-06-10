import re

with open('/tmp/micro_diffs_ab.txt', 'r', encoding='utf-8') as f:
    content = f.read()

commits = re.split(r'(?=^COMMIT:)', content, flags=re.MULTILINE)

for commit in commits[4:]:
    if not commit.strip(): continue
    lines = commit.split('\n')
    hash_ = lines[0].replace('COMMIT: ', '').strip()
    print(f"## Commit: {hash_}")
    for line in lines[1:]:
        if line.startswith('diff --git') or line.startswith('+') or line.startswith('-'):
            if not line.startswith('---') and not line.startswith('+++'):
                print(line)
    print("=" * 40)
