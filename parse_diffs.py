import re

with open('/tmp/micro_diffs_ab.txt', 'r', encoding='utf-8') as f:
    content = f.read()

commits = re.split(r'(?=^COMMIT:)', content, flags=re.MULTILINE)

for commit in commits:
    if not commit.strip(): continue
    lines = commit.split('\n')
    hash_ = lines[0].replace('COMMIT: ', '').strip()
    date_ = ''
    msg_ = ''
    files = set()
    diff_summary = []
    
    for line in lines:
        if line.startswith('DATE:'):
            date_ = line.replace('DATE: ', '').strip()
        elif line.startswith('MESSAGE:'):
            msg_ = line.replace('MESSAGE: ', '').strip()
        elif line.startswith('diff --git'):
            parts = line.split(' ')
            if len(parts) >= 3:
                files.add(parts[2][2:]) # remove a/
        elif line.startswith('+') and not line.startswith('+++'):
            if len(diff_summary) < 20: # keep it short
                diff_summary.append(line.strip()[:100])
        elif line.startswith('-') and not line.startswith('---'):
            if len(diff_summary) < 20:
                diff_summary.append(line.strip()[:100])
                
    print(f"## Commit: {hash_}")
    print(f"Date: {date_}")
    print(f"Commit Message: {msg_}")
    print(f"Files Modified: {', '.join(files)}")
    print(f"Diff sample: {diff_summary}")
    print("-" * 40)
