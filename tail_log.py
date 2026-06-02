import sys
p = '/home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM/outputs/logs/format_exp.log'
with open(p, 'rb') as f:
    data = f.read()
lines = data.split(b'\n')
for l in lines[-20:]:
    clean = bytes(b if b == 10 or (32 <= b < 127) else 46 for b in l)
    sys.stdout.buffer.write(clean + b'\n')
