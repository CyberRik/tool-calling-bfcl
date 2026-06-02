import sys
p = "/home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM/outputs/logs/format_exp.log"
data = open(p, "rb").read().decode("utf-8", errors="replace").encode("ascii", errors="replace")
lines = data.split(b"\n")
keywords = [b"Loading base", b"Resized", b"ERROR", b"adapter",
            b"FINAL", b"Training", b"62/62", b"epoch", b"Cleaning",
            b"Done", b"merge", b"Saving", b"checkpoint", b"bfcl_format"]
for l in lines:
    s = l.strip()
    if any(k in s for k in keywords) and len(s) < 200:
        sys.stdout.buffer.write(s + b"\n")
