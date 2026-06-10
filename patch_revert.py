with open("src/toolcall_lm/eval/bfcl_runner.py", "r") as f:
    content = f.read()

content = content.replace("        cmd += [\"--max-model-len\", \"131072\"]\n", "")

with open("src/toolcall_lm/eval/bfcl_runner.py", "w") as f:
    f.write(content)
