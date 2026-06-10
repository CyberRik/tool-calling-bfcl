import re

with open("src/toolcall_lm/eval/bfcl_runner.py", "r") as f:
    content = f.read()

old_block = """    if cfg.eval.get("gpu_memory_utilization"):
        cmd += ["--gpu-memory-utilization", str(cfg.eval.gpu_memory_utilization)]

    if cfg.eval.backend == "local":"""

new_block = """    if cfg.eval.get("gpu_memory_utilization"):
        cmd += ["--gpu-memory-utilization", str(cfg.eval.gpu_memory_utilization)]

    if cfg.eval.backend == "local":
        cmd += ["--max-model-len", "131072"]"""

content = content.replace(old_block, new_block)

with open("src/toolcall_lm/eval/bfcl_runner.py", "w") as f:
    f.write(content)
