import re

filepath = ".venv/lib/python3.12/site-packages/bfcl_eval/model_handler/local_inference/base_oss_handler.py"
with open(filepath, "r") as f:
    content = f.read()

old_block = """                            "--gpu-memory-utilization",
                            str(gpu_memory_utilization),
                            "--trust-remote-code",
                        ]"""

new_block = """                            "--gpu-memory-utilization",
                            str(gpu_memory_utilization),
                            "--trust-remote-code",
                            "--max-model-len",
                            "131072",
                        ]"""

content = content.replace(old_block, new_block)

with open(filepath, "w") as f:
    f.write(content)
