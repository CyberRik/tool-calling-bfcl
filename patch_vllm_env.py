import re

filepath = ".venv/lib/python3.12/site-packages/bfcl_eval/model_handler/local_inference/base_oss_handler.py"
with open(filepath, "r") as f:
    content = f.read()

# Replace the hardcoded block with dynamic env lookup
old_block = """                            "--trust-remote-code",
                            "--max-model-len",
                            "131072",
                        ]"""

new_block = """                            "--trust-remote-code",
                        ] + (["--max-model-len", __import__("os").environ["VLLM_MAX_MODEL_LEN"]] if "VLLM_MAX_MODEL_LEN" in __import__("os").environ else [])"""

content = content.replace(old_block, new_block)

with open(filepath, "w") as f:
    f.write(content)
