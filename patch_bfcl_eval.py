import re

with open("src/toolcall_lm/eval/bfcl_runner.py", "r") as f:
    content = f.read()

# 1. Update _build_env to inject VLLM_MAX_MODEL_LEN intelligently
env_old = """def _build_env(cfg: DotDict) -> dict:
    \"\"\"Environment for the bfcl subprocess.\"\"\"
    env = os.environ.copy()
    if cfg.eval.backend == "openai":"""

env_new = """def _build_env(cfg: DotDict) -> dict:
    \"\"\"Environment for the bfcl subprocess.\"\"\"
    env = os.environ.copy()
    
    # Intelligently set max_model_len to prevent vLLM KV cache starvation
    cats = cfg.eval.get("categories", [])
    if "all" in cats or any("long_context" in c for c in cats):
        env["VLLM_MAX_MODEL_LEN"] = "131072"
    else:
        env["VLLM_MAX_MODEL_LEN"] = "8192"

    if cfg.eval.backend == "openai":"""

content = content.replace(env_old, env_new)

# 2. Update _build_generate_cmd to add --num-threads
cmd_old = """        "--result-dir", str(results_dir),
        "--temperature", str(cfg.eval.temperature),
    ]"""

cmd_new = """        "--result-dir", str(results_dir),
        "--temperature", str(cfg.eval.temperature),
        "--num-threads", "32",
    ]"""

content = content.replace(cmd_old, cmd_new)

with open("src/toolcall_lm/eval/bfcl_runner.py", "w") as f:
    f.write(content)
