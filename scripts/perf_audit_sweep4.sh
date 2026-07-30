#!/usr/bin/env bash
set -uo pipefail
cd /home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM
RES=runtime/perf_audit.jsonl
IMG=toolcall-unsloth:latest
COMMON=(--rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=32g \
  -v "$(pwd):/workspace" -w /workspace -v /home/team-a/Desktop/qwen3:/home/team-a/Desktop/qwen3:ro \
  -e PYTHONPATH=/workspace/src)

# --- BF16 via Unsloth, torchao REMOVED so the peft/unsloth torchao gate is skipped ---
echo "===== CONFIG bf16_uns_gc_b4_8192 ($(date +%T)) ====="
docker run "${COMMON[@]}" "$IMG" bash -lc \
  "pip uninstall -y torchao >/dev/null 2>&1; python scripts/perf_audit_bench.py --quant bf16 --engine unsloth --gc true --batch 4 --seq 8192 --warmup 2 --timed 5 --out $RES --tag bf16_uns_gc_b4_8192" \
  > reports/logs/log_bf16_uns_gc_b4_8192.txt 2>&1
echo "exit=$? ; $(grep -E "RESULT|MEMGUARD|Error" reports/logs/log_bf16_uns_gc_b4_8192.txt | tail -1)"
echo "----- end bf16_uns_gc_b4_8192 -----"

DRUN() { docker run "${COMMON[@]}" "$IMG" python scripts/perf_audit_bench.py "$@"; }
run() { # tag quant gc batch seq timed
  echo "===== CONFIG $1 ($(date +%T)) ====="
  DRUN --quant "$2" --engine unsloth --gc "$3" --batch "$4" --seq "$5" --warmup 2 --timed "$6" \
       --out "$RES" --tag "$1" > "reports/logs/log_$1.txt" 2>&1
  echo "exit=$? ; $(grep -E "RESULT|MEMGUARD" reports/logs/log_$1.txt | tail -1)"
  echo "----- end $1 -----"
}
# GC recompute cost isolated at seq 2048 (GC-off fits here)
run nf4_gcon_b4_2048  nf4 true  4 2048 5
run nf4_gcoff_b4_2048 nf4 false 4 2048 5
echo "===== SWEEP4 DONE ($(date +%T)) ====="
