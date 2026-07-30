#!/usr/bin/env bash
# Memory-SAFE re-run after the box reboot. NEVER runs GC-off at seq 8192 (that is
# the regime that hung the host — 36 layers x b4 x 8192 activations exceed the
# unified pool). The memguard in perf_audit_bench.py also hard-aborts the process
# before MemAvailable runs out, so a mistake kills the run, not the box.
#
# Answers the 3 pending measurements:
#   - BF16 step time @ b4/s8192 (via plain-HF engine; Unsloth BF16 is torchao-blocked)
#   - engine control: NF4 via HF vs NF4 via Unsloth (already 54.5s)
#   - GC recompute COST, isolated at seq 2048 where GC-off safely fits
set -uo pipefail
cd /home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM
RES=runtime/perf_audit.jsonl
DRUN() {
  docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=32g \
    -v "$(pwd):/workspace" -w /workspace \
    -v /home/team-a/Desktop/qwen3:/home/team-a/Desktop/qwen3:ro \
    -e PYTHONPATH=/workspace/src toolcall-unsloth:latest \
    python scripts/perf_audit_bench.py "$@"
}
run() { # tag quant engine gc batch seq timed
  echo "===== CONFIG $1 ($(date +%T)) ====="
  DRUN --quant "$2" --engine "$3" --gc "$4" --batch "$5" --seq "$6" --warmup 2 --timed "$7" \
       --out "$RES" --tag "$1" > "reports/logs/log_$1.txt" 2>&1
  echo "exit=$? ; $(grep -E 'RESULT|MEMGUARD' reports/logs/log_$1.txt | tail -1)"
  echo "----- end $1 -----"
}
# --- safe @ 8192: BF16 + NF4 controls, GC ON only ---
run bf16hf_gc_b4_8192 bf16 hf      true 4 8192 5
run nf4hf_gc_b4_8192  nf4  hf      true 4 8192 5
# --- GC recompute cost, isolated at seq 2048 (GC-off safely fits ~17 GiB) ---
run nf4_gcon_b4_2048  nf4  unsloth true  4 2048 5
run nf4_gcoff_b4_2048 nf4  unsloth false 4 2048 5
echo "===== SWEEP3 DONE ($(date +%T)) ====="
