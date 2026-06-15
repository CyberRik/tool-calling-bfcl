#!/usr/bin/env bash
set -uo pipefail
cd /home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM
RES=runtime/perf_audit.jsonl
: > "$RES"
DRUN() {
  docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=32g \
    -v "$(pwd):/workspace" -w /workspace \
    -v /home/team-a/Desktop/qwen3:/home/team-a/Desktop/qwen3:ro \
    -e PYTHONPATH=/workspace/src toolcall-unsloth:latest \
    python scripts/perf_audit_bench.py "$@"
}
run() { # tag quant gc batch timed
  echo "===== CONFIG $1 ($(date +%T)) ====="
  DRUN --quant "$2" --gc "$3" --batch "$4" --seq 8192 --warmup 2 --timed "$5" \
       --out "$RES" --tag "$1" 2>&1 | grep -iE "RESULT|error|traceback|out of memory|OutOfMemory|cannot|killed" | tail -8
  echo "----- end $1 -----"
}
run nf4_gc_b4    nf4  true  4 5
run nf4_nogc_b4  nf4  false 4 5
run bf16_gc_b4   bf16 true  4 5
run bf16_nogc_b4 bf16 false 4 5
run nf4_gc_b8    nf4  true  8 4
run bf16_nogc_b8 bf16 false 8 3
echo "===== SWEEP DONE ($(date +%T)) ====="
