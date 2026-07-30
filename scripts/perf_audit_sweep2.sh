#!/usr/bin/env bash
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
run() { # tag quant engine gc batch timed
  echo "===== CONFIG $1 ($(date +%T)) ====="
  DRUN --quant "$2" --engine "$3" --gc "$4" --batch "$5" --seq 8192 --warmup 2 --timed "$6" \
       --out "$RES" --tag "$1" > "reports/logs/log_$1.txt" 2>&1
  echo "exit=$? ; $(grep RESULT reports/logs/log_$1.txt | tail -1)"
  echo "----- end $1 -----"
}
run nf4_nogc_b4   nf4  unsloth false 4 5
run bf16hf_gc_b4   bf16 hf      true  4 5
run bf16hf_nogc_b4 bf16 hf      false 4 5
run nf4hf_gc_b4    nf4  hf      true  4 5
echo "===== SWEEP2 DONE ($(date +%T)) ====="
