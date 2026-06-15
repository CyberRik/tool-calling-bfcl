#!/usr/bin/env bash
set -uo pipefail
cd /home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM
run_arm() {
  cfg=$1; tag=$2
  echo "===== ARM $tag ($(date +%T)) ====="
  /usr/bin/time -v docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=32g \
    -v "$(pwd):/workspace" -w /workspace -v /home/team-a/Desktop/qwen3:/home/team-a/Desktop/qwen3:ro \
    -e PYTHONPATH=/workspace/src -e WANDB_MODE=disabled -e WANDB_DISABLED=true \
    toolcall-unsloth:latest python scripts/train.py -c "$cfg" --resume none > "runtime/ab_$tag.log" 2>&1
  echo "exit=$?"
  grep -aoE "(train_runtime|train_samples_per_second|train_steps_per_second).{0,18}" "runtime/ab_$tag.log" | tail -6
  echo "----- end $tag -----"
}
run_arm configs/_ab_gbl_off.yaml off
run_arm configs/_ab_gbl_on.yaml  on
echo "===== AB DONE ($(date +%T)) ====="
