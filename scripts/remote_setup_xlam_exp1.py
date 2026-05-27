"""One-shot remote setup for xLAM Experiment 1 (run from local repo root)."""

from __future__ import annotations

import sys
from pathlib import Path

import paramiko

HOST = "192.168.179.28"
USER = "team-a"
PASSWORD = "internship"
REPO = "/home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM"
VENV = "/home/team-a/Desktop/ToolCallLM_finetune/.venv"
PYTHON = f"{VENV}/bin/python"

LOCAL_ROOT = Path(__file__).resolve().parents[1]

UPLOADS = [
    "configs/train_xlam_exp1.yaml",
    "configs/eval_xlam_exp1.yaml",
    "configs/inference_xlam_exp1.yaml",
    "scripts/audit_xlam_dataset.py",
    "scripts/sanity_generate_exp1.py",
    "scripts/compare_taxonomy_deltas.py",
    "scripts/eval_bfcl.py",
    "scripts/failure_analysis.py",
    "docs/experiments/XLAM_EXP1_RUNBOOK.md",
]


def run(ssh: paramiko.SSHClient, cmd: str, timeout: int = 600) -> tuple[int, str, str]:
    print(f"\n$ {cmd}")
    _stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    code = stdout.channel.recv_exit_status()
    out = stdout.read().decode()
    err = stderr.read().decode()
    if out:
        print(out.rstrip())
    if err:
        print(err.rstrip(), file=sys.stderr)
    return code, out, err


def main() -> int:
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    print(f"Connecting to {USER}@{HOST} ...")
    ssh.connect(HOST, username=USER, password=PASSWORD, timeout=30)

    sftp = ssh.open_sftp()
    for rel in UPLOADS:
        local = LOCAL_ROOT / rel
        remote = f"{REPO}/{rel.replace(chr(92), '/')}"
        remote_dir = "/".join(remote.split("/")[:-1])
        try:
            sftp.stat(remote_dir)
        except FileNotFoundError:
            # mkdir -p via ssh
            run(ssh, f"mkdir -p {remote_dir}")
        print(f"Upload {rel} -> {remote}")
        sftp.put(str(local), remote)
    sftp.close()

    setup_script = f"""
set -e
cd {REPO}
export PATH="{VENV}/bin:$PATH"

# Fix BASE_MODEL path if pointing at wrong directory
if [ -f .env ]; then
  sed -i 's|/home/team-a/Desktop/toolcallLM/qwen3|/home/team-a/Desktop/qwen3|g' .env || true
fi

mkdir -p data/train/raw_disabled outputs/logs

# xLAM-only: remove ToolACE from training raw
if [ -f data/train/raw/toolace.jsonl ]; then
  mv data/train/raw/toolace.jsonl data/train/raw_disabled/toolace.jsonl
  echo "Moved toolace.jsonl out of train/raw"
fi
if [ -f data/train/raw/toy.jsonl ]; then
  mv data/train/raw/toy.jsonl data/train/raw_disabled/toy.jsonl
  echo "Moved toy.jsonl out of train/raw"
fi

echo "=== train/raw contents ==="
ls -la data/train/raw/

{PYTHON} scripts/preprocess_data.py -c configs/base.yaml
{PYTHON} scripts/audit_xlam_dataset.py
{PYTHON} scripts/inspect_data.py -c configs/base.yaml

echo ""
echo "=== READY FOR TRAINING ==="
echo "cd {REPO}"
echo "source {VENV}/bin/activate"
echo "{PYTHON} scripts/train.py -c configs/train_xlam_exp1.yaml 2>&1 | tee outputs/logs/xlam_exp1_train.log"
"""

    code, out, err = run(ssh, setup_script, timeout=900)
    ssh.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
