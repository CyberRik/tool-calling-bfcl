"""Check remote BFCL validation experiment status."""
from __future__ import annotations

import json
import paramiko

HOST = "192.168.179.28"
USER = "team-a"
PASSWORD = "internship"
REPO = "/home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM"


def run(ssh: paramiko.SSHClient, cmd: str) -> str:
    _, stdout, stderr = ssh.exec_command(cmd)
    return (stdout.read() + stderr.read()).decode("utf-8", "replace")


def main() -> None:
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, username=USER, password=PASSWORD, timeout=30)

    sections = {
        "PROCESSES": "pgrep -af run_bfcl_validation || true; pgrep -af eval_bfcl || true; pgrep -af 'bfcl generate' || true; pgrep -af train.py || true",
        "FC_EVAL_LOG": f"tail -40 {REPO}/outputs/logs/bfcl_validation_fc_eval.log 2>/dev/null || echo '(no log)'",
        "FC_REPORT": f"cat {REPO}/outputs/bfcl_validation_fc_handler_report.json 2>/dev/null || echo '(not yet)'",
        "FC_SUMMARY": f"cat {REPO}/outputs/bfcl_metrics_blended_exp2_fc_handler/summary.json 2>/dev/null || echo '(not yet)'",
        "TRAIN_LOG": f"tail -15 {REPO}/outputs/logs/bfcl_validation_train.log 2>/dev/null || echo '(not started)'",
        "POST_REPORT": f"cat {REPO}/outputs/bfcl_validation_post_train_report.json 2>/dev/null || echo '(not yet)'",
        "COMPARISON": f"cat {REPO}/outputs/bfcl_validation_comparison.json 2>/dev/null || echo '(not yet)'",
        "PREVIOUS_BASELINE": f"cat {REPO}/outputs/bfcl_metrics_blended_exp2_multiturn/summary.json 2>/dev/null",
    }

    for title, cmd in sections.items():
        print(f"\n=== {title} ===")
        print(run(ssh, cmd))

    ssh.close()


if __name__ == "__main__":
    main()
