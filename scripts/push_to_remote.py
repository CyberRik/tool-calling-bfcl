"""Sync local ToolCallLM code to the remote GPU host (excludes large data/cache)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import paramiko

HOST = "192.168.179.28"
USER = "team-a"
PASSWORD = "internship"
REMOTE_REPO = "/home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM"
LOCAL_ROOT = Path(__file__).resolve().parents[1]

SKIP_DIRS = {
    ".git", ".venv", "venv", "__pycache__", ".hf_cache", "node_modules",
    ".pytest_cache", ".mypy_cache", "outputs", "wandb",
}
SKIP_SUFFIX = {".pyc", ".pyo"}
SKIP_PATH_PREFIXES = [
    ("data", "xlam"),
    ("data", "toolace"),
    ("data", "bfcl"),
    ("data", "train", "processed"),
    ("data", "train", "raw"),
]


def should_skip(rel: Path) -> bool:
    parts = rel.parts
    for prefix in SKIP_PATH_PREFIXES:
        if len(parts) >= len(prefix) and parts[: len(prefix)] == prefix:
            return True
    if any(p in SKIP_DIRS for p in parts):
        return True
    return rel.suffix in SKIP_SUFFIX


def collect_files() -> list[Path]:
    out: list[Path] = []
    for root, dirs, filenames in os.walk(LOCAL_ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        root_path = Path(root)
        for fn in filenames:
            rel = (root_path / fn).relative_to(LOCAL_ROOT)
            if should_skip(rel):
                continue
            out.append(rel)
    return sorted(out)


def main() -> int:
    files = collect_files()
    print(f"Syncing {len(files)} files -> {USER}@{HOST}:{REMOTE_REPO}")

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, username=USER, password=PASSWORD, timeout=30)
    sftp = ssh.open_sftp()

    for i, rel in enumerate(files, 1):
        local = LOCAL_ROOT / rel
        remote = f"{REMOTE_REPO}/{rel.as_posix()}"
        remote_dir = "/".join(remote.split("/")[:-1])
        try:
            sftp.stat(remote_dir)
        except FileNotFoundError:
            ssh.exec_command(f'mkdir -p "{remote_dir}"')[1].channel.recv_exit_status()
        sftp.put(str(local), remote)
        if i % 50 == 0 or i == len(files):
            print(f"  {i}/{len(files)}  {rel.as_posix()}")

    sftp.close()
    ssh.close()
    print("Push complete.")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
