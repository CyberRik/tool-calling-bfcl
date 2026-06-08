"""Sync local ToolCallLM code to the remote GPU host (excludes large data/cache).

Default mode syncs only git-changed files (fast). Use --all for a full tree sync.

Environment overrides:
  REMOTE_SSH_HOST      (default: 192.168.179.28)
  REMOTE_SSH_USER      (default: team-a)
  REMOTE_SSH_PASSWORD  (default: internship)
  REMOTE_REPO          (default: .../ToolCallLM_finetune/ToolCallLM)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import paramiko

HOST = os.environ.get("REMOTE_SSH_HOST", "192.168.179.28")
USER = os.environ.get("REMOTE_SSH_USER", "team-a")
PASSWORD = os.environ.get("REMOTE_SSH_PASSWORD", "internship")
REMOTE_REPO = os.environ.get(
    "REMOTE_REPO", "/home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM"
)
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


def current_branch() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=LOCAL_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def collect_all_files() -> list[Path]:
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


def _paths_from_git_output(text: str) -> list[Path]:
    rels: set[Path] = set()
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        rel = Path(line)
        if should_skip(rel):
            continue
        if (LOCAL_ROOT / rel).is_file():
            rels.add(rel)
    return sorted(rels)


def collect_worktree_files() -> list[Path]:
    """Uncommitted changes: modified, added, untracked."""
    result = subprocess.run(
        ["git", "status", "--porcelain", "-uall"],
        cwd=LOCAL_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    rels: set[Path] = set()
    for line in result.stdout.splitlines():
        if len(line) < 4:
            continue
        path_str = line[3:].strip()
        if " -> " in path_str:
            path_str = path_str.split(" -> ", 1)[1]
        rel = Path(path_str)
        if rel.is_dir() or should_skip(rel):
            continue
        if (LOCAL_ROOT / rel).is_file():
            rels.add(rel)
    return sorted(rels)


def collect_unpushed_files(upstream: str) -> list[Path]:
    """Files touched in local commits not yet on upstream (e.g. origin/dora)."""
    result = subprocess.run(
        ["git", "diff", "--name-only", f"{upstream}..HEAD"],
        cwd=LOCAL_ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return []
    return _paths_from_git_output(result.stdout)


def collect_sync_files(upstream: str = "origin/dora") -> list[Path]:
    """Worktree changes plus files in commits ahead of upstream."""
    rels = set(collect_worktree_files()) | set(collect_unpushed_files(upstream))
    return sorted(rels)


def collect_changed_files() -> list[Path]:
    """Alias for worktree-only changes (legacy)."""
    return collect_worktree_files()


def sync_files(files: list[Path]) -> int:
    if not files:
        print("No files to sync.")
        return 0

    print(f"Syncing {len(files)} file(s) -> {USER}@{HOST}:{REMOTE_REPO}")

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, username=USER, password=PASSWORD, timeout=30)
    sftp = ssh.open_sftp()

    for i, rel in enumerate(files, 1):
        local = LOCAL_ROOT / rel
        if not local.is_file():
            print(f"  skip (missing): {rel.as_posix()}")
            continue
        remote = f"{REMOTE_REPO}/{rel.as_posix()}"
        remote_dir = "/".join(remote.split("/")[:-1])
        try:
            sftp.stat(remote_dir)
        except FileNotFoundError:
            ssh.exec_command(f'mkdir -p "{remote_dir}"')[1].channel.recv_exit_status()
        sftp.put(str(local), remote)
        print(f"  {i}/{len(files)}  {rel.as_posix()}")

    sftp.close()
    ssh.close()
    print("GPU sync complete.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sync ToolCallLM to the DGX Spark host.")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Sync the full repo tree (default: git-changed files only).",
    )
    parser.add_argument(
        "--branch",
        default="",
        help="Require current git branch (e.g. dora). Exit if mismatch.",
    )
    parser.add_argument(
        "--upstream",
        default="origin/dora",
        help="Compare unpushed commits against this ref (default: origin/dora).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.branch:
        branch = current_branch()
        if branch != args.branch:
            print(
                f"ERROR: expected branch '{args.branch}', on '{branch}'.",
                file=sys.stderr,
            )
            return 1

    if args.all:
        files = collect_all_files()
    else:
        files = collect_sync_files(args.upstream)

    return sync_files(files)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
