"""Sanitize process environment variables loaded from .env / docker --env-file.

Docker's ``--env-file`` passes values verbatim and does NOT strip inline
comments. A line like::

    WANDB_MODE=online  # disable without removing key

becomes the literal value ``online  # disable...``, which W&B's pydantic
Settings rejects. python-dotenv strips those comments when it loads .env
inside Python, but vars injected by Docker are already polluted before
Python starts.

Call ``sanitize_process_env()`` immediately after ``load_dotenv()`` in any
entrypoint (scripts/train.py, demo/tools.py, etc.).
"""

from __future__ import annotations

import os
import re

# Vars commonly set in .env that must be plain scalars for downstream libs.
_SCALAR_ENV_VARS = (
    "WANDB_MODE",
    "WANDB_API_KEY",
    "WANDB_PROJECT",
    "WANDB_ENTITY",
    "WANDB_RUN_GROUP",
    "WANDB_TAGS",
    "WANDB_NOTES",
    "BASE_MODEL",
    "HF_HOME",
    "DATA_DIR",
    "OUTPUT_DIR",
    "NOTIFICATIONS_ENABLED",
)

_VALID_WANDB_MODES = frozenset({"online", "offline", "shared", "disabled", "dryrun", "run"})

_INLINE_COMMENT_RE = re.compile(r"\s+#.*$")


def _strip_inline_comment(value: str) -> str:
    """Remove trailing inline comments and surrounding quotes."""
    return _INLINE_COMMENT_RE.sub("", value).strip().strip('"').strip("'")


def sanitize_process_env() -> None:
    """Normalize env vars in ``os.environ`` (in-place, idempotent)."""
    for var in _SCALAR_ENV_VARS:
        if var not in os.environ:
            continue
        clean = _strip_inline_comment(os.environ[var])
        if clean:
            os.environ[var] = clean
        else:
            del os.environ[var]

    mode = os.environ.get("WANDB_MODE", "online").lower()
    if mode not in _VALID_WANDB_MODES:
        # Drop invalid mode; W&B will default to online when a key is present.
        os.environ.pop("WANDB_MODE", None)


def write_docker_env_file(src: str | os.PathLike = ".env",
                          dst: str | os.PathLike | None = None) -> str:
    """Parse ``.env`` with python-dotenv and write a docker-safe env file.

    Returns the path to the written file. When ``dst`` is None, uses a temp
    file in the system temp directory.
    """
    from dotenv import dotenv_values

    src_path = os.fspath(src)
    values = dotenv_values(src_path)
    if not values:
        raise FileNotFoundError(f"No values loaded from {src_path}")

    if dst is None:
        import tempfile
        fd, dst_path = tempfile.mkstemp(prefix="toolcall-docker-env.", suffix="")
        os.close(fd)
    else:
        dst_path = os.fspath(dst)

    lines: list[str] = []
    for key, val in values.items():
        if val is None:
            continue
        s = str(val).strip()
        if s:
            lines.append(f"{key}={s}")

    with open(dst_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    return dst_path
