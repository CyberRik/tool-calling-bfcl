"""YAML config loader with `extends:` chains and dot-path access.

The convention: every concrete config inherits from `base.yaml` via a single
top-level `extends:` key. The loader walks the chain (parent first, child
overrides) and returns a single merged dictionary, which we then wrap in a
thin object so callers can do `cfg.train.learning_rate` instead of dict
lookups (less typo-prone in long files).

Design choices:
  - Merge is a deep dict merge: child wins at every leaf, but unmentioned
    parent keys are preserved.
  - Lists are REPLACED, not extended. This is the common-sense behavior:
    if a child sets `target_modules: [q_proj]` it should override the
    parent's longer list, not append.
  - Paths in the config are resolved relative to the *repo root* (the
    parent of `configs/`), not to the file the path appears in.

Why not pydantic? We tried; it grew teeth quickly with optional nested
fields. The dict-with-dot-access is small enough to be obvious.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = REPO_ROOT / "configs"


class DotDict(dict):
    """Dict subclass with attribute access.

    Supports `cfg.train.learning_rate` and `cfg["train"]["learning_rate"]`
    interchangeably. Nested dicts are converted recursively on construction.
    """

    def __init__(self, mapping: dict[str, Any] | None = None) -> None:
        super().__init__()
        if mapping:
            for k, v in mapping.items():
                self[k] = _maybe_wrap(v)

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = _maybe_wrap(value)


def _maybe_wrap(value: Any) -> Any:
    """Wrap dicts in DotDict, leaving everything else alone."""
    if isinstance(value, dict) and not isinstance(value, DotDict):
        return DotDict(value)
    return value


def load_config(path: str | Path) -> DotDict:
    """Load a YAML config, resolving the `extends:` chain.

    Args:
        path: Path to the YAML file. May be absolute, relative to the repo
            root, or relative to configs/.

    Returns:
        A DotDict with the merged config.
    """
    resolved = _resolve_config_path(path)
    raw = _load_with_extends(resolved, seen=set())
    return DotDict(raw)


def _resolve_config_path(path: str | Path) -> Path:
    """Find a config file under any of the conventional locations."""
    p = Path(path)
    candidates = [p, REPO_ROOT / p, CONFIGS_DIR / p]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(f"Config not found: tried {candidates}")


def _load_with_extends(path: Path, seen: set[Path]) -> dict:
    """Recursively load and merge configs along the `extends:` chain."""
    if path in seen:
        raise ValueError(f"Cyclic extends detected at {path}")
    seen.add(path)

    with open(path) as f:
        data = yaml.safe_load(f) or {}

    parent_key = data.pop("extends", None)
    if parent_key is None:
        return data

    parent_path = _resolve_config_path(parent_key)
    parent = _load_with_extends(parent_path, seen)
    return _deep_merge(parent, data)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursive merge: child wins at every leaf, dicts merge, lists replace."""
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def resolve_path(path_str: str) -> Path:
    """Resolve a config-supplied path relative to the repo root.

    Absolute paths pass through; relative paths are anchored at REPO_ROOT.
    """
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


# Environment variables that override notification secrets.
# Priority: env var > YAML value > null default.
# Keys that contain tokens or webhook URLs should NOT be committed to YAML;
# use these env vars (or a .env file) instead.
_NOTIF_ENV_MAP: dict[str, str] = {
    "TELEGRAM_BOT_TOKEN": "telegram_bot_token",
    "TELEGRAM_CHAT_ID": "telegram_chat_id",
    "DISCORD_WEBHOOK": "discord_webhook",
    "GENERIC_WEBHOOK": "generic_webhook",
}


def apply_env_overrides(cfg: DotDict) -> DotDict:
    """Apply environment variable overrides to a merged config.

    Precedence (highest to lowest):
        1. Environment variable
        2. YAML config value
        3. Default (null / false)

    Supported overrides:

        BASE_MODEL              → cfg.model.name
        TELEGRAM_BOT_TOKEN      → cfg.notifications.telegram_bot_token
        TELEGRAM_CHAT_ID        → cfg.notifications.telegram_chat_id
        DISCORD_WEBHOOK         → cfg.notifications.discord_webhook
        GENERIC_WEBHOOK         → cfg.notifications.generic_webhook
        NOTIFICATIONS_ENABLED   → cfg.notifications.enabled  (truthy: 1/true/yes)
    """
    if env_model := os.environ.get("BASE_MODEL"):
        cfg.model.name = env_model

    # Ensure notifications sub-dict exists even if absent from YAML.
    if "notifications" not in cfg:
        cfg["notifications"] = DotDict({})
    notif: DotDict = cfg["notifications"]

    for env_key, cfg_key in _NOTIF_ENV_MAP.items():
        value = os.environ.get(env_key)
        if value:  # non-empty string wins over YAML (including null)
            notif[cfg_key] = value

    enabled_str = os.environ.get("NOTIFICATIONS_ENABLED", "")
    if enabled_str:
        notif["enabled"] = enabled_str.strip().lower() in ("1", "true", "yes")

    return cfg
