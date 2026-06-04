"""Standalone Telegram status bot for ToolCallLM.

Run once in a tmux session and leave it permanently.  It reads from
runtime/status.json written by the training process and answers Telegram
queries.  It has no knowledge of the training process — they communicate
only via the status file.

Does NOT import torch, transformers, or any training code.

Usage
-----
    tmux new -s statusbot
    python scripts/status_bot.py
    Ctrl+B D   # detach (bot keeps running)

    # To re-attach:
    tmux attach -t statusbot

Credentials (from environment variables or .env file):
    TELEGRAM_BOT_TOKEN   required — from @BotFather
    TELEGRAM_CHAT_ID     required — your personal chat ID

Options
-------
    --config   path to YAML config (default: configs/base.yaml)
               Used to read paths.runtime. Credentials always come from env.
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from dotenv import load_dotenv

load_dotenv()

app = typer.Typer(add_completion=False, no_args_is_help=False)


@app.command()
def main(
    config: str = typer.Option(
        "configs/base.yaml",
        "--config",
        "-c",
        help="Config file to read paths.runtime from.",
    ),
) -> None:
    """Start the Telegram status bot and run until interrupted."""
    # Lazy imports — keeps startup fast and avoids accidental trainer dependencies.
    from toolcall_lm.utils.config import apply_env_overrides, load_config, resolve_path
    from toolcall_lm.utils.status_store import StatusStore
    from toolcall_lm.utils.telegram_bot import TelegramStatusBot

    cfg = apply_env_overrides(load_config(config))

    notif_cfg = cfg.get("notifications", {})
    token: str = notif_cfg.get("telegram_bot_token") or ""
    chat_id: str = str(notif_cfg.get("telegram_chat_id") or "")

    if not token:
        print(
            "[ERROR] TELEGRAM_BOT_TOKEN is not set.\n"
            "        Export it or add it to .env:",
            file=sys.stderr,
        )
        print("        TELEGRAM_BOT_TOKEN=123456789:ABCDEFabcdef...", file=sys.stderr)
        raise typer.Exit(code=1)

    if not chat_id:
        print(
            "[ERROR] TELEGRAM_CHAT_ID is not set.\n"
            "        Export it or add it to .env:",
            file=sys.stderr,
        )
        print("        TELEGRAM_CHAT_ID=-1001234567890", file=sys.stderr)
        raise typer.Exit(code=1)

    runtime_dir: Path = resolve_path(cfg.paths.get("runtime", "./runtime"))
    status_path: Path = runtime_dir / "status.json"

    store = StatusStore(status_path)
    bot = TelegramStatusBot(token=token, chat_id=chat_id, status_store=store)

    print(f"[OK] Telegram bot started (chat_id={chat_id})")
    print(f"[OK] Monitoring: {status_path}")
    print("[OK] Send /help in Telegram to verify.")
    print("     Press Ctrl+C to stop.\n")

    bot.send_startup_notification(str(status_path))
    bot.run_forever()


if __name__ == "__main__":
    sys.exit(app())
