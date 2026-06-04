"""Send a test notification to every configured channel.

Validates credentials, sends a real test message, and reports pass/fail per
channel with a clear exit code.

Usage:
    python scripts/test_notifications.py
    python scripts/test_notifications.py --config configs/train_toolmind.yaml

Credentials should come from environment variables, not YAML:

    export TELEGRAM_BOT_TOKEN="123456789:ABCDEFabcdef..."
    export TELEGRAM_CHAT_ID="-1001234567890"
    export DISCORD_WEBHOOK="https://discord.com/api/webhooks/ID/TOKEN"

    python scripts/test_notifications.py

Or store them in a .env file (never commit it):

    # .env
    TELEGRAM_BOT_TOKEN=...
    TELEGRAM_CHAT_ID=...
    DISCORD_WEBHOOK=...
"""

from __future__ import annotations

import json
import socket
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone

import typer
from dotenv import load_dotenv

from toolcall_lm.utils.config import apply_env_overrides, load_config
from toolcall_lm.utils.notifier import _format_discord, _format_telegram

load_dotenv()
app = typer.Typer(add_completion=False, no_args_is_help=False)

_TIMEOUT = 15.0


def _ok(msg: str) -> None:
    print(f"[OK]    {msg}")


def _warn(msg: str) -> None:
    print(f"[WARN]  {msg}")


def _err(msg: str) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)


def _test_payload(run_name: str = "test-notification") -> dict:
    return {
        "run_name": run_name,
        "hostname": socket.gethostname(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "training_start",
        "checkpoint": None,
    }


def _post(url: str, body: bytes, timeout: float = _TIMEOUT) -> tuple[bool, str]:
    """POST body to url. Returns (success, detail)."""
    try:
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return True, f"HTTP {resp.status}"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}: {exc.reason}"
    except urllib.error.URLError as exc:
        return False, f"Network error: {exc.reason}"
    except Exception as exc:
        return False, str(exc)


def _check_discord(url: str) -> bool:
    payload = _test_payload()
    body = json.dumps({"content": _format_discord(payload)}, ensure_ascii=False).encode()
    ok, detail = _post(url, body)
    if ok:
        _ok(f"Discord — {detail}")
    else:
        _err(f"Discord — {detail}")
    return ok


def _check_telegram(token: str, chat_id: str) -> bool:
    payload = _test_payload()
    body = json.dumps(
        {
            "chat_id": chat_id,
            "text": _format_telegram(payload),
            "parse_mode": "Markdown",
        },
        ensure_ascii=False,
    ).encode()
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    ok, detail = _post(url, body)
    if ok:
        _ok(f"Telegram — {detail}")
    else:
        _err(f"Telegram — {detail}")
    return ok


def _check_generic(url: str) -> bool:
    payload = _test_payload()
    body = json.dumps(payload, ensure_ascii=False).encode()
    ok, detail = _post(url, body)
    if ok:
        _ok(f"Generic webhook — {detail}")
    else:
        _err(f"Generic webhook — {detail}")
    return ok


@app.command()
def main(
    config: str = typer.Option(
        "configs/base.yaml",
        "--config",
        "-c",
        help="Config file to read notification settings from.",
    ),
) -> None:
    """Validate and test all configured notification channels."""
    cfg = apply_env_overrides(load_config(config))
    notif_cfg = cfg.get("notifications", {})

    discord_url: str = notif_cfg.get("discord_webhook") or ""
    tg_token: str = notif_cfg.get("telegram_bot_token") or ""
    tg_chat: str = str(notif_cfg.get("telegram_chat_id") or "")
    generic_url: str = notif_cfg.get("generic_webhook") or ""

    has_discord = bool(discord_url)
    has_telegram = bool(tg_token and tg_chat)
    has_generic = bool(generic_url)

    # ---- Configuration report ----
    print("Notification channel configuration:")
    if has_telegram:
        _ok(f"Telegram configured  chat_id={tg_chat}")
    else:
        missing = []
        if not tg_token:
            missing.append("TELEGRAM_BOT_TOKEN")
        if not tg_chat:
            missing.append("TELEGRAM_CHAT_ID")
        _warn(f"Telegram not configured — missing: {', '.join(missing)}")

    if has_discord:
        _ok("Discord configured")
    else:
        _warn("Discord not configured — set DISCORD_WEBHOOK")

    if has_generic:
        _ok(f"Generic webhook configured  url={generic_url}")

    if not (has_discord or has_telegram or has_generic):
        _err(
            "No channels configured. Set at least one of:\n"
            "  TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID\n"
            "  DISCORD_WEBHOOK\n"
            "  GENERIC_WEBHOOK"
        )
        raise typer.Exit(code=1)

    # ---- Send tests ----
    print("\nSending test messages...")
    results: list[bool] = []

    if has_telegram:
        results.append(_check_telegram(tg_token, tg_chat))
    if has_discord:
        results.append(_check_discord(discord_url))
    if has_generic:
        results.append(_check_generic(generic_url))

    # ---- Summary ----
    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} channel(s) delivered successfully.")

    if passed < total:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    sys.exit(app())
