"""Webhook failure notifications for training events.

Supports Discord, Telegram, and a generic JSON webhook. All network calls
run in daemon threads so they never block the caller (training or watchdog).

Design guarantees:
  - No notification path can raise into training code.
  - HTTP calls time out after timeout_s seconds.
  - No retries — fire and forget.
  - All channels are exercised in parallel within a single _dispatch call.
  - wait_for_pending() synchronizes all in-flight threads (for testing).

Usage:
    notifier = TrainingNotifier(
        run_name="toolmind-v1",
        discord_webhook="https://discord.com/api/webhooks/...",
        telegram_bot_token="...",
        telegram_chat_id="...",
        enabled=True,
    )
    notifier.send_start()
    notifier.send_complete("/outputs/.../final")
    notifier.send_failure("CUDA OOM", traceback_str)
    notifier.send_watchdog_warning(elapsed_minutes=20.3)
    notifier.send_stall(elapsed_minutes=34.5)
"""

from __future__ import annotations

import json
import logging
import socket
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Optional

log = logging.getLogger("toolcall_lm.utils.notifier")


class TrainingNotifier:
    """Sends training lifecycle events to configured webhook endpoints.

    All send_* methods return immediately. Network I/O happens in a daemon
    thread. Call wait_for_pending() if you need to ensure delivery (tests).

    Parameters
    ----------
    run_name:
        Human-readable run identifier included in every payload.
    discord_webhook:
        Full Discord webhook URL. None disables Discord.
    telegram_bot_token:
        Telegram Bot API token (the part after 'bot' in the URL).
    telegram_chat_id:
        Chat or channel ID to send Telegram messages to.
    generic_webhook:
        Any URL accepting POST with Content-Type: application/json.
    enabled:
        Master switch. When False, all send_* methods are no-ops.
    timeout_s:
        Per-request timeout in seconds. Keep low.
    """

    def __init__(
        self,
        run_name: str = "unknown",
        discord_webhook: Optional[str] = None,
        telegram_bot_token: Optional[str] = None,
        telegram_chat_id: Optional[str] = None,
        generic_webhook: Optional[str] = None,
        enabled: bool = False,
        timeout_s: float = 10.0,
    ) -> None:
        self._run_name = run_name
        self._discord_url = discord_webhook or ""
        self._telegram_token = telegram_bot_token or ""
        self._telegram_chat = telegram_chat_id or ""
        self._generic_url = generic_webhook or ""
        self._enabled = enabled
        self._timeout = timeout_s
        try:
            self._hostname = socket.gethostname()
        except Exception:
            self._hostname = "unknown"
        self._pending: list[threading.Thread] = []
        self._pending_lock = threading.Lock()

    # ------------------------------------------------------------------ public

    def send_start(self, checkpoint: Optional[str] = None) -> None:
        self._dispatch("training_start", checkpoint=checkpoint)

    def send_complete(self, adapter_path: str) -> None:
        self._dispatch("training_complete", adapter_path=adapter_path)

    def send_failure(
        self,
        reason: str,
        traceback_str: Optional[str] = None,
    ) -> None:
        self._dispatch("training_failure", reason=reason, traceback=traceback_str)

    def send_watchdog_warning(self, elapsed_minutes: float) -> None:
        self._dispatch(
            "watchdog_warning",
            elapsed_minutes=round(elapsed_minutes, 1),
        )

    def send_heartbeat(self, status: dict) -> None:
        """Send a periodic 'training alive' notification derived from status."""
        self._dispatch(
            "training_heartbeat",
            global_step=status.get("global_step"),
            latest_loss=status.get("latest_loss"),
            last_checkpoint=status.get("last_checkpoint"),
            uptime_seconds=status.get("uptime_seconds"),
        )

    def send_stall(self, elapsed_minutes: float) -> None:
        self._dispatch(
            "watchdog_stall",
            elapsed_minutes=round(elapsed_minutes, 1),
        )

    def wait_for_pending(self, timeout: float = 5.0) -> None:
        """Block until all in-flight notification threads complete.

        Use this in tests to synchronize before asserting on captured calls.
        """
        with self._pending_lock:
            threads = list(self._pending)
        for t in threads:
            t.join(timeout=timeout)
        with self._pending_lock:
            self._pending = [t for t in self._pending if t.is_alive()]

    # ----------------------------------------------------------------- private

    def _dispatch(self, event: str, **kwargs) -> None:
        if not self._enabled:
            return
        payload: dict = {
            "run_name": self._run_name,
            "hostname": self._hostname,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **{k: v for k, v in kwargs.items() if v is not None},
        }
        t = threading.Thread(
            target=self._send_all,
            args=(payload,),
            daemon=True,
            name=f"notifier-{event}",
        )
        with self._pending_lock:
            self._pending.append(t)
        t.start()

    def _send_all(self, payload: dict) -> None:
        self._post_generic(payload)
        self._post_discord(payload)
        self._post_telegram(payload)

    def _post_generic(self, payload: dict) -> None:
        if not self._generic_url:
            return
        try:
            body = json.dumps(payload, ensure_ascii=False).encode()
            req = urllib.request.Request(
                self._generic_url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self._timeout):
                pass
            log.debug("[Notifier] Generic webhook delivered: %s", payload["event"])
        except Exception as exc:
            log.debug("[Notifier] Generic webhook failed: %s", exc)

    def _post_discord(self, payload: dict) -> None:
        if not self._discord_url:
            return
        try:
            content = _format_discord(payload)
            body = json.dumps({"content": content}, ensure_ascii=False).encode()
            req = urllib.request.Request(
                self._discord_url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self._timeout):
                pass
            log.debug("[Notifier] Discord delivered: %s", payload["event"])
        except Exception as exc:
            log.debug("[Notifier] Discord failed: %s", exc)

    def _post_telegram(self, payload: dict) -> None:
        if not self._telegram_token or not self._telegram_chat:
            return
        try:
            text = _format_telegram(payload)
            body = json.dumps(
                {
                    "chat_id": self._telegram_chat,
                    "text": text,
                    "parse_mode": "Markdown",
                },
                ensure_ascii=False,
            ).encode()
            url = (
                f"https://api.telegram.org/bot{self._telegram_token}/sendMessage"
            )
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self._timeout):
                pass
            log.debug("[Notifier] Telegram delivered: %s", payload["event"])
        except Exception as exc:
            log.debug("[Notifier] Telegram failed: %s", exc)


# ----------------------------------------------------------------- formatters

def _format_discord(payload: dict) -> str:
    """Format a payload as a readable Discord message (≤2000 chars)."""
    event = payload.get("event", "unknown").upper()
    run = payload.get("run_name", "?")
    host = payload.get("hostname", "?")
    ts = payload.get("timestamp", "?")

    if event == "TRAINING_HEARTBEAT":
        return _format_discord_heartbeat(payload)

    lines = [f"**[{event}]** `{run}` | host: `{host}` | {ts}"]

    if reason := payload.get("reason"):
        lines.append(f"> reason: {reason}")
    if ckpt := payload.get("checkpoint"):
        lines.append(f"> resumed from: `{ckpt}`")
    if path := payload.get("adapter_path"):
        lines.append(f"> adapter: `{path}`")
    if elapsed := payload.get("elapsed_minutes"):
        lines.append(f"> stall duration: {elapsed} min")
    if tb := payload.get("traceback"):
        snippet = tb[-1200:]
        lines.append(f"```\n{snippet}\n```")

    return "\n".join(lines)[:2000]


def _format_discord_heartbeat(payload: dict) -> str:
    run = payload.get("run_name", "?")
    step = payload.get("global_step", "?")
    loss = payload.get("latest_loss")
    ckpt = payload.get("last_checkpoint") or "—"
    uptime_s = payload.get("uptime_seconds")
    uptime = _fmt_uptime(uptime_s) if uptime_s is not None else "?"
    loss_str = f"{loss:.4f}" if loss is not None else "?"
    return (
        f"✅ **Training Alive** | `{run}`\n"
        f"> Step: {step}  Loss: {loss_str}\n"
        f"> Last checkpoint: `{ckpt}`\n"
        f"> Uptime: {uptime}"
    )[:2000]


def _format_telegram(payload: dict) -> str:
    """Format a payload as a Telegram message (≤4096 chars, Markdown)."""
    event = payload.get("event", "unknown").upper()
    run = payload.get("run_name", "?")
    host = payload.get("hostname", "?")
    ts = payload.get("timestamp", "?")

    if event == "TRAINING_HEARTBEAT":
        return _format_telegram_heartbeat(payload)

    lines = [f"*[{event}]* `{run}`", f"Host: `{host}`", f"Time: {ts}"]

    if reason := payload.get("reason"):
        lines.append(f"Reason: {reason}")
    if ckpt := payload.get("checkpoint"):
        lines.append(f"Resumed from: `{ckpt}`")
    if path := payload.get("adapter_path"):
        lines.append(f"Adapter: `{path}`")
    if elapsed := payload.get("elapsed_minutes"):
        lines.append(f"Stall duration: {elapsed} min")
    if tb := payload.get("traceback"):
        snippet = tb[-3000:]
        lines.append(f"```\n{snippet}\n```")

    return "\n".join(lines)[:4096]


def _format_telegram_heartbeat(payload: dict) -> str:
    run = payload.get("run_name", "?")
    step = payload.get("global_step", "?")
    loss = payload.get("latest_loss")
    ckpt = payload.get("last_checkpoint") or "—"
    uptime_s = payload.get("uptime_seconds")
    uptime = _fmt_uptime(uptime_s) if uptime_s is not None else "?"
    loss_str = f"{loss:.4f}" if loss is not None else "?"
    return (
        f"✅ *Training Alive*\n\n"
        f"Run: `{run}`\n"
        f"Step: {step}\n"
        f"Loss: {loss_str}\n"
        f"Last checkpoint: `{ckpt}`\n"
        f"Uptime: {uptime}"
    )[:4096]


def _fmt_uptime(seconds: float) -> str:
    seconds = int(seconds)
    d, r = divmod(seconds, 86400)
    h, r = divmod(r, 3600)
    m, _ = divmod(r, 60)
    if d > 0:
        return f"{d}d {h}h {m}m"
    if h > 0:
        return f"{h}h {m}m"
    return f"{m}m"
