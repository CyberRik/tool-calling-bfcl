"""Read-only Telegram status bot for ToolCallLM training jobs.

Two usage modes:

  1. Standalone (scripts/status_bot.py):
         bot = TelegramStatusBot(token, chat_id, store)
         bot.send_startup_notification(str(status_path))
         bot.run_forever()          # blocks; use in a tmux session

  2. In-process daemon (legacy, not used since Phase 2):
         bot.start()                # daemon thread
         ...
         bot.stop()

Security guarantees:
  - Every incoming message is checked against the configured chat_id.
  - Messages from any other chat are silently dropped (logged at WARNING).
  - Only /help, /status, /health, /ping are handled; everything else ignored.
  - No shell execution, no remote control commands exist.

State is computed from runtime/status.json using two signals:
  - status["state"]      ("failed" | "complete" → authoritative)
  - status["updated_at"] (age determines ACTIVE / STALE / OFFLINE)
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Optional

from .logging import get_logger
from .status_store import StatusStore

log = get_logger("toolcall_lm.utils.telegram_bot")

_POLL_TIMEOUT = 20
_HTTP_TIMEOUT = 25
_BACKOFF_S = 10

# Thresholds for heartbeat-age–based state classification.
_ACTIVE_THRESHOLD_S = 300.0    # < 5 min  → ACTIVE
_STALE_THRESHOLD_S = 1800.0    # < 30 min → STALE; ≥ 30 min → OFFLINE


# ================================================================
# State computation (pure function — no I/O, easy to unit-test)
# ================================================================

def compute_state(status: dict) -> tuple[str, float]:
    """Derive training state from a status dict.

    Returns
    -------
    (state, age_seconds)
        state      : "ACTIVE" | "STALE" | "OFFLINE" | "FAILED" | "COMPLETE"
        age_seconds: seconds since last update (inf when unknown)

    Priority:
      1. status["state"] == "failed"   → FAILED  (regardless of age)
      2. status["state"] == "complete" → COMPLETE (regardless of age)
      3. Compute age from updated_at / last_heartbeat:
           < 5 min  → ACTIVE
           < 30 min → STALE
           ≥ 30 min → OFFLINE
      4. No timestamp / parse error    → OFFLINE
    """
    db_state = status.get("state", "")

    if db_state == "failed":
        return "FAILED", 0.0
    if db_state == "complete":
        return "COMPLETE", 0.0

    ts_str = status.get("updated_at") or status.get("last_heartbeat")
    if not ts_str:
        return "OFFLINE", float("inf")

    try:
        ts = datetime.fromisoformat(ts_str)
        age_s = (datetime.now(timezone.utc) - ts).total_seconds()
    except Exception:
        return "OFFLINE", float("inf")

    if age_s < _ACTIVE_THRESHOLD_S:
        return "ACTIVE", age_s
    if age_s < _STALE_THRESHOLD_S:
        return "STALE", age_s
    return "OFFLINE", age_s


# ================================================================
# Bot
# ================================================================

class TelegramStatusBot:
    """Long-polling Telegram bot that answers read-only status queries.

    Parameters
    ----------
    token:
        Telegram Bot API token (from @BotFather).
    chat_id:
        The only chat ID this bot will respond to.
    status_store:
        StatusStore instance — only read, never written by the bot.
    """

    def __init__(
        self,
        token: str,
        chat_id: str,
        status_store: StatusStore,
    ) -> None:
        self._token = token
        self._chat_id = str(chat_id)
        self._store = status_store
        self._stopped = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start_time: float = time.monotonic()

    # ----------------------------------------------------------------- public

    def send_startup_notification(self, status_path: str) -> None:
        """Send a one-shot 'bot is online' message to the configured chat."""
        text = (
            "🟢 *ToolCallLM Status Bot Online*\n\n"
            f"Monitoring: `{status_path}`\n\n"
            "Commands:\n"
            "/status\n"
            "/health\n"
            "/ping"
        )
        self._send(text)

    def start(self) -> None:
        """Start the polling loop in a background daemon thread."""
        self._stopped.clear()
        self._start_time = time.monotonic()
        self._thread = threading.Thread(
            target=self._run,
            name="toolcalllm-telegram-bot",
            daemon=True,
        )
        self._thread.start()
        log.info("[TelegramBot] Started (chat_id=%s)", self._chat_id)

    def stop(self) -> None:
        """Signal the daemon thread to exit."""
        self._stopped.set()

    def run_forever(self) -> None:
        """Block on the polling loop — for use in standalone scripts.

        Never returns under normal operation. Ctrl+C raises KeyboardInterrupt.
        """
        self._stopped.clear()
        self._start_time = time.monotonic()
        log.info("[TelegramBot] Running (chat_id=%s)", self._chat_id)
        try:
            self._run()
        except KeyboardInterrupt:
            log.info("[TelegramBot] Stopped by keyboard interrupt.")

    # ----------------------------------------------------------------- private

    def _api(self, method: str) -> str:
        return f"https://api.telegram.org/bot{self._token}/{method}"

    def _get_updates(self, offset: int) -> list[dict]:
        url = self._api(f"getUpdates?offset={offset}&timeout={_POLL_TIMEOUT}")
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:
                data = json.loads(resp.read())
            return data.get("result", []) if data.get("ok") else []
        except Exception as exc:
            log.debug("[TelegramBot] getUpdates error: %s", exc)
            return []

    def _send(self, text: str) -> None:
        body = json.dumps(
            {"chat_id": self._chat_id, "text": text, "parse_mode": "Markdown"},
            ensure_ascii=False,
        ).encode()
        try:
            req = urllib.request.Request(
                self._api("sendMessage"),
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10):
                pass
        except Exception as exc:
            log.debug("[TelegramBot] sendMessage failed: %s", exc)

    def _run(self) -> None:
        offset = 0
        error_count = 0
        while not self._stopped.is_set():
            updates = self._get_updates(offset)
            if not updates:
                if error_count > 0:
                    error_count += 1
                    if error_count > 3:
                        time.sleep(_BACKOFF_S)
                continue
            error_count = 0
            for update in updates:
                try:
                    offset = max(offset, update["update_id"] + 1)
                    self._handle(update)
                except Exception as exc:
                    log.debug("[TelegramBot] handle error: %s", exc)

    def _handle(self, update: dict) -> None:
        message = update.get("message") or update.get("edited_message", {})
        if not message:
            return

        incoming_id = str(message.get("chat", {}).get("id", ""))
        if incoming_id != self._chat_id:
            log.warning(
                "[TelegramBot] Ignoring message from unauthorized chat_id=%s",
                incoming_id,
            )
            return

        text: str = (message.get("text") or "").strip()
        command = text.split()[0].lower() if text else ""
        command = command.split("@")[0]  # strip /cmd@BotName suffix

        if command == "/ping":
            self._send("🏓 pong")
        elif command == "/status":
            self._send(self._fmt_status())
        elif command == "/health":
            self._send(self._fmt_health())
        elif command == "/help":
            self._send(self._fmt_help())
        # All other messages silently ignored.

    # ----------------------------------------------------------- formatters

    def _fmt_help(self) -> str:
        return (
            "*ToolCallLM Training Bot*\n\n"
            "Available commands:\n"
            "/status — current training state and metrics\n"
            "/health — bot uptime and status file diagnostics\n"
            "/ping   — verify the bot is alive\n"
            "/help   — this message\n\n"
            "_Read-only. No control commands are available._"
        )

    def _fmt_status(self) -> str:
        s = self._store.read()
        state, age_s = compute_state(s)

        if state == "ACTIVE":
            return self._fmt_active(s, age_s)
        if state == "STALE":
            return self._fmt_stale(s, age_s)
        if state == "OFFLINE":
            return self._fmt_offline(s, age_s)
        if state == "FAILED":
            return self._fmt_failed(s)
        if state == "COMPLETE":
            return self._fmt_complete(s)
        return "⚠️ Unknown state."

    def _fmt_active(self, s: dict, age_s: float) -> str:
        lines = ["🟢 *Training Active*", ""]
        lines.append(f"Run: `{s.get('run_name', '?')}`")
        lines.append(f"Step: {s.get('global_step', '?')}")
        loss = s.get("latest_loss")
        if loss is not None:
            lines.append(f"Loss: {loss:.4f}")
        ckpt = s.get("last_checkpoint")
        if ckpt:
            lines.append(f"Last checkpoint: `{ckpt}`")
        lines.append(f"Last update: {_fmt_age(age_s)}")
        used = s.get("gpu_memory_used_gb")
        total = s.get("gpu_memory_total_gb")
        if used is not None and total is not None and total > 0:
            pct = 100.0 * used / total
            lines.append(f"GPU: {used:.1f} / {total:.1f} GB ({pct:.0f}%)")
        return "\n".join(lines)

    def _fmt_stale(self, s: dict, age_s: float) -> str:
        return (
            "🟡 *Training Unresponsive*\n\n"
            f"Last update: {_fmt_age(age_s)}\n\n"
            "No recent training activity detected."
        )

    def _fmt_offline(self, s: dict, age_s: float) -> str:
        if not s:
            return "⚫ *Host Offline*\n\nNo status file found."
        age_str = _fmt_duration(int(age_s)) if age_s != float("inf") else "unknown"
        run = s.get("run_name", "unknown")
        return (
            f"⚫ *Host Offline*\n\n"
            f"No status updates for {age_str}.\n\n"
            f"Last known run:\n`{run}`"
        )

    def _fmt_failed(self, s: dict) -> str:
        lines = ["🔴 *Training Failed*", ""]
        step = s.get("global_step")
        if step is not None:
            lines.append(f"Last step: {step}")
        ckpt = s.get("last_checkpoint")
        if ckpt:
            lines.append(f"Last checkpoint: `{ckpt}`")
        return "\n".join(lines)

    def _fmt_complete(self, s: dict) -> str:
        lines = ["✅ *Training Complete*", ""]
        lines.append(f"Run: `{s.get('run_name', '?')}`")
        step = s.get("global_step")
        if step is not None:
            lines.append(f"Final step: {step}")
        return "\n".join(lines)

    def _fmt_health(self) -> str:
        """Bot self-monitoring: uptime, file state, last update age."""
        s = self._store.read()
        state, age_s = compute_state(s)

        bot_uptime_s = time.monotonic() - self._start_time
        file_exists = self._store.path.exists()

        lines = ["💚 *Status Bot Healthy*", ""]
        lines.append(f"Bot uptime: {_fmt_duration(int(bot_uptime_s))}")

        file_icon = "✅" if file_exists else "❌"
        lines.append(f"Status file: {file_icon} {'exists' if file_exists else 'missing'}")

        if age_s == float("inf"):
            lines.append("Last status update: never")
        else:
            lines.append(f"Last status update: {_fmt_age(age_s)}")

        step = s.get("global_step")
        if state in ("ACTIVE", "STALE") and step is not None:
            lines.append(f"Training state: {state.lower()} (step {step})")
        else:
            lines.append(f"Training state: {state.lower()}")

        return "\n".join(lines)


# ================================================================
# Formatting helpers
# ================================================================

def _fmt_duration(seconds: int) -> str:
    """Format a duration: '2d 3h 15m', '1h 5m', '42m'."""
    d, r = divmod(seconds, 86400)
    h, r = divmod(r, 3600)
    m, _ = divmod(r, 60)
    if d > 0:
        return f"{d}d {h}h {m}m"
    if h > 0:
        return f"{h}h {m}m"
    return f"{m}m"


def _fmt_age(age_s: float) -> str:
    """Format elapsed time as '12 sec ago', '5 min ago', '1h 3m ago'."""
    if age_s < 60:
        return f"{int(age_s)} sec ago"
    if age_s < 3600:
        return f"{int(age_s / 60)} min ago"
    return f"{_fmt_duration(int(age_s))} ago"
