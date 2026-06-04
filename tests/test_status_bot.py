"""Tests for the runtime status store, StatusCallback, and TelegramStatusBot.

All tests are pure Python / stdlib — no torch, transformers, or real HTTP calls.

Coverage:
  StatusStore
    - update() creates the file and parent dirs
    - update() merges into existing data (partial update preserves other fields)
    - read() returns {} when file does not exist
    - read() returns {} on corrupt JSON (never crashes)
    - read() returns written data on valid file
    - update() stamps updated_at on every write

  compute_state()
    - recent timestamp → ACTIVE
    - 5-30 min old → STALE
    - >30 min old → OFFLINE
    - state=failed → FAILED (regardless of age)
    - state=complete → COMPLETE (regardless of age)
    - missing updated_at → OFFLINE
    - empty status dict → OFFLINE
    - corrupt timestamp → OFFLINE

  StatusCallback
    - on_train_begin writes initial status
    - on_log updates step and loss
    - on_save updates last_checkpoint
    - on_train_end marks state=complete
    - mark_failed() marks state=failed
    - heartbeat fires at interval
    - heartbeat does not fire when interval=0

  TelegramStatusBot — security
    - unauthorized chat_id → silently dropped + WARNING logged
    - authorized chat_id → receives reply
    - edited_message handled same as message
    - unknown commands silently ignored (/stop, /restart, plain text)

  TelegramStatusBot — /ping
    - returns pong emoji

  TelegramStatusBot — /status states
    - ACTIVE: 🟢 + run name + step + loss + last update age
    - STALE: 🟡 + age
    - OFFLINE: ⚫ + duration + last known run
    - FAILED: 🔴 + last step + last checkpoint
    - COMPLETE: ✅ + run name + final step
    - missing file: graceful fallback

  TelegramStatusBot — /health
    - shows bot uptime
    - shows file exists / missing
    - shows training state
    - no crash on missing file

  TelegramStatusBot — /help
    - lists all four commands
    - mentions read-only

  TelegramStatusBot — /status@BotName suffix
    - command stripped correctly
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest


# ============================================================
# Helpers
# ============================================================

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ago_iso(seconds: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat()


def _mock_state(step: int = 0):
    s = MagicMock()
    s.global_step = step
    return s


def _mock_logs(loss: float = 0.5):
    return {"loss": loss, "learning_rate": 1e-4}


def _make_status(
    run_name: str = "test-run",
    state: str = "training",
    step: int = 500,
    loss: float = 0.35,
    ckpt: str = "checkpoint-500",
    uptime: float = 3661.0,
    watchdog_active: bool = True,
    notifications_enabled: bool = True,
    updated_at: str | None = None,   # None → use "10 seconds ago"
) -> dict:
    return {
        "run_name": run_name,
        "state": state,
        "global_step": step,
        "latest_loss": loss,
        "last_checkpoint": ckpt,
        "uptime_seconds": uptime,
        "watchdog_active": watchdog_active,
        "notifications_enabled": notifications_enabled,
        "hostname": "gpu-01",
        "last_heartbeat": _now_iso(),
        "updated_at": updated_at if updated_at is not None else _ago_iso(10),
    }


def _make_update(text: str, chat_id: str = "42", update_id: int = 1) -> dict:
    return {
        "update_id": update_id,
        "message": {"chat": {"id": int(chat_id)}, "text": text},
    }


# ============================================================
# Part 1: StatusStore
# ============================================================

class TestStatusStore:
    def test_creates_file_and_dirs(self, tmp_path):
        from toolcall_lm.utils.status_store import StatusStore
        store = StatusStore(tmp_path / "deep" / "nested" / "status.json")
        store.update(state="training", global_step=100)
        assert store.path.exists()

    def test_read_empty_when_missing(self, tmp_path):
        from toolcall_lm.utils.status_store import StatusStore
        store = StatusStore(tmp_path / "missing.json")
        assert store.read() == {}

    def test_read_empty_on_corrupt_json(self, tmp_path):
        from toolcall_lm.utils.status_store import StatusStore
        p = tmp_path / "status.json"
        p.write_text("{{not valid json{{", encoding="utf-8")
        store = StatusStore(p)
        assert store.read() == {}  # must not crash

    def test_read_empty_on_empty_file(self, tmp_path):
        from toolcall_lm.utils.status_store import StatusStore
        p = tmp_path / "status.json"
        p.write_text("", encoding="utf-8")
        store = StatusStore(p)
        assert store.read() == {}

    def test_roundtrip(self, tmp_path):
        from toolcall_lm.utils.status_store import StatusStore
        store = StatusStore(tmp_path / "status.json")
        store.update(run_name="myrun", global_step=42, latest_loss=0.123)
        data = store.read()
        assert data["run_name"] == "myrun"
        assert data["global_step"] == 42
        assert data["latest_loss"] == pytest.approx(0.123)

    def test_partial_update_preserves_fields(self, tmp_path):
        from toolcall_lm.utils.status_store import StatusStore
        store = StatusStore(tmp_path / "status.json")
        store.update(run_name="myrun", hostname="gpu-01")
        store.update(global_step=500)
        data = store.read()
        assert data["run_name"] == "myrun"
        assert data["hostname"] == "gpu-01"
        assert data["global_step"] == 500

    def test_stamps_updated_at(self, tmp_path):
        from toolcall_lm.utils.status_store import StatusStore
        store = StatusStore(tmp_path / "status.json")
        store.update(state="training")
        assert "updated_at" in store.read()


# ============================================================
# Part 2: compute_state
# ============================================================

class TestComputeState:
    def _s(self, state: str = "training", age_s: float = 10, has_ts: bool = True) -> dict:
        d: dict = {"state": state}
        if has_ts:
            d["updated_at"] = _ago_iso(age_s)
        return d

    def test_recent_is_active(self):
        from toolcall_lm.utils.telegram_bot import compute_state
        st, _ = compute_state(self._s(age_s=30))
        assert st == "ACTIVE"

    def test_5_to_30_min_is_stale(self):
        from toolcall_lm.utils.telegram_bot import compute_state
        st, _ = compute_state(self._s(age_s=600))
        assert st == "STALE"

    def test_over_30_min_is_offline(self):
        from toolcall_lm.utils.telegram_bot import compute_state
        st, _ = compute_state(self._s(age_s=2000))
        assert st == "OFFLINE"

    def test_failed_overrides_age(self):
        from toolcall_lm.utils.telegram_bot import compute_state
        st, _ = compute_state(self._s(state="failed", age_s=10))
        assert st == "FAILED"

    def test_complete_overrides_age(self):
        from toolcall_lm.utils.telegram_bot import compute_state
        st, _ = compute_state(self._s(state="complete", age_s=10))
        assert st == "COMPLETE"

    def test_missing_updated_at_is_offline(self):
        from toolcall_lm.utils.telegram_bot import compute_state
        st, age = compute_state({"state": "training"})
        assert st == "OFFLINE"
        assert age == float("inf")

    def test_empty_dict_is_offline(self):
        from toolcall_lm.utils.telegram_bot import compute_state
        st, _ = compute_state({})
        assert st == "OFFLINE"

    def test_corrupt_timestamp_is_offline(self):
        from toolcall_lm.utils.telegram_bot import compute_state
        st, _ = compute_state({"state": "training", "updated_at": "not-a-date"})
        assert st == "OFFLINE"

    def test_boundary_exactly_5_min_is_stale(self):
        from toolcall_lm.utils.telegram_bot import compute_state
        st, _ = compute_state(self._s(age_s=300))
        assert st == "STALE"

    def test_boundary_exactly_30_min_is_offline(self):
        from toolcall_lm.utils.telegram_bot import compute_state
        st, _ = compute_state(self._s(age_s=1800))
        assert st == "OFFLINE"


# ============================================================
# Part 3: StatusCallback
# ============================================================

class TestStatusCallback:
    def _make_cb(self, tmp_path, notifier=None, heartbeat_s=0.0):
        from toolcall_lm.training.callbacks import StatusCallback
        from toolcall_lm.utils.status_store import StatusStore
        store = StatusStore(tmp_path / "status.json")
        cb = StatusCallback(
            store=store,
            notifier=notifier or MagicMock(),
            run_name="test-run",
            watchdog_active=True,
            notifications_enabled=True,
            heartbeat_interval_s=heartbeat_s,
        )
        return cb, store

    def test_on_train_begin_creates_status(self, tmp_path):
        cb, store = self._make_cb(tmp_path)
        cb.on_train_begin(MagicMock(), _mock_state(0), MagicMock())
        data = store.read()
        assert data["state"] == "training"
        assert data["run_name"] == "test-run"
        assert data["watchdog_active"] is True
        assert "hostname" in data
        assert "start_time" in data
        assert "updated_at" in data

    def test_on_log_updates_step_and_loss(self, tmp_path):
        cb, store = self._make_cb(tmp_path)
        cb.on_train_begin(MagicMock(), _mock_state(0), MagicMock())
        cb.on_log(MagicMock(), _mock_state(150), MagicMock(), logs=_mock_logs(0.382))
        data = store.read()
        assert data["global_step"] == 150
        assert data["latest_loss"] == pytest.approx(0.382, rel=1e-3)

    def test_on_save_updates_checkpoint(self, tmp_path):
        cb, store = self._make_cb(tmp_path)
        cb.on_train_begin(MagicMock(), _mock_state(0), MagicMock())
        cb.on_save(MagicMock(), _mock_state(1000), MagicMock())
        assert store.read()["last_checkpoint"] == "checkpoint-1000"

    def test_on_train_end_marks_complete(self, tmp_path):
        cb, store = self._make_cb(tmp_path)
        cb.on_train_begin(MagicMock(), _mock_state(0), MagicMock())
        cb.on_train_end(MagicMock(), _mock_state(5000), MagicMock())
        assert store.read()["state"] == "complete"

    def test_mark_failed(self, tmp_path):
        cb, store = self._make_cb(tmp_path)
        cb.on_train_begin(MagicMock(), _mock_state(0), MagicMock())
        cb.mark_failed()
        assert store.read()["state"] == "failed"

    def test_heartbeat_fires_at_interval(self, tmp_path):
        notifier = MagicMock()
        cb, _ = self._make_cb(tmp_path, notifier=notifier, heartbeat_s=0.05)
        cb.on_train_begin(MagicMock(), _mock_state(0), MagicMock())
        cb._last_heartbeat_sent = time.monotonic() - 0.1
        cb.on_log(MagicMock(), _mock_state(10), MagicMock(), logs=_mock_logs(0.4))
        notifier.send_heartbeat.assert_called_once()

    def test_heartbeat_does_not_fire_before_interval(self, tmp_path):
        notifier = MagicMock()
        cb, _ = self._make_cb(tmp_path, notifier=notifier, heartbeat_s=3600.0)
        cb.on_train_begin(MagicMock(), _mock_state(0), MagicMock())
        cb.on_log(MagicMock(), _mock_state(10), MagicMock(), logs=_mock_logs(0.4))
        notifier.send_heartbeat.assert_not_called()

    def test_heartbeat_disabled_when_interval_zero(self, tmp_path):
        notifier = MagicMock()
        cb, _ = self._make_cb(tmp_path, notifier=notifier, heartbeat_s=0.0)
        cb.on_train_begin(MagicMock(), _mock_state(0), MagicMock())
        cb._last_heartbeat_sent = time.monotonic() - 9999
        cb.on_log(MagicMock(), _mock_state(10), MagicMock(), logs=_mock_logs(0.4))
        notifier.send_heartbeat.assert_not_called()


# ============================================================
# Part 4: TelegramStatusBot
# ============================================================

class TestTelegramStatusBot:
    def _make_bot(self, tmp_path, status: dict | None = None):
        from toolcall_lm.utils.status_store import StatusStore
        from toolcall_lm.utils.telegram_bot import TelegramStatusBot
        store = StatusStore(tmp_path / "status.json")
        if status is not None:
            store.update(**status)
        return TelegramStatusBot(token="TOKEN", chat_id="42", status_store=store)

    def _reply(self, bot, text: str, chat_id: str = "42") -> str:
        sent = []
        bot._send = lambda t: sent.append(t)
        bot._handle(_make_update(text, chat_id=chat_id))
        return sent[0] if sent else ""

    # ---- Security ----

    def test_unauthorized_chat_dropped(self, tmp_path, caplog):
        bot = self._make_bot(tmp_path, _make_status())
        sent = []
        bot._send = lambda t: sent.append(t)
        bot._handle(_make_update("/status", chat_id="9999"))
        assert not sent
        assert "unauthorized" in caplog.text.lower()

    def test_authorized_chat_responds(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status())
        assert self._reply(bot, "/status")

    def test_unknown_commands_ignored(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status())
        sent = []
        bot._send = lambda t: sent.append(t)
        for cmd in ("/stop", "/restart", "/resume", "hello", "/shell"):
            bot._handle(_make_update(cmd, chat_id="42"))
        assert not sent

    def test_edited_message_handled(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status())
        update = {
            "update_id": 1,
            "edited_message": {"chat": {"id": 42}, "text": "/status"},
        }
        sent = []
        bot._send = lambda t: sent.append(t)
        bot._handle(update)
        assert sent

    # ---- /ping ----

    def test_ping_returns_pong(self, tmp_path):
        bot = self._make_bot(tmp_path)
        reply = self._reply(bot, "/ping")
        assert "pong" in reply
        assert "🏓" in reply

    # ---- /status — ACTIVE ----

    def test_active_shows_green_circle(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status(updated_at=_ago_iso(10)))
        reply = self._reply(bot, "/status")
        assert "🟢" in reply

    def test_active_contains_run_name(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status(run_name="myrun", updated_at=_ago_iso(10)))
        assert "myrun" in self._reply(bot, "/status")

    def test_active_contains_step(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status(step=1234, updated_at=_ago_iso(10)))
        assert "1234" in self._reply(bot, "/status")

    def test_active_contains_loss(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status(loss=0.1234, updated_at=_ago_iso(10)))
        assert "0.1234" in self._reply(bot, "/status")

    def test_active_contains_checkpoint(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status(ckpt="checkpoint-2000", updated_at=_ago_iso(10)))
        assert "checkpoint-2000" in self._reply(bot, "/status")

    def test_active_contains_last_update_age(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status(updated_at=_ago_iso(45)))
        reply = self._reply(bot, "/status")
        assert "sec ago" in reply or "Last update" in reply

    # ---- /status — STALE ----

    def test_stale_shows_yellow_circle(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status(updated_at=_ago_iso(600)))
        reply = self._reply(bot, "/status")
        assert "🟡" in reply

    def test_stale_shows_unresponsive_message(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status(updated_at=_ago_iso(600)))
        reply = self._reply(bot, "/status")
        assert "Unresponsive" in reply or "unresponsive" in reply.lower()

    # ---- /status — OFFLINE ----

    def test_offline_shows_black_circle(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status(updated_at=_ago_iso(3600)))
        reply = self._reply(bot, "/status")
        assert "⚫" in reply

    def test_offline_no_file_shows_fallback(self, tmp_path):
        bot = self._make_bot(tmp_path, None)  # no status file written
        reply = self._reply(bot, "/status")
        assert "⚫" in reply
        assert "status" in reply.lower() or "offline" in reply.lower() or "found" in reply.lower()

    def test_offline_shows_last_known_run(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status(run_name="last_run", updated_at=_ago_iso(3600)))
        assert "last_run" in self._reply(bot, "/status")

    # ---- /status — FAILED ----

    def test_failed_shows_red_circle(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status(state="failed", step=8421, ckpt="checkpoint-8000"))
        reply = self._reply(bot, "/status")
        assert "🔴" in reply

    def test_failed_shows_last_step(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status(state="failed", step=8421))
        assert "8421" in self._reply(bot, "/status")

    def test_failed_shows_last_checkpoint(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status(state="failed", ckpt="checkpoint-8000"))
        assert "checkpoint-8000" in self._reply(bot, "/status")

    # ---- /status — COMPLETE ----

    def test_complete_shows_checkmark(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status(state="complete", step=15000))
        reply = self._reply(bot, "/status")
        assert "✅" in reply

    def test_complete_shows_run_name(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status(state="complete", run_name="done-run"))
        assert "done-run" in self._reply(bot, "/status")

    # ---- /health ----

    def test_health_shows_bot_uptime(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status())
        reply = self._reply(bot, "/health")
        assert "Bot uptime" in reply or "uptime" in reply.lower()

    def test_health_shows_file_exists(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status())
        reply = self._reply(bot, "/health")
        assert "exists" in reply or "✅" in reply

    def test_health_file_missing(self, tmp_path):
        bot = self._make_bot(tmp_path, None)
        reply = self._reply(bot, "/health")
        assert "missing" in reply or "❌" in reply

    def test_health_shows_training_state(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status(step=999, updated_at=_ago_iso(10)))
        reply = self._reply(bot, "/health")
        assert "training" in reply.lower() or "active" in reply.lower()

    def test_health_no_crash_on_missing_file(self, tmp_path):
        bot = self._make_bot(tmp_path, None)
        reply = self._reply(bot, "/health")
        assert reply  # non-empty, no exception

    # ---- /help ----

    def test_help_lists_all_commands(self, tmp_path):
        bot = self._make_bot(tmp_path)
        reply = self._reply(bot, "/help")
        for cmd in ("/status", "/health", "/ping", "/help"):
            assert cmd in reply

    def test_help_mentions_read_only(self, tmp_path):
        bot = self._make_bot(tmp_path)
        reply = self._reply(bot, "/help")
        assert "read" in reply.lower() or "Read" in reply

    # ---- Command suffix handling ----

    def test_command_with_bot_username_suffix(self, tmp_path):
        bot = self._make_bot(tmp_path, _make_status())
        reply = self._reply(bot, "/status@MyBot")
        assert reply

    def test_ping_with_bot_username_suffix(self, tmp_path):
        bot = self._make_bot(tmp_path)
        reply = self._reply(bot, "/ping@MyBot")
        assert "pong" in reply
