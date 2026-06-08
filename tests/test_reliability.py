"""Tests for the reliability stack: checkpoint resume, watchdog, notifier.

All tests are pure Python / stdlib — no torch, transformers, or GPU required.
Watchdog timing tests use very short intervals (50ms timeout, 10ms poll) so
the suite completes in well under 5 seconds.

Coverage:
  Resume
    - no checkpoints                          → start fresh
    - single valid checkpoint                 → resume from it
    - corrupt newest, valid older             → fall back to valid
    - all checkpoints corrupt                 → start fresh
    - explicit valid path                     → resume from it
    - explicit missing path                   → FileNotFoundError
    - explicit corrupt path                   → ValueError

  Watchdog
    - healthy heartbeats                      → no stall
    - warning threshold fires                 → WARNING logged
    - stall threshold fires (fail=False)      → ERROR logged, no exit
    - on_prediction_step beats               → eval does NOT trip watchdog
    - on_save beats                          → checkpoint save does NOT trip watchdog
    - on_step_end propagates stall_event     → should_training_stop set

  Notifier
    - disabled                               → no HTTP calls
    - discord success                        → urlopen called once
    - discord network failure                → swallowed, no raise
    - telegram success                       → urlopen called once
    - telegram network failure               → swallowed, no raise
    - generic webhook failure                → swallowed, no raise
    - send_watchdog_warning dispatched       → enabled notifier sends

  Env overrides (apply_env_overrides)
    - env var overrides YAML value           → env wins
    - YAML used when env var absent          → YAML fallback preserved
    - NOTIFICATIONS_ENABLED=true enables    → enabled flag flipped
    - missing token → no send, no error     → graceful no-op
    - partial credentials (token, no chat)  → notifier skips Telegram silently
"""

from __future__ import annotations

import json
import time
import threading
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ============================================================
# Helpers — build directory structures on disk
# ============================================================

def _make_valid_checkpoint(base: Path, step: int) -> Path:
    """Create a minimal valid checkpoint-N directory."""
    ckpt = base / f"checkpoint-{step}"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "trainer_state.json").write_text(
        json.dumps({"global_step": step, "epoch": 1.0}), encoding="utf-8"
    )
    (ckpt / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 16}), encoding="utf-8"
    )
    (ckpt / "adapter_model.safetensors").write_bytes(b"\x00\x01")
    return ckpt


def _make_corrupt_checkpoint(base: Path, step: int, missing: str = "weights") -> Path:
    """Create a checkpoint-N dir that fails validation."""
    ckpt = base / f"checkpoint-{step}"
    ckpt.mkdir(parents=True, exist_ok=True)

    if missing == "trainer_state":
        pass  # omit trainer_state.json entirely

    elif missing == "global_step_zero":
        (ckpt / "trainer_state.json").write_text(
            json.dumps({"global_step": 0}), encoding="utf-8"
        )
        (ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")
        (ckpt / "adapter_model.safetensors").write_bytes(b"\x00")

    elif missing == "bad_json":
        (ckpt / "trainer_state.json").write_text("{{not valid json", encoding="utf-8")
        (ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")
        (ckpt / "adapter_model.safetensors").write_bytes(b"\x00")

    elif missing == "adapter_config":
        (ckpt / "trainer_state.json").write_text(
            json.dumps({"global_step": step}), encoding="utf-8"
        )
        # omit adapter_config.json

    elif missing == "weights":
        (ckpt / "trainer_state.json").write_text(
            json.dumps({"global_step": step}), encoding="utf-8"
        )
        (ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")
        # omit both adapter_model files

    return ckpt


# ============================================================
# Part 1: Checkpoint Resume
# ============================================================

def _resolve(tmp_path, resume="auto"):
    from toolcall_lm.training.trainer import _resolve_resume_checkpoint
    return _resolve_resume_checkpoint(resume, tmp_path)


def _valid(ckpt_path):
    from toolcall_lm.training.trainer import _is_valid_checkpoint
    return _is_valid_checkpoint(Path(ckpt_path))


class TestIsValidCheckpoint:
    def test_fully_valid(self, tmp_path):
        ckpt = _make_valid_checkpoint(tmp_path, 1000)
        ok, reason = _valid(ckpt)
        assert ok, reason
        assert "step=1000" in reason

    def test_missing_trainer_state(self, tmp_path):
        ckpt = _make_corrupt_checkpoint(tmp_path, 1000, "trainer_state")
        ok, reason = _valid(ckpt)
        assert not ok
        assert "trainer_state.json" in reason

    def test_global_step_zero(self, tmp_path):
        ckpt = _make_corrupt_checkpoint(tmp_path, 1000, "global_step_zero")
        ok, reason = _valid(ckpt)
        assert not ok
        assert "global_step" in reason

    def test_malformed_json(self, tmp_path):
        ckpt = _make_corrupt_checkpoint(tmp_path, 1000, "bad_json")
        ok, reason = _valid(ckpt)
        assert not ok
        assert "unreadable" in reason

    def test_missing_adapter_config(self, tmp_path):
        ckpt = _make_corrupt_checkpoint(tmp_path, 1000, "adapter_config")
        ok, reason = _valid(ckpt)
        assert not ok
        assert "adapter_config.json" in reason

    def test_missing_weights(self, tmp_path):
        ckpt = _make_corrupt_checkpoint(tmp_path, 1000, "weights")
        ok, reason = _valid(ckpt)
        assert not ok
        assert "adapter_model" in reason

    def test_bin_weights_accepted(self, tmp_path):
        ckpt = _make_corrupt_checkpoint(tmp_path, 1000, "weights")
        # Add .bin instead of .safetensors
        (ckpt / "trainer_state.json").write_text(
            json.dumps({"global_step": 1000}), encoding="utf-8"
        )
        (ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")
        (ckpt / "adapter_model.bin").write_bytes(b"\x00")
        ok, reason = _valid(ckpt)
        assert ok, reason


class TestResumeCheckpoint:
    def test_no_checkpoints_starts_fresh(self, tmp_path):
        result = _resolve(tmp_path, "auto")
        assert result is None

    def test_empty_dir_starts_fresh(self, tmp_path):
        (tmp_path / "final").mkdir()
        (tmp_path / "resolved_config.json").write_text("{}")
        result = _resolve(tmp_path, "auto")
        assert result is None

    def test_valid_checkpoint_selected(self, tmp_path):
        ckpt = _make_valid_checkpoint(tmp_path, 2000)
        result = _resolve(tmp_path, "auto")
        assert result == str(ckpt)

    def test_newest_selected_when_all_valid(self, tmp_path):
        _make_valid_checkpoint(tmp_path, 1000)
        _make_valid_checkpoint(tmp_path, 2000)
        ckpt3 = _make_valid_checkpoint(tmp_path, 3000)
        result = _resolve(tmp_path, "auto")
        assert result == str(ckpt3)

    def test_fallback_to_valid_when_newest_corrupt(self, tmp_path):
        valid = _make_valid_checkpoint(tmp_path, 2000)
        _make_corrupt_checkpoint(tmp_path, 3000, "weights")
        result = _resolve(tmp_path, "auto")
        assert result == str(valid)

    def test_fallback_skips_multiple_corrupt(self, tmp_path):
        valid = _make_valid_checkpoint(tmp_path, 1000)
        _make_corrupt_checkpoint(tmp_path, 2000, "adapter_config")
        _make_corrupt_checkpoint(tmp_path, 3000, "trainer_state")
        result = _resolve(tmp_path, "auto")
        assert result == str(valid)

    def test_all_corrupt_starts_fresh(self, tmp_path):
        _make_corrupt_checkpoint(tmp_path, 1000, "weights")
        _make_corrupt_checkpoint(tmp_path, 2000, "trainer_state")
        result = _resolve(tmp_path, "auto")
        assert result is None

    def test_resume_none_ignores_checkpoints(self, tmp_path):
        _make_valid_checkpoint(tmp_path, 5000)
        result = _resolve(tmp_path, "none")
        assert result is None

    def test_explicit_valid_path(self, tmp_path):
        ckpt = _make_valid_checkpoint(tmp_path, 4000)
        result = _resolve(tmp_path, str(ckpt))
        assert result == str(ckpt)

    def test_explicit_missing_path_raises(self, tmp_path):
        from toolcall_lm.training.trainer import _resolve_resume_checkpoint
        with pytest.raises(FileNotFoundError, match="not found"):
            _resolve_resume_checkpoint("none_existing_dir_xyz", tmp_path)

    def test_explicit_corrupt_path_raises(self, tmp_path):
        ckpt = _make_corrupt_checkpoint(tmp_path, 1000, "weights")
        from toolcall_lm.training.trainer import _resolve_resume_checkpoint
        with pytest.raises(ValueError, match="validation"):
            _resolve_resume_checkpoint(str(ckpt), tmp_path)

    def test_latest_alias_same_as_auto(self, tmp_path):
        ckpt = _make_valid_checkpoint(tmp_path, 1000)
        assert _resolve(tmp_path, "auto") == _resolve(tmp_path, "latest")


# ============================================================
# Part 2: Watchdog
# ============================================================

# Use very short intervals so the test suite finishes quickly.
_TIMEOUT_S = 0.08
_POLL_S = 0.015
_WARN_FRAC = 0.6


def _make_watchdog(**kwargs):
    from toolcall_lm.training.watchdog import TrainingWatchdog
    defaults = dict(
        stall_timeout_minutes=_TIMEOUT_S / 60,
        warn_fraction=_WARN_FRAC,
        fail_on_stall=False,
        poll_interval_seconds=_POLL_S,
        grace_period_seconds=_POLL_S * 3,
    )
    defaults.update(kwargs)
    return TrainingWatchdog(**defaults)


class TestWatchdogHeartbeat:
    def test_healthy_heartbeat_no_stall(self, caplog):
        wd = _make_watchdog()
        cb = wd.callback
        args = MagicMock()
        state = MagicMock()
        control = MagicMock()

        wd.start()
        # Keep beating faster than the timeout
        deadline = time.monotonic() + _TIMEOUT_S * 2
        while time.monotonic() < deadline:
            cb.on_log(args, state, control)
            time.sleep(_POLL_S * 0.5)
        wd.stop()

        assert "[Watchdog] Training appears stalled" not in caplog.text

    def test_warning_fires_before_stall(self, caplog):
        wd = _make_watchdog()
        wd.start()
        # Do NOT beat — let it stall
        time.sleep(_TIMEOUT_S * 1.5)
        wd.stop()

        assert "No training activity detected" in caplog.text

    def test_stall_fires_without_heartbeat(self, caplog):
        wd = _make_watchdog()
        wd.start()
        time.sleep(_TIMEOUT_S * 2.0)
        wd.stop()

        assert "Training appears stalled" in caplog.text

    def test_no_false_positive_during_eval(self, caplog):
        """on_prediction_step must keep the watchdog alive during evaluation."""
        wd = _make_watchdog()
        cb = wd.callback
        args = MagicMock()
        state = MagicMock()
        control = MagicMock()

        wd.start()
        # Simulate eval: only prediction steps fire (no on_log)
        deadline = time.monotonic() + _TIMEOUT_S * 2
        while time.monotonic() < deadline:
            cb.on_prediction_step(args, state, control)
            time.sleep(_POLL_S * 0.5)
        wd.stop()

        assert "Training appears stalled" not in caplog.text

    def test_no_false_positive_during_checkpoint_save(self, caplog):
        """on_save must keep the watchdog alive during slow checkpoint writes."""
        wd = _make_watchdog()
        cb = wd.callback
        args = MagicMock()
        state = MagicMock()
        control = MagicMock()

        wd.start()
        deadline = time.monotonic() + _TIMEOUT_S * 2
        while time.monotonic() < deadline:
            cb.on_save(args, state, control)
            time.sleep(_POLL_S * 0.5)
        wd.stop()

        assert "Training appears stalled" not in caplog.text

    def test_on_step_end_propagates_stall_event(self):
        """on_step_end sets control.should_training_stop when stall_event is set."""
        from toolcall_lm.training.watchdog import _Heartbeat, WatchdogCallback
        hb = _Heartbeat()
        cb = WatchdogCallback(hb)
        args = MagicMock()
        state = MagicMock()
        control = MagicMock()
        control.should_training_stop = False

        # Before stall_event: no change
        cb.on_step_end(args, state, control)
        assert not control.should_training_stop

        # After stall_event is set: should_training_stop becomes True
        hb.stall_event.set()
        cb.on_step_end(args, state, control)
        assert control.should_training_stop

    def test_on_train_begin_resets_clock(self):
        """on_train_begin resets last_activity so model-load time doesn't count."""
        from toolcall_lm.training.watchdog import _Heartbeat, WatchdogCallback
        hb = _Heartbeat()
        # Artificially age the heartbeat
        import time as _time
        old_ts = _time.monotonic() - 9999
        with hb._lock:
            hb.last_activity = old_ts

        cb = WatchdogCallback(hb)
        cb.on_train_begin(MagicMock(), MagicMock(), MagicMock())

        elapsed = _time.monotonic() - hb.last_activity
        assert elapsed < 1.0, "on_train_begin should have reset the clock"


# ============================================================
# Part 3: Notifier
# ============================================================

def _make_notifier(**kwargs):
    from toolcall_lm.utils.notifier import TrainingNotifier
    defaults = dict(run_name="test-run", enabled=True, timeout_s=2.0)
    defaults.update(kwargs)
    return TrainingNotifier(**defaults)


class TestNotifierDisabled:
    def test_disabled_sends_nothing(self):
        notifier = _make_notifier(enabled=False, discord_webhook="https://example.com")
        with patch("urllib.request.urlopen") as mock_open:
            notifier.send_start()
            notifier.send_complete("/some/path")
            notifier.wait_for_pending()
        mock_open.assert_not_called()


class TestNotifierDiscord:
    def test_discord_success(self):
        notifier = _make_notifier(discord_webhook="https://discord.example.com/hook")
        mock_response = MagicMock()
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = MagicMock(return_value=False)
        with patch("urllib.request.urlopen", return_value=mock_response) as mock_open:
            notifier.send_start()
            notifier.wait_for_pending()
        assert mock_open.called
        req = mock_open.call_args[0][0]
        body = json.loads(req.data.decode())
        assert "content" in body

    def test_discord_network_failure_swallowed(self):
        import urllib.error
        notifier = _make_notifier(discord_webhook="https://discord.example.com/hook")
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("connection refused"),
        ):
            notifier.send_failure("test error")
            notifier.wait_for_pending()
        # Should not raise

    def test_discord_payload_contains_run_name(self):
        notifier = _make_notifier(
            run_name="myrun",
            discord_webhook="https://discord.example.com/hook",
        )
        captured = []

        def fake_open(req, timeout=None):
            captured.append(json.loads(req.data.decode()))
            r = MagicMock()
            r.__enter__ = lambda s: s
            r.__exit__ = MagicMock(return_value=False)
            return r

        with patch("urllib.request.urlopen", side_effect=fake_open):
            notifier.send_start()
            notifier.wait_for_pending()

        assert captured
        assert "myrun" in captured[0]["content"]


class TestNotifierTelegram:
    def test_telegram_success(self):
        notifier = _make_notifier(
            telegram_bot_token="TOKEN123",
            telegram_chat_id="-1001234567890",
        )
        mock_response = MagicMock()
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = MagicMock(return_value=False)
        with patch("urllib.request.urlopen", return_value=mock_response) as mock_open:
            notifier.send_start()
            notifier.wait_for_pending()
        assert mock_open.called
        req = mock_open.call_args[0][0]
        assert "api.telegram.org" in req.full_url
        body = json.loads(req.data.decode())
        assert body["chat_id"] == "-1001234567890"

    def test_telegram_network_failure_swallowed(self):
        import urllib.error
        notifier = _make_notifier(
            telegram_bot_token="TOKEN123",
            telegram_chat_id="-1001234567890",
        )
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("timeout"),
        ):
            notifier.send_stall(25.0)
            notifier.wait_for_pending()
        # Should not raise

    def test_telegram_not_called_without_credentials(self):
        notifier = _make_notifier(
            discord_webhook="https://discord.example.com/hook",
            # no telegram credentials
        )
        calls = []

        def fake_open(req, timeout=None):
            calls.append(req.full_url)
            r = MagicMock()
            r.__enter__ = lambda s: s
            r.__exit__ = MagicMock(return_value=False)
            return r

        with patch("urllib.request.urlopen", side_effect=fake_open):
            notifier.send_start()
            notifier.wait_for_pending()

        assert all("telegram" not in url for url in calls)


class TestNotifierGeneric:
    def test_generic_failure_swallowed(self):
        import urllib.error
        notifier = _make_notifier(generic_webhook="https://example.com/hook")
        with patch(
            "urllib.request.urlopen",
            side_effect=ConnectionResetError("reset"),
        ):
            notifier.send_complete("/some/final")
            notifier.wait_for_pending()
        # Should not raise

    def test_generic_payload_schema(self):
        notifier = _make_notifier(
            run_name="schematest",
            generic_webhook="https://example.com/hook",
        )
        captured = []

        def fake_open(req, timeout=None):
            captured.append(json.loads(req.data.decode()))
            r = MagicMock()
            r.__enter__ = lambda s: s
            r.__exit__ = MagicMock(return_value=False)
            return r

        with patch("urllib.request.urlopen", side_effect=fake_open):
            notifier.send_failure("OOM", traceback_str="Traceback ...")
            notifier.wait_for_pending()

        assert captured
        payload = captured[0]
        assert payload["run_name"] == "schematest"
        assert payload["event"] == "training_failure"
        assert "reason" in payload
        assert "traceback" in payload
        assert "timestamp" in payload
        assert "hostname" in payload

    def test_send_watchdog_warning_dispatched(self):
        notifier = _make_notifier(generic_webhook="https://example.com/hook")
        captured = []

        def fake_open(req, timeout=None):
            captured.append(json.loads(req.data.decode()))
            r = MagicMock()
            r.__enter__ = lambda s: s
            r.__exit__ = MagicMock(return_value=False)
            return r

        with patch("urllib.request.urlopen", side_effect=fake_open):
            notifier.send_watchdog_warning(20.5)
            notifier.wait_for_pending()

        assert captured
        assert captured[0]["event"] == "watchdog_warning"
        assert captured[0]["elapsed_minutes"] == pytest.approx(20.5)

    def test_all_channels_fire_per_dispatch(self):
        """A single send_start with all three channels triggers three urlopen calls."""
        notifier = _make_notifier(
            discord_webhook="https://discord.example.com/hook",
            telegram_bot_token="TOKEN",
            telegram_chat_id="-123",
            generic_webhook="https://example.com/hook",
        )
        calls = []

        def fake_open(req, timeout=None):
            calls.append(req.full_url)
            r = MagicMock()
            r.__enter__ = lambda s: s
            r.__exit__ = MagicMock(return_value=False)
            return r

        with patch("urllib.request.urlopen", side_effect=fake_open):
            notifier.send_start()
            notifier.wait_for_pending()

        assert len(calls) == 3
        domains = {url.split("/")[2] for url in calls}
        assert any("discord" in d for d in domains)
        assert any("telegram" in d for d in domains)
        assert any("example.com" in d for d in domains)


# ============================================================
# Part 4: Environment variable overrides (apply_env_overrides)
# ============================================================

class TestNotifierEnvOverrides:
    """apply_env_overrides must implement: env var > YAML > null default."""

    def _base_cfg(self, **notif_overrides):
        from toolcall_lm.utils.config import DotDict
        return DotDict({
            "model": DotDict({"name": "test-model"}),
            "notifications": DotDict({
                "enabled": False,
                "telegram_bot_token": None,
                "telegram_chat_id": None,
                "discord_webhook": None,
                "generic_webhook": None,
                **notif_overrides,
            }),
        })

    def test_env_token_overrides_yaml_token(self, monkeypatch):
        """TELEGRAM_BOT_TOKEN env var beats the YAML value."""
        from toolcall_lm.utils.config import apply_env_overrides
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "env-token")
        monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
        cfg = self._base_cfg(telegram_bot_token="yaml-token")
        result = apply_env_overrides(cfg)
        assert result["notifications"]["telegram_bot_token"] == "env-token"

    def test_env_chat_id_overrides_yaml(self, monkeypatch):
        """TELEGRAM_CHAT_ID env var beats the YAML value."""
        from toolcall_lm.utils.config import apply_env_overrides
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "env-chat")
        monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
        cfg = self._base_cfg(telegram_chat_id="yaml-chat")
        result = apply_env_overrides(cfg)
        assert result["notifications"]["telegram_chat_id"] == "env-chat"

    def test_discord_env_overrides_yaml(self, monkeypatch):
        """DISCORD_WEBHOOK env var beats the YAML value."""
        from toolcall_lm.utils.config import apply_env_overrides
        monkeypatch.setenv("DISCORD_WEBHOOK", "https://env-discord.example.com")
        cfg = self._base_cfg(discord_webhook="https://yaml-discord.example.com")
        result = apply_env_overrides(cfg)
        assert result["notifications"]["discord_webhook"] == "https://env-discord.example.com"

    def test_generic_env_overrides_yaml(self, monkeypatch):
        """GENERIC_WEBHOOK env var beats the YAML value."""
        from toolcall_lm.utils.config import apply_env_overrides
        monkeypatch.setenv("GENERIC_WEBHOOK", "https://env-generic.example.com")
        cfg = self._base_cfg(generic_webhook="https://yaml-generic.example.com")
        result = apply_env_overrides(cfg)
        assert result["notifications"]["generic_webhook"] == "https://env-generic.example.com"

    def test_yaml_fallback_when_env_absent(self, monkeypatch):
        """When env var is not set, YAML value is used unchanged."""
        from toolcall_lm.utils.config import apply_env_overrides
        monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
        monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
        cfg = self._base_cfg(
            telegram_bot_token="yaml-token",
            telegram_chat_id="yaml-chat",
        )
        result = apply_env_overrides(cfg)
        assert result["notifications"]["telegram_bot_token"] == "yaml-token"
        assert result["notifications"]["telegram_chat_id"] == "yaml-chat"

    def test_notifications_enabled_env_true(self, monkeypatch):
        """NOTIFICATIONS_ENABLED=true flips enabled from false to true."""
        from toolcall_lm.utils.config import apply_env_overrides
        for truthy in ("true", "1", "yes", "True", "YES"):
            monkeypatch.setenv("NOTIFICATIONS_ENABLED", truthy)
            cfg = self._base_cfg()
            result = apply_env_overrides(cfg)
            assert result["notifications"]["enabled"] is True, f"failed for value={truthy!r}"

    def test_notifications_enabled_env_false(self, monkeypatch):
        """NOTIFICATIONS_ENABLED=false keeps enabled as false."""
        from toolcall_lm.utils.config import apply_env_overrides
        for falsy in ("false", "0", "no"):
            monkeypatch.setenv("NOTIFICATIONS_ENABLED", falsy)
            cfg = self._base_cfg(enabled=True)
            result = apply_env_overrides(cfg)
            assert result["notifications"]["enabled"] is False, f"failed for value={falsy!r}"

    def test_missing_all_credentials_notifier_is_noop(self, monkeypatch):
        """With no credentials anywhere, notifier is a no-op and doesn't raise."""
        from toolcall_lm.utils.config import DotDict, apply_env_overrides
        for key in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "DISCORD_WEBHOOK", "GENERIC_WEBHOOK"):
            monkeypatch.delenv(key, raising=False)
        cfg = DotDict({"model": DotDict({"name": "test"})})
        result = apply_env_overrides(cfg)

        from toolcall_lm.utils.notifier import TrainingNotifier
        notif_cfg = result.get("notifications", {})
        notifier = TrainingNotifier(
            run_name="test",
            discord_webhook=notif_cfg.get("discord_webhook") or None,
            telegram_bot_token=notif_cfg.get("telegram_bot_token") or None,
            telegram_chat_id=str(notif_cfg.get("telegram_chat_id") or "") or None,
            generic_webhook=notif_cfg.get("generic_webhook") or None,
            enabled=True,
        )
        with patch("urllib.request.urlopen") as mock_open:
            notifier.send_start()
            notifier.wait_for_pending()
        mock_open.assert_not_called()

    def test_partial_telegram_credentials_skipped(self, monkeypatch):
        """Token without chat_id means Telegram send is skipped (no crash)."""
        from toolcall_lm.utils.notifier import TrainingNotifier
        monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
        notifier = TrainingNotifier(
            run_name="test",
            telegram_bot_token="some-token",
            telegram_chat_id=None,
            enabled=True,
        )
        with patch("urllib.request.urlopen") as mock_open:
            notifier.send_start()
            notifier.wait_for_pending()
        # urlopen should NOT be called for Telegram (no chat_id)
        telegram_calls = [
            c for c in mock_open.call_args_list
            if "telegram" in (c[0][0].full_url if c[0] else "")
        ]
        assert not telegram_calls

    def test_notifications_section_created_when_absent(self, monkeypatch):
        """apply_env_overrides creates notifications dict if missing from cfg."""
        from toolcall_lm.utils.config import DotDict, apply_env_overrides
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "env-token")
        cfg = DotDict({"model": DotDict({"name": "test"})})
        result = apply_env_overrides(cfg)
        assert "notifications" in result
        assert result["notifications"]["telegram_bot_token"] == "env-token"
