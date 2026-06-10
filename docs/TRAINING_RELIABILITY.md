# Training Reliability Guide

A lightweight reliability stack for long ToolCallLM training runs:
automatic checkpoint resume, stall detection, failure webhooks, and
SSH-safe session persistence via tmux.

No Airflow, Kubernetes, Prometheus, or Grafana required.

---

## Table of Contents

1. [Session Persistence with tmux](#1-session-persistence-with-tmux)
2. [Automatic Checkpoint Resume](#2-automatic-checkpoint-resume)
3. [Training Watchdog](#3-training-watchdog)
4. [Failure Notifications](#4-failure-notifications)
5. [Telegram Status Bot](#5-telegram-status-bot)
6. [Secrets Management](#6-secrets-management)
7. [Failure Playbooks](#7-failure-playbooks)

---

## 1. Session Persistence with tmux

Training runs take hours. Without a persistent session, any SSH disconnect
kills the process and you lose all progress since the last checkpoint.

### Install tmux

```bash
# Ubuntu / Debian
sudo apt install tmux

# CentOS / RHEL
sudo yum install tmux
```

### Start a training session

```bash
# Create a named session
tmux new -s toolcalllm-train

# Inside the session: activate your environment and start training
conda activate toolcalllm          # or: source .venv/bin/activate
python scripts/train.py --config configs/train_toolmind.yaml

# Detach (leave training running): Ctrl+B  then  D
```

### Re-attach after SSH disconnect

```bash
ssh user@gpu-host
tmux attach -t toolcalllm-train
```

### List active sessions

```bash
tmux ls
```

### Monitor logs from outside the session

```bash
# Tail the training log without attaching to the session
tail -f outputs/checkpoints/<run_name>/training.log

# Or watch GPU utilisation in a second pane
watch -n 5 nvidia-smi
```

### Recommended layout: two-pane tmux

```
Ctrl+B  "       # split horizontally
Ctrl+B  ArrowUp # switch to top pane → run training
Ctrl+B  ArrowDn # switch to bottom pane → tail log / watch nvidia-smi
```

---

## 2. Automatic Checkpoint Resume

HuggingFace Trainer writes `checkpoint-N` directories automatically
(controlled by `train.save_strategy` and `train.save_steps` in your config).
The resume system detects the highest valid checkpoint and passes it to
`trainer.train(resume_from_checkpoint=...)`.

### CLI usage

```bash
# Default: resume from the latest checkpoint if one exists (recommended)
python scripts/train.py --config configs/train_toolmind.yaml

# Equivalent explicit form
python scripts/train.py --config configs/train_toolmind.yaml --resume auto

# Force fresh start (ignore existing checkpoints)
python scripts/train.py --config configs/train_toolmind.yaml --resume none

# Resume from a specific checkpoint directory
python scripts/train.py --config configs/train_toolmind.yaml \
    --resume outputs/checkpoints/toolmind-v1/checkpoint-3000
```

### What counts as a valid checkpoint?

All `checkpoint-N` directories are scanned and validated (newest first).
The first checkpoint that passes all three checks is selected.  If the
newest is corrupt, the system falls back to the next most recent — it
never silently falls all the way to "start fresh" when a valid older
checkpoint exists.

Validation checks (all three must pass):

1. `trainer_state.json` exists, is valid JSON, and has `global_step > 0`
2. `adapter_config.json` exists (PEFT adapter configuration)
3. `adapter_model.safetensors` or `adapter_model.bin` exists (LoRA weights)

### Log output

Every resume decision prints a full audit table:

```
[Resume] Checkpoint audit:
[Resume]   Checkpoint               Valid?  Reason                              
[Resume]   -------------------------------------------------------------------------------
[Resume]   checkpoint-5000          NO      missing adapter_model weights       
[Resume]   checkpoint-4000          NO      trainer_state.json unreadable: ...  
[Resume]   checkpoint-3000          YES     step=3000                           <-- SELECTED
[Resume]   checkpoint-2000          YES     step=2000                           
[Resume] Resuming from: checkpoint-3000
```

Or when starting fresh:

```
[Resume] No checkpoint directories found — starting fresh
```

Or when all checkpoints are corrupt:

```
[Resume] No valid checkpoint among 3 candidate(s) — starting fresh
```

### Checkpoint cadence (configured in YAML)

| Config key | Default | Notes |
|---|---|---|
| `train.save_strategy` | `steps` | Also supports `"epoch"` |
| `train.save_steps` | `200` | Save every 200 steps |
| `train.save_total_limit` | `3` | Keep only the 3 most recent |

Increase `save_steps` on slower storage (NFS mounts) and decrease it on
runs with aggressive LR schedules where you want fine-grained rollback.

---

## 3. Training Watchdog

The watchdog detects frozen processes: hung dataloaders, CUDA deadlocks,
NaN loss spirals that cause no step progress, or any other condition where
the training loop has stopped logging steps.

### How it works

`WatchdogCallback` stamps a heartbeat on four events:
- `on_log` — every `logging_steps` training steps (the primary signal)
- `on_prediction_step` — every eval batch (prevents false positives during long evals)
- `on_save` — each checkpoint write (prevents false positives during slow NFS saves)
- `on_train_begin` — resets the clock after model loading

A daemon thread (`TrainingWatchdog`) polls the heartbeat every
`poll_interval_seconds` and runs a two-phase shutdown if a stall is detected:

1. **Warning** (at `stall_timeout_minutes × 0.67`): logs WARNING, sends webhook
2. **Stall** (at `stall_timeout_minutes`): logs ERROR, sends webhook. If
   `fail_on_stall: true`:
   - Phase 1: sets `should_training_stop=True` via `on_step_end` (graceful stop)
   - Phase 2: if training hasn't stopped after `grace_period_seconds`, flushes
     logs and calls `os._exit(1)` as a last resort

`os._exit(1)` is only used when the process is truly frozen (hung in C code,
CUDA deadlock, blocked dataloader) and cannot respond to the graceful signal.

No external process, no daemon, no Prometheus.

### Enable the watchdog

In your experiment config (or directly in `base.yaml`):

```yaml
watchdog:
  enabled: true
  stall_timeout_minutes: 30    # fire after 30 min of silence
  fail_on_stall: true          # attempt graceful stop, then exit(1)
  poll_interval_seconds: 60    # check every minute
  grace_period_seconds: 120    # wait 2 min for graceful stop before forcing exit
```

### Sample log output

```
[Watchdog] Started  stall_timeout=30 min  fail_on_stall=True  grace=120 s
[Watchdog] No training activity detected for 20 minutes         # WARNING at ~20 min
[Watchdog] Training appears stalled                             # ERROR at 30 min
[Watchdog] Last activity: 30 minutes ago
[Watchdog] Graceful stop signaled via should_training_stop.
[Watchdog] Force exit in 120 s if training is frozen.
[Watchdog] Training did not stop within 120 s grace period — forcing exit(1)
```

### Tuning the timeout

| Scenario | Recommended timeout |
|---|---|
| Dense dataset, fast GPU | 15 min |
| Large dataset with eval steps | 30–45 min |
| Multi-node with slow checkpointing | 60 min |

The heartbeat fires on every `on_log` event, which happens every
`train.logging_steps` training steps. For very large datasets or very
slow steps, increase `poll_interval_seconds` so the watchdog thread
doesn't wake up unnecessarily often.

---

## 4. Failure Notifications

Get pinged on Discord (or any webhook) when training starts, finishes,
fails, or stalls. All HTTP requests are fire-and-forget — a network error
or misconfigured URL will never crash training.

### Discord setup

1. In your Discord server: **Edit Channel → Integrations → Webhooks → New Webhook**
2. Copy the webhook URL.
3. Add it to your config:

```yaml
notifications:
  enabled: true
  discord_webhook: "https://discord.com/api/webhooks/YOUR_ID/YOUR_TOKEN"
```

### Telegram setup

1. Message `@BotFather` on Telegram → `/newbot` → copy the token.
2. Add the bot to your channel/group and obtain the chat ID
   (send a message then call `https://api.telegram.org/botTOKEN/getUpdates`).
3. Add to your config:

```yaml
notifications:
  enabled: true
  telegram_bot_token: "123456789:ABCDEFabcdef..."
  telegram_chat_id: "-1001234567890"
```

### Generic webhook

Any endpoint that accepts `POST` with `Content-Type: application/json`:

```yaml
notifications:
  enabled: true
  generic_webhook: "https://your-service.example.com/hooks/training"
```

### Payload schema

```json
{
  "run_name": "toolmind-v1",
  "hostname": "dgx-a100-01",
  "timestamp": "2026-06-04T10:23:45.123456+00:00",
  "event": "training_failure",
  "reason": "CUDA out of memory",
  "traceback": "Traceback (most recent call last):\n  ..."
}
```

`event` is one of: `training_start`, `training_complete`, `training_failure`,
`watchdog_warning`, `watchdog_stall`.

Additional fields per event:

| Event | Extra fields |
|---|---|
| `training_start` | `checkpoint` (path or null) |
| `training_complete` | `adapter_path` |
| `training_failure` | `reason`, `traceback` |
| `watchdog_warning` | `elapsed_minutes` |
| `watchdog_stall` | `elapsed_minutes` |

### Channel reliability

All HTTP calls run in a daemon thread — they never block the training loop.

| Channel | Blocking? | Timeout | Failure behavior |
|---|---|---|---|
| Discord | No (daemon thread) | 10 s | Logged at DEBUG, training unaffected |
| Telegram | No (daemon thread) | 10 s | Logged at DEBUG, training unaffected |
| Generic webhook | No (daemon thread) | 10 s | Logged at DEBUG, training unaffected |

---

## 5. Telegram Status Bot

Query your training run from anywhere via Telegram — no SSH required.
The bot is **fully decoupled from training**: it runs in its own tmux session
and survives training crashes, restarts, and reboots.

### Architecture

```
tmux: statusbot                          tmux: toolcalllm-train
─────────────────────────────            ────────────────────────────
scripts/status_bot.py                    scripts/train.py
  └── reads ──▶ runtime/status.json ◀── StatusCallback (writes every step)
```

Training only writes `runtime/status.json`.  The bot only reads it.
They share no code, no threads, no sockets — only a file.

### Running the status bot

Start once and leave permanently:

```bash
tmux new -s statusbot
export TELEGRAM_BOT_TOKEN="123456789:ABCDEFabcdef..."
export TELEGRAM_CHAT_ID="1341603794"
python scripts/status_bot.py
# Ctrl+B D  to detach — bot keeps running
```

Re-attach any time:

```bash
tmux attach -t statusbot
```

The bot sends a startup message to Telegram when it comes online:

```
🟢 ToolCallLM Status Bot Online

Monitoring: /path/to/runtime/status.json

Commands:
/status
/health
/ping
```

### State machine

The bot computes training state from `runtime/status.json` independently —
no training code required:

| State | Condition | Indicator |
|---|---|---|
| ACTIVE | `updated_at` < 5 min ago | 🟢 |
| STALE | `updated_at` 5–30 min ago | 🟡 |
| OFFLINE | `updated_at` > 30 min ago, or file missing | ⚫ |
| FAILED | `status.state == "failed"` | 🔴 |
| COMPLETE | `status.state == "complete"` | ✅ |

FAILED and COMPLETE always take priority over age.

### Available commands

#### `/ping`

Verify the bot itself is alive:
```
🏓 pong
```

#### `/status` — ACTIVE

```
🟢 Training Active

Run: `toolmind-v1`
Step: 12543
Loss: 0.2341
Last checkpoint: `checkpoint-12400`
Last update: 12 sec ago
GPU: 74.3 / 80.0 GB (93%)
```

#### `/status` — STALE

```
🟡 Training Unresponsive

Last update: 18 min ago

No recent training activity detected.
```

#### `/status` — OFFLINE

```
⚫ Host Offline

No status updates for 2h 14m.

Last known run:
`toolmind-v1`
```

#### `/status` — FAILED

```
🔴 Training Failed

Last step: 8421
Last checkpoint: `checkpoint-8400`
```

#### `/status` — COMPLETE

```
✅ Training Complete

Run: `toolmind-v1`
Final step: 15000
```

#### `/health`

Bot self-monitoring — always answers even when training is not running:

```
💚 Status Bot Healthy

Bot uptime: 3h 22m
Status file: ✅ exists
Last status update: 12 sec ago
Training state: active (step 12543)
```

Or when the status file is missing:

```
💚 Status Bot Healthy

Bot uptime: 3h 22m
Status file: ❌ missing
Last status update: never
Training state: offline
```

#### `/help`

```
ToolCallLM Training Bot

Available commands:
/status — current training state and metrics
/health — bot uptime and status file diagnostics
/ping   — verify the bot is alive
/help   — this message

Read-only. No control commands are available.
```

### Periodic heartbeat

Enable a "training alive" message sent to all configured channels every N hours:

```yaml
notifications:
  enabled: true
  daily_heartbeat: true
  heartbeat_interval_hours: 24   # or 6, 12, etc.
```

Sample heartbeat (Telegram):

```
✅ Training Alive

Run: toolmind-v1
Step: 12000
Loss: 0.1823
Last checkpoint: checkpoint-12000
Uptime: 14h 22m
```

### Status file schema

`runtime/status.json` is the single source of truth for the bot:

```json
{
  "run_name": "toolmind-v1",
  "state": "training",
  "global_step": 3500,
  "latest_loss": 0.2341,
  "start_time": "2026-06-04T08:00:00+00:00",
  "uptime_seconds": 8100,
  "last_checkpoint": "checkpoint-3000",
  "last_heartbeat": "2026-06-04T10:15:00+00:00",
  "updated_at": "2026-06-04T10:15:32+00:00",
  "hostname": "dgx-a100-01",
  "watchdog_active": true,
  "notifications_enabled": true,
  "gpu_memory_used_gb": 74.3,
  "gpu_memory_total_gb": 80.0
}
```

The bot uses `updated_at` (stamped on every `on_log` event) for state detection.
The file is written atomically — the bot never reads a partial write.

### Security

| Property | Behaviour |
|---|---|
| Unauthorized chat | Silently dropped, WARNING logged, no reply sent |
| Unknown command | Silently ignored, no reply |
| `/stop`, `/restart`, `/shell` | Not implemented — treated as unknown |
| Token exposure | Set via env var only — never commit to YAML |

---

## 6. Secrets Management

**Do not commit tokens or webhook URLs to YAML files.**
YAML configs live in version control. Even a private repo can leak secrets
via forks, screenshots, or CI logs.

### Recommended pattern: environment variables

```bash
export NOTIFICATIONS_ENABLED=true
export TELEGRAM_BOT_TOKEN="123456789:ABCDEFabcdef..."
export TELEGRAM_CHAT_ID="-1001234567890"
export DISCORD_WEBHOOK="https://discord.com/api/webhooks/ID/TOKEN"

python scripts/train.py --config configs/train_toolmind.yaml
```

### .env file pattern (never commit)

```bash
# .env  ← add to .gitignore
NOTIFICATIONS_ENABLED=true
TELEGRAM_BOT_TOKEN=123456789:ABCDEFabcdef...
TELEGRAM_CHAT_ID=-1001234567890
DISCORD_WEBHOOK=https://discord.com/api/webhooks/ID/TOKEN
```

`scripts/train.py` calls `load_dotenv()` automatically, so `.env` is picked
up on every run.

### Precedence (highest wins)

```
Environment variable
       ↓
YAML config value
       ↓
Default (null / false)
```

### Supported environment variables

| Variable | YAML key | Notes |
|---|---|---|
| `NOTIFICATIONS_ENABLED` | `notifications.enabled` | Accepts `1`, `true`, `yes` |
| `TELEGRAM_BOT_TOKEN` | `notifications.telegram_bot_token` | From @BotFather |
| `TELEGRAM_CHAT_ID` | `notifications.telegram_chat_id` | Chat or channel ID |
| `DISCORD_WEBHOOK` | `notifications.discord_webhook` | Full webhook URL |
| `GENERIC_WEBHOOK` | `notifications.generic_webhook` | Any JSON POST endpoint |
| `BASE_MODEL` | `model.name` | HuggingFace model identifier |

### YAML with null values (secrets from env)

It is safe to commit YAML with `null` for secret fields:

```yaml
notifications:
  enabled: true       # can commit — not a secret
  discord_webhook: null         # set via DISCORD_WEBHOOK env var
  telegram_bot_token: null      # set via TELEGRAM_BOT_TOKEN env var
  telegram_chat_id: null        # set via TELEGRAM_CHAT_ID env var
```

### Testing your notification setup

```bash
# Validate configuration and send a test message to every channel
python scripts/test_notifications.py

# With a specific config file
python scripts/test_notifications.py --config configs/train_toolmind.yaml
```

Expected output on success:

```
Notification channel configuration:
[OK]    Telegram configured  chat_id=-1001234567890
[OK]    Discord configured

Sending test messages...
[OK]    Telegram — HTTP 200
[OK]    Discord — HTTP 204

2/2 channel(s) delivered successfully.
```

Expected output on failure:

```
[ERROR] TELEGRAM_BOT_TOKEN not configured
```

The script exits non-zero if any configured channel fails or if no channels
are configured at all.

---

## 7. Failure Playbooks

### SSH disconnect

**What happens:** Nothing — if you launched inside `tmux`, training
continues. `trainer_state.json` and checkpoint directories are written
to disk by the HF Trainer.

**Recovery:**
```bash
tmux attach -t toolcalllm-train
# training is still running; monitor with tail -f
```

### Process crash / SIGKILL / OOM killer

**What happens:** The Python process is killed. The most recent
`checkpoint-N` directory is intact (HF Trainer does an atomic rename
on checkpoint save). The `final/` directory may be absent if the crash
happened before training completed.

**Recovery:**
```bash
# Resume automatically from the latest checkpoint
python scripts/train.py --config configs/train_toolmind.yaml
# (--resume auto is the default)
```

Expected log:
```
[Resume] Found checkpoint: checkpoint-3000
[Resume] Resuming training
```

### Host reboot

**What happens:** All processes die. Checkpoints on persistent storage
survive; in-progress gradient state is lost.

**Recovery:**
```bash
tmux new -s toolcalllm-train
python scripts/train.py --config configs/train_toolmind.yaml
```

### GPU OOM (Out Of Memory)

**What happens:** PyTorch raises `torch.cuda.OutOfMemoryError`. The
trainer exits non-zero. The last saved checkpoint is safe.

**Recovery:**
1. Reduce `train.per_device_train_batch_size` by half.
2. Increase `train.gradient_accumulation_steps` to compensate (keep the
   effective batch size the same).
3. Resume:

```bash
python scripts/train.py --config configs/train_toolmind.yaml
```

If OOM happens reproducibly on a single batch, also try:
- `train.gradient_checkpointing: true` (trades compute for VRAM)
- `tokenizer.max_seq_length: 4096` (drop fewer long examples)
- `quantization.mode: nf4` (switch to QLoRA)

### Training stall

**What happens:** The watchdog fires a WARNING, then an ERROR.
If `fail_on_stall: true`, the process exits with code 1.

**Diagnosis:**
```bash
# Check the last few lines of the training log
tail -50 outputs/checkpoints/<run_name>/training.log

# Check GPU state
nvidia-smi

# Check system memory
free -h

# Look for zombie dataloader workers
ps aux | grep python
```

Common causes and fixes:

| Cause | Fix |
|---|---|
| Dataloader deadlock | Set `train.dataloader_num_workers: 0` to eliminate workers |
| NaN loss loop | Check dataset for corrupted rows; try `train.max_grad_norm: 0.3` |
| Checkpoint write stall on NFS | Increase `train.save_steps`; check NFS mount health |
| NCCL hang (multi-GPU) | Set `NCCL_TIMEOUT=1800` and `TORCH_NCCL_BLOCKING_WAIT=1` |

**Recovery after stall:**
```bash
# Kill any zombie process
kill -9 <pid>

# Resume from last checkpoint
python scripts/train.py --config configs/train_toolmind.yaml
```

### Successful completion

**What happens:**
1. `trainer.train()` returns.
2. The final adapter is saved to `output_dir/final/`.
3. `send_complete` fires a Discord/webhook notification.
4. The process exits 0.

**Post-run checklist:**
```bash
# Verify the final adapter
python scripts/validate_checkpoint.py \
    --checkpoint outputs/checkpoints/<run_name>/final

# Run the smoke test
python scripts/smoke_test.py \
    --checkpoint outputs/checkpoints/<run_name>/final

# Archive checkpoints you no longer need to free disk
rm -rf outputs/checkpoints/<run_name>/checkpoint-*/
```

---

## Quick-reference: Common Commands

```bash
# Start a persistent training session
tmux new -s toolcalllm-train
python scripts/train.py --config configs/train_toolmind.yaml

# Detach
Ctrl+B D

# Re-attach
tmux attach -t toolcalllm-train

# Resume after any interruption (default behaviour)
python scripts/train.py --config configs/train_toolmind.yaml

# Force fresh start
python scripts/train.py --config configs/train_toolmind.yaml --resume none

# Resume from specific step
python scripts/train.py --config configs/train_toolmind.yaml \
    --resume outputs/checkpoints/toolmind-v1/checkpoint-5000

# Tail training log
tail -f outputs/checkpoints/toolmind-v1/training.log

# Check GPU
watch -n 5 nvidia-smi
```
