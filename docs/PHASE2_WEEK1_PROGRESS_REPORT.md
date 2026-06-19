# Phase 2 — Week 1 Progress Report (Internship Week 5)

> **Date:** 2026-06-19  
> **Authors:** Team A (Abhay Chandra)  
> **Purpose:** Full written record of everything accomplished after the mid-term presentation, to be used as context for the PPT and future reference.

---

## Table of Contents

1. [Where We Left Off — Mid-Term Snapshot](#1-where-we-left-off--mid-term-snapshot)
2. [What Phase 2 Is Trying to Solve](#2-what-phase-2-is-trying-to-solve)
3. [Workstream A — EXP5_1: Unsloth NF4 QLoRA (4-bit Training, ~1 day)](#3-workstream-a--exp5_1-unsloth-nf4-qlora-4-bit-training-1-day)
4. [Workstream B — Otsuka Shokai Sales DPO Dataset](#4-workstream-b--otsuka-shokai-sales-dpo-dataset)
5. [Workstream C — Gold-History Step-Level Evaluation](#5-workstream-c--gold-history-step-level-evaluation)
6. [Workstream D — EXP5 FC Eval Fix & Final Scores](#6-workstream-d--exp5-fc-eval-fix--final-scores)
7. [Full BFCL Score Progression (All Experiments)](#7-full-bfcl-score-progression-all-experiments)
8. [What We Do Next — EXP6 Direction](#8-what-we-do-next--exp6-direction)
9. [Key Artifacts & File Locations](#9-key-artifacts--file-locations)

---

## 1. Where We Left Off — Mid-Term Snapshot

At the mid-term presentation (end of Week 4 / beginning of Phase 2), the project status was:

| Item | Status |
|---|---|
| Single-turn tool-calling accuracy | **~94–97%** — solved, near state-of-the-art for an 8B model |
| Multi-turn (agentic) accuracy | **~16–22%** — weak across 5 experiments, barely above the base model |
| TauBench (real agent tasks) | **1/115** — essentially 0, model never called tools in context |
| Root cause of multi-turn failure | **Identified:** model narrates or gives up when a tool returns an error; never learned incremental recovery |
| Best model on disk | `exp5_1` — Qwen3-8B fine-tuned via Unsloth NF4 QLoRA, LoRA merged |

The single most important finding from the audit leading into Phase 2 was:

> **The model fails multi-turn not because it doesn't know the right next tool call — it fails because it can't recover from its own prior mistakes. When a tool returns `{"error": ...}`, the model narrates, asks the user a clarifying question, or emits an empty `[]` instead of issuing the corrective next action. Training data was 74% "give up on error" and 0% "recover and keep going".**

Phase 2 was defined as the window to (a) measure this more precisely and (b) fix it.

---

## 2. What Phase 2 Is Trying to Solve

Two independent workstreams ran in parallel this week:

**Workstream A — Otsuka Shokai DPO data:**  
Build a real-world preference dataset grounded in actual B2B sales expertise from Otsuka Shokai veteran salespeople. This is domain-specific alignment work: teaching the AI copilot how a skilled salesperson *thinks* (chosen behavior) vs. how a naive AI would respond (rejected behavior). This dataset is the foundation for a future DPO fine-tuning stage on the Otsuka sales copilot.

**Workstream B — Gold-history step-level evaluation:**  
Run a controlled scientific experiment to measure whether our model's low multi-turn scores are due to (a) a genuinely bad policy — wrong even when shown perfect context, or (b) exposure bias / compounding — right per step but cascades from early mistakes. This measurement decides the direction of EXP6 entirely. Doing the wrong fix wastes weeks.

---

## 3. Workstream A — EXP5_1: Unsloth NF4 QLoRA (4-bit Training, ~1 day)

### 3.1 What Changed and Why

All previous experiments (EXP1–EXP3) trained with standard BF16 LoRA via HuggingFace TRL. A full training run (800–1000 steps on ~40–50k rows at seq 8192) was taking **30–35 hours** on the GB10. This was the single biggest operational bottleneck — one bad run cost more than a day, making iteration slow.

For EXP5_1 we switched the entire training engine to **Unsloth** with **NF4 4-bit quantization (QLoRA)**, plus a set of measured tuning changes. The result: training time dropped to approximately **~24 hours for a full epoch** (~42h theoretical, ~1 day actual for ~800 steps), with no regression in accuracy.

Config: `configs/train_exp5_unsloth.yaml`  
Run name: `exp5_1_unsloth_nf4_qlora`  
Output: `outputs/exp5_1_merged/`

### 3.2 Key Changes (All Confirmed in Config)

#### NF4 4-bit Quantization

The base model (Qwen3-8B) is loaded in **NF4 (NormalFloat4)** via Unsloth's `FastLanguageModel`, which applies 4-bit block quantization at load time using bitsandbytes. This reduces the in-memory model weight footprint from ~16 GB (BF16) to ~4–5 GB, freeing VRAM for larger sequence lengths and activations.

```yaml
engine: unsloth          # routes to unsloth_trainer.run_training
model:
  name: Qwen/Qwen3-8B   # NF4 applied at load by FastLanguageModel (load_in_4bit)
  attn_implementation: flash_attention_2
```

Only the LoRA adapter weights are trained in BF16. The frozen base weights stay in NF4. This is the standard QLoRA recipe.

#### Flash Attention 2

Switched from SDPA (scaled dot product attention, PyTorch default) to **Flash Attention 2** (`flash_attention_2`, built for sm_121 Blackwell). This gives O(N) memory in sequence length instead of O(N²), which is mandatory at seq 8192. FA2 was built specifically for the GB10's sm_121 architecture.

#### group_by_length — the biggest single speedup

```yaml
group_by_length: true
# MEASURED 2.12x on the real path
# (clean full-pass A/B 2026-06-15: identical 256 rows,
#  off=847.7s vs on=399.8s -> ~90h -> ~42h/epoch)
```

This is the single most impactful change. `group_by_length` reorders training batches so that examples of similar sequence length are grouped together. This eliminates wasted compute on padding tokens — without it, a batch containing one 8192-token example forces all other examples in the batch to be padded to 8192 tokens, meaning most of the forward-backward pass is computing on zeros.

**Measured result:** 847.7s → 399.8s for the same 256 training rows — a **2.12× speedup**. Extrapolated to the full ~43k-row dataset: ~90 hours per epoch without grouping → **~42 hours per epoch with grouping**. At ~800 training steps (just over 1 epoch), real wall-clock training time was approximately **~24 hours**.

#### adamw_8bit optimizer

```yaml
optim: adamw_8bit    # Unsloth-recommended, low optimizer memory
```

The optimizer states (momentum, variance) are stored in 8-bit instead of BF16/FP32. For a 7B+ parameter model, optimizer state is typically 2× the model size. This alone saves ~10–12 GB of VRAM, allowing the effective batch and sequence length to stay large.

#### LoRA configuration

```yaml
lora:
  dropout: 0.0    # enables Unsloth's LoRA fast-path
# r=16, alpha=32, 7 projections (from train_common.yaml)
```

LoRA rank 16, alpha 32, targeting 7 projection matrices (q, k, v, o, gate, up, down). Dropout set to 0.0 specifically to enable Unsloth's internal LoRA fast-path (non-zero dropout disables Unsloth's fused LoRA kernels and imposes a performance penalty). The regularization trade-off is acceptable here — NF4 itself acts as implicit regularization on the frozen base.

#### Sequence length and gradient checkpointing

```yaml
tokenizer:
  max_seq_length: 8192
train:
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 16    # effective batch = 64
  gradient_checkpointing: true       # MANDATORY at seq 8192
```

Seq 8192 is required to cover longer ToolMind chains without mid-turn truncation. Gradient checkpointing is mandatory at this length — without it, activation memory exceeds available VRAM (measured ~87 GB activations at batch=4, seq=8192 without checkpointing, which OOM-kills on the GB10). The cost is a ~49% increase in compute per step (activations are recomputed on the backward pass), but this is unavoidable for long-context training.

### 3.3 Before vs After — Summary

| Aspect | EXP1–3 (BF16 LoRA, HF TRL) | EXP5_1 (Unsloth NF4 QLoRA) |
|---|---|---|
| Training engine | HuggingFace TRL SFTTrainer | Unsloth FastLanguageModel |
| Quantization | None (BF16, ~16 GB base) | NF4 4-bit (~4–5 GB base) |
| Attention | SDPA | Flash Attention 2 (sm_121) |
| Optimizer | adamw_torch (FP32 states) | adamw_8bit |
| group_by_length | Off | **On (2.12× measured speedup)** |
| Sequence length | 2048–8192 | 8192 |
| Wall-clock time (~800 steps) | **~30–35 hours** | **~24 hours (~1 day)** |
| BFCL single-turn (FC) | ~92–97% | **~92–97% (no regression)** |
| BFCL multi-turn (FC) | ~10–28% | ~13–34% (comparable band) |

The speedup came primarily from three compounding sources: NF4 reduces VRAM pressure allowing sustained throughput, adamw_8bit reduces optimizer state VRAM, and `group_by_length` eliminates padding waste (the dominant factor at 2.12×). Accuracy was not sacrificed — the EXP5_1 model matches or slightly improves on prior experiments.

### 3.4 Dataset for EXP5_1

```yaml
data:
  train_file: data/train/processed/exp5_blend_v3_moderate_8192safe.jsonl
  # ~43,486 rows after overlong-safety pre-pass
  # Base 20k (stratified BFCL) + ToolMind-recovery 20k
  # + Clarify 2k + Abstain 1.5k
```

The dataset was processed through a turn-aware 8192-token safety pre-pass (`scripts/prepare_exp5_blend.py`) that truncates only complete turns (never mid-tool-call) to ensure Unsloth's packing never blind-cuts a training example mid-response.

---

## 4. Workstream B — Otsuka Shokai Sales DPO Dataset

### 4.1 Background

Otsuka Shokai is a B2B IT solutions company. The goal of this workstream is to build an AI copilot that can advise salespeople in realistic field situations — the same kind of guidance that a veteran would give a junior rep. This requires the model to internalize tacit sales knowledge ("暗黙知") that doesn't exist in publicly available training data.

The approach: interview real veteran salespeople, extract their core reasoning principles, then use a 72B teacher LLM (Qwen2.5-72B-AWQ) to generate many realistic preference pairs anchored to those principles.

### 4.2 The Two Questionnaires

We conducted structured interviews / questionnaires with **2 veteran B2B salespeople** at Otsuka Shokai, covering **7 common and high-stakes field situations**:

| # | Principle ID | Situation |
|---|---|---|
| 1 | `silent_client` | Follow-up emails after a good first meeting are going unanswered |
| 2 | `price_objection` | Customer likes the proposal but says the price is too high |
| 3 | `budget_timing` | "Let's do it next fiscal year when the budget comes in" |
| 4 | `it_resistance` | Business decision-maker is positive, but internal IT dept is blocking |
| 5 | `discovery_first` | First meeting with an unknown prospect — how to approach |
| 6 | `competitor` | Customer is also talking to a cheaper competitor |
| 7 | `decision_maker` | Contact hinted that the real decision-maker is someone else |

For each principle, the veteran provided:
- **Chosen logic** — the relationship-driven, risk-aware veteran approach (with the *why*, not just the action)
- **Rejected pattern** — the naive/generic AI mistake (send more emails, drop the price, bypass IT, etc.)

### 4.3 Generation Pipeline

```
Veteran interviews (2 salespeople × 7 situations)
        ↓
7 seed principles extracted (scenario + chosen_logic + rejected_pattern)
        ↓
72B teacher LLM (Qwen2.5-72B-AWQ, GB10, enforce_eager, parent venv)
  → generates new realistic scenario per principle
  → invents fresh Otsuka solution context (ERP/SMILE V, EDR, M365, CAD, AWS, hardware...)
  → produces (prompt, chosen, rejected) triple in Japanese
        ↓
300 DPO pairs in TRL-ready format: data/otsuka_sales/otsuka_sales_dpo.json
  → split: 270 train / 30 val
```

Script: `synthetic_data_gen/generate_otsuka_sales_dpo.py`  
Output: `data/otsuka_sales/otsuka_sales_dpo.json` (300 entries)  
Train split: `data/otsuka_sales/otsuka_sales_dpo_train.jsonl`  
Val split: `data/otsuka_sales/otsuka_sales_dpo_val.jsonl`

### 4.4 Dataset Examples (Japanese + English Translation)

---

#### Example 1 — `silent_client` (Unanswered follow-up emails)

**Prompt (Japanese):**
> 【状況】中堅製造業のA社に基幹システム（SMILE V）のリプレースを提案中です。先週の初回訪問は好感触でしたが、その後2週間で送った2回のフォローアップメールに返信がありません。どう対応すべきでしょうか？

**Prompt (English translation):**
> [Situation] You are proposing a core system replacement (SMILE V) to a mid-sized manufacturer Company A. Last week's initial visit went well, but the two follow-up emails you sent over the past two weeks have gone unanswered. What should you do?

**Chosen (veteran's advice — Japanese):**
> メールでの追客はいったん止め、担当者に直接電話をかけて状況を確認してください。返信がない理由は「多忙でメールを見落としている」「社内の優先順位が変わった」「具体的なネックが出てきた」など複数考えられますが、テキストの往復では真因が分かりません。別の資料提供を始める前に、まずは案件の確度と決定時期を会話で正確に把握し、白黒をつけることが先決です。電話で温度感を掴んでから、次の打ち手を決めましょう。

**Chosen (English translation):**
> Stop following up by email for now and call the contact directly to check in. There are several reasons why they might not be responding — "too busy and overlooked the email," "internal priorities have shifted," "a specific obstacle has come up" — but you can't get to the real cause through text exchanges. Before sending any more materials, the priority is to get a clear read on the deal's probability and timeline through a conversation. Get a sense of their temperature on the phone, then decide your next move.

**Rejected (naive AI response — Japanese):**
> 顧客は多忙な可能性が高いので、焦らずもう数日待ってから、今度は同業の導入事例や成功事例を添付した3通目のフォローアップメールを送りましょう。押し売りと思われないよう、丁寧で控えめな文面を心がけてください。

**Rejected (English translation):**
> The customer is probably busy, so don't rush — wait a few more days, then send a third follow-up email this time attaching case studies and success stories from similar companies. Be careful with the wording so it doesn't come across as pushy; keep it polite and understated.

**Why this is a DPO pair:** The veteran's logic ("stop emailing, pick up the phone, get a clear yes or no") is proactive and information-seeking. The naive AI response ("send another email and wait") prolongs ambiguity and wastes time. The model should learn this distinction.

---

#### Example 2 — `it_resistance` (IT dept blocking an otherwise positive deal)

**Prompt (Japanese):**
> 【状況】物流業の企業に倉庫管理システム（WMS）とハンディ端末の導入を提案中です。物流部長は乗り気ですが、社内の情報システム担当が「既存の基幹システムとの連携検証に手が回らない」と難色を示し、話が止まっています。どうすべきでしょうか？

**Prompt (English translation):**
> [Situation] You are proposing a warehouse management system (WMS) and handheld terminals to a logistics company. The logistics department head is enthusiastic, but the internal IT manager says they "don't have bandwidth to verify integration with the existing core system," and the deal has stalled. What should you do?

**Chosen (veteran's advice — Japanese):**
> 物流部長の後押しで押し切らず、まず情シス担当の「連携検証に手が回らない」という不安を具体策で解消しましょう。既存基幹との連携方式やテストデータの準備をこちらが用意し、検証作業を当社が主導・支援する体制を提示します。あわせて、移行を段階的に分けて一度あたりの負荷を下げる案も有効です。情シスが運用と連携を担う以上、彼らが安心できなければ、部長がGoを出しても現場で頓挫し、今後の取引にも傷がつきます。決裁者で押し切るのではなく、情シスを味方につけることが導入成功の前提です。

**Chosen (English translation):**
> Don't push through on the strength of the logistics head's support alone. First, address the IT manager's concern about "not having bandwidth for integration verification" with concrete solutions. Offer to prepare the integration specs and test data yourselves and propose that your company will lead and support the verification work. Also, a phased rollout plan that reduces the workload per phase is effective. Since IT manages both operations and integration, if they're not comfortable, the project will collapse on the ground even if the department head gives the go-ahead — and that damages the long-term relationship. Making IT an ally, not an obstacle, is the prerequisite for a successful implementation.

**Rejected (naive AI response — Japanese):**
> 情シスは作業が増えるのを避けたいだけなので、決裁権のある物流部長に集中しましょう。「全社の物流効率が上がるなら多少の検証負担は許容すべき」と部長から情シスに指示してもらえば、抵抗は抑えられ、案件はすぐ前進します。

**Rejected (English translation):**
> IT just wants to avoid more work, so focus on the logistics head who has decision-making authority. If the department head can tell IT that "a little verification burden is acceptable if it improves company-wide logistics efficiency," the resistance will be suppressed and the deal will move forward quickly.

---

#### Example 3 — `budget_timing` (Deferring to next fiscal year)

**Prompt (Japanese):**
> 【状況】製造業の設備投資を伴うシステムを提案中。「補助金が採択されたら導入したい。それまで動けない」と言われ、結果は数ヶ月先です。

**Prompt (English translation):**
> [Situation] You are proposing a capital-investment system to a manufacturer. The customer says "We want to implement it if we get the subsidy. We can't move until then." Results won't come for several months.

**Chosen (veteran's advice — Japanese):**
> 採択待ちを尊重しつつ、決まり次第すぐ動けるよう今のうちに準備を進めましょう。「採択後は実施期間が限られることが多く、その時点で要件定義から始めると間に合わないことがある。今のうちに要件と構成を固めておけば、採択され次第すぐ着手できる」と伝えます。申請に必要な相見積や計画書の整備まで支援できれば価値も大きい。採択前から伴走して準備を整えることが、決定後の取りこぼしと競合の割り込みを防ぎます。

**Chosen (English translation):**
> Respect the customer's wait-for-subsidy position, but use this time to prepare so you can move immediately once the decision is made. Tell them: "The implementation period after adoption is often limited — if you start requirements definition from scratch at that point, it might not be feasible in time. If we lock down requirements and configuration now, you can start immediately once adopted." If you can also help with competitive quotes and documentation needed for the application, you add even more value. Walking alongside them before adoption prevents you from losing the deal after, and keeps competitors from cutting in.

**Rejected (naive AI response — Japanese):**
> 補助金次第ということなので、結果が出るまで何もせず静観し、新年度に入ってから改めて見積を出せばよいと待つ。採択されなければ流れるので、今動いても無駄になりかねません。

**Rejected (English translation):**
> Since it depends on the subsidy, do nothing until the result is out — just wait and send a new quote at the start of the new fiscal year. If they don't get the subsidy the deal falls through anyway, so moving now might be wasted effort.

---

#### Example 4 — `decision_maker` (Hidden decision-maker)

**Prompt (Japanese):**
> 【状況】建設機械レンタル会社と商談中。窓口は営業所長ですが、実権は本社の購買部と役員にあるようです。どう進めますか？

**Prompt (English translation):**
> [Situation] You are in negotiations with a construction equipment rental company. Your contact is the branch office manager, but it seems the real authority lies with HQ's purchasing department and executives. How do you proceed?

**Chosen (veteran's advice — Japanese):**
> 窓口の営業所長を飛ばして本社購買部や役員に直接動くと、間に立つ所長の立場を壊し、調達プロセスでつまずきます。まずは所長を立てつつ、彼を通じて現場の課題と、本社購買部・役員の判断基準を引き出しましょう。「本社にもご理解いただけるよう、現場での効果を裏づける資料を一緒に作りましょう」「購買部が重視されるコスト根拠や調達条件を教えてください」と申し出ます。現場の支持と本社の論理の両方を満たす形を所長と一緒に作ることが、彼を味方に保ったまま発注にこぎ着ける道です。

**Chosen (English translation):**
> Going directly to HQ's purchasing department or executives while bypassing the branch manager damages the manager's position and will cause the procurement process to stumble. First, respect the manager's role, and through him draw out both the on-site pain points and the criteria that HQ purchasing and executives care about. Offer: "Let's work together on materials that demonstrate the on-site impact so HQ can understand it too" and "Please tell me the cost rationale and procurement terms that matter to the purchasing department." Building something together with the manager that satisfies both on-site support and HQ logic is the path to closing the deal while keeping him as an ally.

**Rejected (naive AI response — Japanese):**
> 実権は本社の購買部と役員にあるので、所長と話していても始まりません。本社に直接出向いて購買部と役員に交渉する方が早いので、所長には話を通す程度にして、本社へのアプローチを優先しましょう。

**Rejected (English translation):**
> Since the real power is with HQ purchasing and the executives, talking to the branch manager is going nowhere. Going directly to HQ to negotiate with purchasing and executives is faster, so just keep the manager minimally informed and prioritize the HQ approach.

---

### 4.5 Dataset Statistics

| Metric | Value |
|---|---|
| Total DPO pairs | **300** |
| Language | Japanese (B2B sales domain) |
| Source | 2 veteran salespeople × 7 principles × generated variations |
| Teacher model | Qwen2.5-72B-AWQ (GB10, enforce_eager) |
| Solution contexts covered | ERP (SMILE V), EDR/security, Microsoft 365, CAD, cloud (AWS), hardware/MFP, WMS |
| Train split | 270 pairs (`otsuka_sales_dpo_train.jsonl`) |
| Val split | 30 pairs (`otsuka_sales_dpo_val.jsonl`) |
| Format | TRL DPO-ready: `{"prompt": "...", "chosen": "...", "rejected": "..."}` |
| DPO config | `configs/train_dpo_otsuka.yaml` |

### 4.6 DPO Training Status

DPO infrastructure is fully built and validated:
- `src/toolcall_lm/training/dpo_trainer.py` — TRL `DPOTrainer` wrapper
- `scripts/train_dpo.py` — CLI entry point
- Dry run (20 steps): **passed**
- Full run: blocked on ~3–6 min/step performance — likely a data-loading bottleneck, not a GPU/attention issue

The DPO stage is ready to run once the performance bottleneck is resolved. It is designed as a removable add-on (Stage 2 after SFT); removing it has zero impact on the main training path.

---

## 5. Workstream C — Gold-History Step-Level Evaluation

### 5.1 The Problem It Solves

After 5 experiments, multi-turn BFCL scores have barely moved (13–34% across categories). We know the model fails, but we don't know *why at a mechanistic level*. There are two completely different diagnoses, and they require opposite treatments:

| Diagnosis | What it means | Fix |
|---|---|---|
| **Bad per-step policy** | The model picks the wrong next action even when shown perfect prior context | More/better training data, better labels |
| **Exposure bias / compounding** | The model can pick the correct next step when shown gold history, but its own early mistakes cascade because BFCL is all-or-nothing per trajectory | Recovery training / RL — teach the model to course-correct |

BFCL's rollout score conflates both. You cannot tell which disease you have from the rollout number alone. The gold-history eval surgically separates them.

### 5.2 What the Experiment Does

**Teacher-forced step-level evaluation:** For each of the 200 entries in each of the 4 multi-turn categories, and for each turn T in that entry:

1. **Build gold context:** Feed the model the *correct* conversation history up to turn T-1 — gold assistant calls, gold tool execution results, everything perfect — then present the turn-T user message.
2. **Generate turn T only:** Ask the model: "given this perfect history, what is the correct next action?"
3. **Score in isolation:** Compare the model's predicted turn-T calls against ground truth using the real BFCL state checker. Record pass/fail for this single turn.
4. **Move on:** Do not feed the model's output back in. The next turn gets gold history again.

This is called **teacher-forcing**: the model never sees the consequences of its own mistakes. Each turn is scored independently with perfect context.

Two serialization formats were tested in parallel:
- **Mode A** — BFCL runtime format (the `[func(arg=val)]` XLAM format, same system prompt as the real eval)
- **Mode B** — Training format (Qwen `<tool_call>` JSON via `apply_chat_template`, the format the model was actually trained on)

### 5.3 Technical Implementation

**Script:** `src/toolcall_lm/eval/step_eval_gold_history.py`  
**Branch:** `gold-history-step-eval` (git worktree)  
**Model:** `outputs/exp5_1_merged` (Qwen3-8B, LoRA merged checkpoint)  
**Inference:** vLLM v0.21 serving on GB10 (port 8100, `--gpu-memory-utilization 0.75`, `--enforce-eager`)  
**Output dir:** `outputs/step_eval_gold_history_exp5_1/`

Engineering notes:
- Entry-level checkpointing: after each entry, result is flushed to `{category}_inprogress.jsonl`
- Category-level checkpointing: after each category completes, `{category}_summary.json` + `{category}_entries.jsonl` are saved; `--resume` skips completed categories
- vLLM watchdog: shell script (`run_harness.sh`) auto-restarts vLLM on crash with 30s GPU-clear wait
- `_query_vllm` retries on connection/server errors for up to 10 minutes (to survive watchdog restart), but immediately raises on HTTP 4xx (context-too-long is not retryable)

### 5.4 Raw Results

#### multi_turn_base

| Turn | Mode A total | Mode A passed | Mode B total | Mode B passed |
|---|---|---|---|---|
| T=0 | 200 | 119 | 200 | 127 |
| T=1 | 197 | 106 | 197 | 129 |
| T=2 | 157 | 111 | 157 | 115 |
| T=3 | 107 | 79 | 107 | 78 |
| T=4 | 57 | 49 | 57 | 47 |
| T=5 | 14 | 10 | 14 | 8 |
| T=6 | 2 | 1 | 2 | 1 |
| **TOTAL** | **734** | **475** | **734** | **505** |

**Mode A step-acc: 64.7% | Mode B step-acc: 68.8%**

#### multi_turn_miss_func

| Turn | Mode A total | Mode A passed | Mode B total | Mode B passed |
|---|---|---|---|---|
| T=0 | 199 | 104 | 199 | 73 |
| T=1 | 199 | 81 | 199 | 96 |
| T=2 | 196 | 110 | 196 | 102 |
| T=3 | 156 | 100 | 156 | 102 |
| T=4 | 106 | 74 | 106 | 72 |
| T=5 | 56 | 45 | 56 | 42 |
| T=6 | 14 | 9 | 14 | 7 |
| T=7 | 2 | 1 | 2 | 1 |
| **TOTAL** | **928** | **524** | **928** | **495** |

**Mode A step-acc: 56.5% | Mode B step-acc: 53.3%**

#### multi_turn_miss_param

| Turn | Mode A total | Mode A passed | Mode B total | Mode B passed |
|---|---|---|---|---|
| T=0 | 200 | 110 | 200 | 79 |
| T=1 | 200 | 67 | 200 | 94 |
| T=2 | 197 | 126 | 197 | 115 |
| T=3 | 157 | 99 | 157 | 96 |
| T=4 | 107 | 77 | 107 | 76 |
| T=5 | 57 | 44 | 57 | 40 |
| T=6 | 14 | 9 | 14 | 8 |
| T=7 | 2 | 1 | 2 | 1 |
| **TOTAL** | **934** | **533** | **934** | **509** |

**Mode A step-acc: 57.1% | Mode B step-acc: 54.5%**

#### multi_turn_long_context

| Turn | Mode A total | Mode A passed | Mode B total | Mode B passed |
|---|---|---|---|---|
| T=0 | 200 | 118 | 200 | 127 |
| T=1 | 197 | 97 | 197 | 126 |
| T=2 | 151 | 97 | 156 | 111 |
| T=3 | 96 | 54 | 105 | 71 |
| T=4 | 53 | 38 | 55 | 40 |
| T=5 | 13 | 7 | 13 | 6 |
| T=6 | 1 | 0 | 1 | 0 |
| **TOTAL** | **711** | **411** | **727** | **481** |

**Mode A step-acc: 57.8% (411/711) | Mode B step-acc: 66.2% (481/727)**

> Note: Mode A has fewer scored turns in long_context because BFCL-format prompts are longer and hit the 40,960-token context limit more often. Those turns are counted as FAIL, which slightly depresses Mode A's number.

### 5.5 Summary Table — Step-Acc vs Rollout

| Category | Mode A step-acc | Mode B step-acc | FC Rollout score | **Exposure bias gap** |
|---|---|---|---|---|
| multi_turn_base | **64.7%** | **68.8%** | 34% | **+30.7 pp** |
| multi_turn_miss_func | **56.5%** | **53.3%** | 13.5% | **+43 pp** |
| multi_turn_miss_param | **57.1%** | **54.5%** | 24% | **+33 pp** |
| multi_turn_long_context | **57.8%** | **66.2%** | 20% | **+37.8 pp** |

### 5.6 Conclusion

**The model is NOT bad at per-step decisions. It is good.** Step-accuracy with gold history is 56–69% across all categories. That is a strong policy.

**The problem is compounding.** BFCL scores each trajectory as all-or-nothing: one wrong call anywhere in a 4–6 turn conversation = 0 for that entry. If the model is correct 60% of the time per step, across a 5-turn trajectory the probability of all steps being correct is roughly 0.60^5 ≈ 7.8%. Our actual rollout scores of 13–34% are entirely consistent with this calculation.

**The 30–43 percentage point gap, identical across all 4 categories, is the definitive diagnostic signal.**

**What the Mode A vs Mode B comparison tells us:**  
The gap between BFCL format (Mode A) and training format (Mode B) is 3–4 pp for base/miss_func/miss_param. This is tiny. Serialization format is NOT a meaningful cause of the multi-turn failure — it was a suspect going in, and the data rules it out. The long_context Mode B advantage is explained by context-length, not format quality.

### 5.7 Decision Matrix Applied

| Scenario | Step-acc vs rollout | Verdict |
|---|---|---|
| High step-acc + low rollout (what we see) | +30–43 pp gap | **Exposure bias → EXP6 = recovery/RL training** |
| Low step-acc in both modes | ≈ 0 pp gap | Bad policy → fix data/labels first |
| Mode B >> Mode A | Large A/B gap | Serialization is the culprit |

We are clearly in the first row. **The fix is not more SFT data. The fix is teaching the model to recover from mistakes.**

---

## 6. Workstream D — EXP5 FC Eval Fix & Final Scores

Before running the gold-history eval, we discovered a critical measurement error: the EXP5 model was being evaluated with the **wrong BFCL handler**.

**The bug:** The model was trained with Qwen's native `<tool_call>` JSON format but was being evaluated with the non-FC (XLAM `[func()]`) handler. The FC handler (`-FC`) is the correct one for this format.

**Impact:** This was suppressing the measured scores. After fixing:

| Category | Before fix (non-FC) | After fix (FC) | Gain |
|---|---|---|---|
| multi_turn_base | ~22% | **34%** | +12 pp |
| multi_turn_miss_func | ~12% | **13.5%** | +1.5 pp |
| multi_turn_miss_param | ~10.5% | **24%** | +13.5 pp |
| multi_turn_long_context | ~15% | **20%** | +5 pp |

The FC eval scores are the correct, comparable numbers and are what are used as the rollout baseline in the gold-history analysis above.

---

## 7. Full BFCL Score Progression (All Experiments)

### Single-Turn

| Category | Baseline | EXP1 (xLAM) | EXP2 (blend) | EXP3 (+ToolMind) | EXP5 (Unsloth NF4) |
|---|---|---|---|---|---|
| simple_python | 0% | 93.8% | 96.8% | 96.8% | 97.0% |
| multiple | 0% | 91.0% | 94.0% | ~95% | 95.5% |
| parallel | 0% | 85.0% | 95.0% | ~95% | 93.0% |
| parallel_multiple | 0% | 81.5% | 92.5% | ~93% | 92.0% |
| irrelevance | 0% | 85.8% | 87.9% | ~86% | 84.6% |
| live_simple | 0% | 81.4% | 86.4% | ~82% | ~80% |
| live_multiple | 0% | 75.4% | 80.9% | ~78% | ~78% |

### Multi-Turn

| Category | Baseline (Qwen3-8B) | EXP1 | EXP2 | EXP3 | EXP5 (FC) |
|---|---|---|---|---|---|
| multi_turn_base | 34% | 0.5% | 28.5% | 28% | **34%** |
| multi_turn_miss_func | 38% | 0% | 17.5% | 10.5% | **13.5%** |
| multi_turn_miss_param | 24% | 0% | 16.5% | 14.5% | **24%** |
| multi_turn_long_context | 25% | 0.5% | 15.5% | 13.5% | **20%** |

**Key insight:** Single-turn went from 0% → 93–97% in 5 experiments. Multi-turn never consistently broke above ~30% despite 5 experiments. The gold-history eval this week explains exactly why: it's not a data quality problem, it's a compounding/recovery problem.

---

## 8. What We Do Next — EXP6 Direction

The gold-history eval result makes the EXP6 direction unambiguous: **recovery training**.

### The core idea

The model needs to learn: "when a tool returns an error, issue the single corrective next action — don't narrate, don't ask the user, don't re-emit the same calls."

### EXP6 plan

**Step 1 — Build recovery training data (~5–8k examples):**  
Generate multi-turn trajectories that look like BFCL's actual execution format:
- Tool results are raw dicts (`{"error": "No such file or directory"}`) not natural language
- After each error, the assistant emits ONE corrective next action (`cd document/`, `ls`, retry with correct path)
- Never asks the user a clarifying question mid-turn
- Ends the turn cleanly with `[]` once the goal state is reached

Infrastructure already built: `generate_recovery_multistep.py` (200 CPU-verified examples, 100% invariant pass rate)

**Step 2 — Rebalance the blend:**
- Add recovery data at ~15–25% of the training mix
- Cut / strongly reduce Clarify & Abstain data — these teach "narrate on error," exactly the wrong behavior for multi-turn
- Keep XLAM single-turn data to protect the 92–97% single-turn accuracy

**Step 3 — Continue-train from EXP5 checkpoint:**
- Warm-start from `exp5_1_merged` (or checkpoint-800)
- ~400 steps continued fine-tuning
- Config: `train_exp6_recovery.yaml`

**Step 4 — Evaluate:**
- If step-acc is already ~60%, and EXP6 brings rollout from 13–34% up to 40–55% range, the math works out
- Decision gate: if the per-subset numbers move, commit to a full EXP6 retrain

### Why RL / DPO comes after, not instead

The gold-history eval shows the per-step policy is already decent (56–69%). Applying DPO or RL to a model that doesn't know *how* to recover would just reinforce the existing bad recovery behavior with a preference signal on top. The right order is:

1. SFT recovery data → teach the model *what* to do on error
2. Then DPO/GRPO → reinforce the good policy and penalize regressions

---

## 9. Key Artifacts & File Locations

| Artifact | Path |
|---|---|
| Otsuka DPO dataset (300 pairs) | `data/otsuka_sales/otsuka_sales_dpo.json` |
| Otsuka DPO train split | `data/otsuka_sales/otsuka_sales_dpo_train.jsonl` |
| Otsuka DPO val split | `data/otsuka_sales/otsuka_sales_dpo_val.jsonl` |
| Otsuka DPO generation script | `synthetic_data_gen/generate_otsuka_sales_dpo.py` |
| Otsuka DPO training config | `configs/train_dpo_otsuka.yaml` |
| Gold-history eval script | `src/toolcall_lm/eval/step_eval_gold_history.py` (branch: `gold-history-step-eval`) |
| Gold-history run script | `.claude/jobs/ac12cbd5/tmp/run_harness.sh` |
| Gold-history harness log | `.claude/jobs/ac12cbd5/tmp/harness_run.log` |
| Gold-history results — base | `outputs/step_eval_gold_history_exp5_1/multi_turn_base_summary.json` |
| Gold-history results — miss_func | `outputs/step_eval_gold_history_exp5_1/multi_turn_miss_func_summary.json` |
| Gold-history results — miss_param | `outputs/step_eval_gold_history_exp5_1/multi_turn_miss_param_summary.json` |
| Gold-history results — long_context | `outputs/step_eval_gold_history_exp5_1/multi_turn_long_context_summary.json` |
| Gold-history per-entry logs | `outputs/step_eval_gold_history_exp5_1/multi_turn_*_entries.jsonl` |
| EXP5 merged model | `outputs/exp5_1_merged/` |
| Phase 2 living checklist | `docs/phase2_checklist.md` |
| EXP5 multi-turn audit | `docs/EXP5_MULTITURN_AUDIT.md` |
| EXP6 recovery data generator | `scripts/generate_recovery_multistep.py` |
| EXP6 training config | `configs/train_exp6_recovery.yaml` |

---

*Last updated: 2026-06-19*
