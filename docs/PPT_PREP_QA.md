# ToolCallLM — Presentation Prep Q&A

> A self-test study guide for the whole project, from first principles (SFT, PEFT,
> quantization, DPO) up to *how we actually implemented each thing here*. Each section:
> read the **Q**, try to answer out loud, then check against the **A**. ⭐ = likely to be asked.
> "Curveballs" at the end are the deep / gotcha questions.
>
> Numbers are from the real exp3 run (`outputs/bfcl_metrics_toolmind_exp3_full/summary.json`)
> and the HANDOFF doc. Keep them straight — being precise on these is what sounds expert.

---

## 0. The 60-second elevator pitch (memorize this)

> We fine-tune **Qwen3-8B** to be an expert **tool/function caller**, targeting the **Berkeley
> Function Calling Leaderboard (BFCL) v4**. The base model scores **0% on single-turn** tool calling —
> not because it's dumb, but because it emits free-text instead of the strict structured call format.
> SFT teaches it the *format*. The core research tension: **single-turn SFT causes catastrophic
> forgetting of multi-turn ability** (32% → 0.25%). We fix that by **blending datasets** (xLAM for
> format, ToolACE + ToolMind for multi-turn continuity), then plan **DPO** to kill specific residual
> failure modes. Our best model does **92–96% single-turn** but multi-turn is still the frontier
> (**~10–28%**). All on a single **NVIDIA GB10 (Blackwell, 128GB unified memory)**.

---

## 1. Problem framing & big picture

**Q1.1 ⭐ What problem are you solving, in one sentence?**
A: Teaching an 8B LLM to call external tools/APIs with syntactically and semantically perfect
structured calls — the skill that turns a chatbot into an agent.

**Q1.2 ⭐ Why does the base Qwen3-8B score 0% on single-turn BFCL? Is it a capability or a format
problem?**
A: **Format**, not capability. Qwen3-8B defaults to free-text "thinking-mode" prose; BFCL needs a
strict tool-call format. The knowledge of *which* tool to call is largely there; it just doesn't
*speak the dialect*. ~800 steps of SFT fixed the format. (This is "Lesson 1" of the project.)

**Q1.3 ⭐ What is the central research challenge?**
A: **Catastrophic forgetting.** Training only on single-turn data (xLAM) pushed single-turn from 0→86%
but collapsed multi-turn from 32%→0.25%. Single-turn-format and multi-turn-continuity behaviors live
in overlapping representational space, so optimizing one erases the other. The whole data/recipe
strategy is built to hold both at once.

**Q1.4 Why tool-calling specifically — why does it matter?**
A: Tool use is the substrate for agents (RAG, function APIs, multi-step workflows). A small model that
calls tools reliably is cheaper to deploy than a frontier model and is the bottleneck capability for
agentic products.

**Q1.5 What's the target / North Star?**
A: Single-turn avg >90%, multi-turn avg >30%, live-simple >85%, irrelevance >90%. We hit single-turn
and irrelevance is close; multi-turn is the open gap.

---

## 2. First principles — training methods

**Q2.1 ⭐ What is SFT (Supervised Fine-Tuning)? What's the loss?**
A: Standard next-token cross-entropy on curated (prompt → ideal response) pairs. The model is trained
to maximize the likelihood of the *reference* completion token-by-token. It only ever says "make the
right tokens more likely" — it can't say "make this specific wrong answer less likely" (that's DPO's
job).

**Q2.2 ⭐ What is PEFT and why use it instead of full fine-tuning?**
A: Parameter-Efficient Fine-Tuning. Instead of updating all 8B weights (huge VRAM for weights +
optimizer states + gradients), you freeze the base and train a tiny number of extra params. Cheaper
memory, faster, smaller checkpoints (adapters are ~tens of MB), and less prone to catastrophic
forgetting than full FT.

**Q2.3 ⭐ Explain LoRA from first principles. What's the math?**
A: LoRA freezes weight `W` and learns a **low-rank update**: `W_new = W + (B·A)·(α/r)`, where
`A ∈ ℝ^(r×d_in)`, `B ∈ ℝ^(d_out×r)`, rank `r ≪ d`. `B` is init to zero so the adapter starts as a
no-op (training begins exactly at the base model). Only `A` and `B` are trained. `α/r` is a fixed
scaling. Insight: fine-tuning updates are *low intrinsic rank*, so a rank-16 update captures most of
the benefit at a fraction of the parameters.

**Q2.4 ⭐ What's `r` and `alpha`? What did you use and why?**
A: `r` = rank (capacity of the update); `alpha` = scaling numerator (effective update magnitude ≈
`alpha/r`). We use **r=16, alpha=32** (so a 2× scale) with dropout 0.05, bias none. Standard "full
LoRA" config for Qwen3.

**Q2.5 ⭐ Which modules do you adapt? Why all of them?**
A: All seven projections: attention `q/k/v/o_proj` **and** MLP `gate/up/down_proj`. Adapting the MLP
matters because that's where a lot of "new pattern" learning lives; dropping them saves VRAM but
reduces what the model can learn. (We have 128GB, so we keep them all.)

**Q2.6 What is DoRA and how does it differ from LoRA?**
A: Weight-Decomposed LoRA. It splits the weight update into **magnitude** and **direction**
components and only LoRA-adapts the direction, learning the magnitude separately. Often better quality
at the same rank. We have a `train_dora_bf16.yaml` variant (`use_dora: true`) and explored it.

**Q2.7 What is QLoRA / quantized training?**
A: Load the frozen base in 4-bit (NF4) to slash weight memory, train LoRA adapters in higher precision
on top, using double-quantization + paged optimizers. We have configs for it but didn't need it —
128GB unified memory means an 8B model never OOMs in bf16, so we train in **bf16** for quality.

**Q2.8 ⭐ What is DPO and why do you need it on top of SFT?**
A: Direct Preference Optimization. SFT can only push toward correct tokens; it can't *push away* from
specific plausible-but-wrong calls. DPO trains on **(prompt, chosen, rejected)** triples and directly
increases the margin between chosen and rejected relative to a **frozen reference** model. It's the
right tool for *contrastive* failures: hallucinated args, missing required args, wrong-tool.

**Q2.9 ⭐ Write/explain the DPO loss.**
A: `L = −log σ( β·[logπ_θ(y_w|x) − logπ_ref(y_w|x)] − β·[logπ_θ(y_l|x) − logπ_ref(y_l|x)] )`.
It's a logistic loss on the difference of the policy-vs-reference log-prob margins for chosen (`y_w`)
vs rejected (`y_l`). `β` is the KL leash: high β = stay close to the SFT reference (safe), low β =
move more aggressively. We use **β=0.1**.

**Q2.10 ⭐ Why does DPO loss start at exactly ln(2) ≈ 0.6931? (great "do you understand it" check)**
A: At step 0 the policy *is* the reference (LoRA inits to a no-op), so both margins are 0, the logit
inside σ is 0, σ(0)=0.5, and `−log(0.5)=ln 2`. Seeing 0.6931 at step 0 confirms the wiring is correct.

**Q2.11 What's the "implicit reference" trick in your DPO?**
A: DPO normally needs two model copies (policy + frozen reference) ≈ 32GB for 8B. We pass
`ref_model=None` + a `peft_config`; TRL then computes reference log-probs by **temporarily disabling
the LoRA adapter** — same base weights serve as both policy (adapter on) and reference (adapter off).
One 16GB model in memory instead of two.

**Q2.12 What is GRPO and why is it on the roadmap?**
A: Group Relative Policy Optimization — an RL method that rewards *actual rollout success* (did the
trajectory complete the task) rather than a contrastive prose preference. Better matched to
"narrate-instead-of-act" and stateful multi-turn, because the reward is the real objective, not a
proxy. Planned as a spike *after* DPO to compare SFT-only vs SFT→DPO vs SFT→GRPO.

**Q2.13 SFT vs DPO vs RLHF/GRPO — one-line each.**
A: SFT = imitate good answers. DPO = prefer good over bad answers (offline, contrastive, no reward
model). RLHF/PPO = optimize a learned reward model online. GRPO = optimize a *task-success* reward via
grouped rollouts, no critic.

---

## 3. Data — sources, blending, processing

**Q3.1 ⭐ What are your three data sources and what does each teach?**
A:
- **xLAM-60k** (Salesforce) — single-turn, clean strict JSON. Teaches the **format**.
- **ToolACE** (~120k) — multi-turn trajectories with tool results re-injected. Teaches
  **`tool_result → continuation`** (restores multi-turn).
- **ToolMind** (10k selected) — graph-structured dependency chains (call A, feed output to B).
  Teaches **dependency reasoning**; the hardest, longest data (up to ~10k tokens).

**Q3.2 ⭐ Why blend instead of training sequentially?**
A: Sequential training = catastrophic forgetting (the xLAM-only result proves it). Blending makes
every batch a mix across sources/lengths, so single-turn and multi-turn signal arrive interleaved and
co-exist. Empirically the only thing that holds both capabilities.

**Q3.3 ⭐ What is TUS and how do you filter ToolACE?**
A: **Trajectory Utility Score** — scores each ToolACE trajectory on structural depth (turns with
result re-injection), error-recovery patterns (tool→error→retry), and domain novelty vs xLAM. We keep
`min-tus ≥ 0.30` — not all 120k examples are equally valuable, so we filter to the high-signal ones.

**Q3.4 ⭐ What is response-only / assistant-only masking and why is it critical?**
A: We compute loss **only on assistant output tokens**. System prompts, user queries, and tool schemas
are masked to `-100` (ignored by cross-entropy). We don't want to teach the model to generate user
turns or schemas — only its own replies/tool calls. Implemented via `{% generation %}`/`{% endgeneration %}`
markers in the Qwen3 training chat template, which produce an assistant-token mask
(`return_assistant_tokens_mask=True`); we then set `labels[~mask] = -100`.

**Q3.5 ⭐ What trains (contributes to loss) vs what's masked?**
A: **Trained:** `<think>` blocks, plain-text assistant replies, the tool-call JSON, and the `<|im_end|>`
turn terminator. **Masked:** system content, user content, tool schema blocks, tool-result messages.

**Q3.6 ⭐ Why `DataCollatorForSeq2Seq` and not `DataCollatorWithPadding`? (Hall of Shame Bug #1)**
A: `DataCollatorWithPadding` pads the `labels` with `pad_token_id`, silently overwriting our `-100`
masks → the model computes loss against padding and learns noise. `DataCollatorForSeq2Seq` respects
pre-built labels and pads them with `-100`. This bug meant *nothing learned* until fixed — it underpins
every later experiment.

**Q3.7 ⭐ What is `group_by_length` and why is it set to FALSE here? (favorite deep question)**
A: `group_by_length=True` batches similar-length examples to cut padding waste. But our blend is
length-heterogeneous (xLAM ~200–800 tok, ToolACE ~1–4k, ToolMind ~4–10k). Grouping would make early
batches all-xLAM and late batches all-ToolMind → **intra-epoch domain shift** = the same catastrophic
forgetting *within one epoch*. So `group_by_length=False`: every batch is a random length/source mix.
Tradeoff is more padding, which the 128GB box absorbs (with `pad_to_multiple_of=8`).

**Q3.8 What is schema dropout (15%)?**
A: With p=0.15 we strip the `description` fields of **non-required** params before tokenizing. Forces
the model to learn the *structure* (names/types/required) instead of pattern-matching descriptions to
arguments. Never touches loss masking — only removes dict values from the `tools` array.

**Q3.9 What is schema jitter (50%)?**
A: With p=0.5 we render tool schemas as a **Python function signature** instead of JSON Schema. Prevents
overfitting to one schema representation; makes the model robust to however a production user describes
their tools.

**Q3.10 ⭐ What's the unified training row format? Why is `arguments` a string?**
A: Each row = `{tools: [...], messages: [...]}` in OpenAI-style; assistant tool calls have
`function.arguments` as a **JSON-encoded string**, not a dict — that's exactly what the Qwen3 chat
template expects, and `schema.py` (Pydantic) validates it on every row.

**Q3.11 Why drop overlong examples instead of truncating? (Bug #2)**
A: Truncating `input_ids[:max_len]` can slice mid-JSON, turning a corrupted tool call into a positive
training target. `drop_overlong=True` drops examples > `max_seq_length` entirely. That's why some long
ToolMind trajectories are excluded — better dropped than corrupted.

**Q3.12 How do you prevent test-set contamination?**
A: A **contamination-aware split** of ToolACE against the BFCL data dir before training, so BFCL test
examples can't leak into train (90/5/5 split, fixed seed).

---

## 4. Model & architecture

**Q4.1 What's the base model and key dims?**
A: `Qwen/Qwen3-8B`: 36 layers, hidden 4096, 32 attention heads, 8 KV heads (GQA), head_dim 128,
vocab ~151.7k, RoPE θ=1e6, max positions 40960. bf16.

**Q4.2 What's GQA (grouped-query attention) and why does Qwen3 use it?**
A: 32 query heads share 8 KV heads (4:1). Shrinks the KV cache ~4× → cheaper long-context inference
with minimal quality loss.

**Q4.3 ⭐ What's the FlashAttention-4 monkeypatch and why did you need it?**
A: The GB10 is Blackwell `sm_121`; stock FlashAttention-2 wasn't built for it, and Transformers
doesn't know `flash_attention_4` as an impl name. SDPA's math fallback materializes the full L×L score
matrix (≈94× slower, 31× more memory at 4k). We monkeypatch **three registries** so HF routes attention
through the FA4 CuTe kernel: (1) the attention dispatch fn, (2) the mask handler (reuse FA2's), (3) a
bypass of `lazy_import_flash_attention` so model init doesn't raise. Must be applied **before**
`from_pretrained`.

**Q4.4 What's the "varlen" path in FA4?**
A: The FA4 kernel won't take padded tensors. When a batch has padding we **unpad**: flatten, select
only real tokens via the mask, build `cu_seqlens` (cumulative lengths) + `max_seqlen`, call
`flash_attn_varlen_func`, then scatter the output back into a zero buffer. Saves wasted compute on
padding — important for heavily-padded ToolMind batches.

**Q4.5 ⭐ What's the pad-token / vocab story? (Bug #5)**
A: Originally we added a dedicated `<|ft_pad|>` pad token → vocab grew by 1 → embedding-matrix size
mismatch → needed `resize_token_embeddings` + putting `embed_tokens`/`lm_head` in `modules_to_save`
(~12GB VRAM, trainable embeddings). Worse, aliasing pad=EOS masked the `<|im_end|>` terminator out of
the loss so the model never learned to stop. **Fix:** reuse the existing `<|endoftext|>` (ID 151643) as
pad — no resize, embeddings stay frozen, terminator still trained, ~12GB saved.

**Q4.6 Why bf16 and not fp16?**
A: Blackwell prefers bf16; wider dynamic range avoids fp16 overflow/underflow in attention/softmax. The
FA4 CuTe kernel itself *requires* bf16 (we cast defensively before each kernel call because PEFT/grad
checkpointing can upcast to fp32).

---

## 5. Training pipeline & config system

**Q5.1 ⭐ Walk through the end-to-end pipeline.**
A: Download xLAM + ToolACE → TUS-filter & contamination-split ToolACE → preprocess to unified format →
build Phase-1 blend (xLAM + ToolACE) → **Exp2** SFT → merge → add ToolMind 10k → **Exp3** continue-train
from the merged Exp2 → merge → BFCL/TauBench eval → (planned) build DPO pairs → **DPO** → re-eval.

**Q5.2 ⭐ Exp1 vs Exp2 vs Exp3 vs Exp4 vs Exp5 — what's each?**
A:
- **Exp1:** xLAM-only SFT. Single-turn 85.95%, multi-turn 0.25% (the forgetting result).
- **Exp2:** Blended xLAM + ToolACE (continuity hypothesis).
- **Exp3:** Continue from Exp2 merged + ToolMind 10k. **Our current best** (the model in the demo).
- **Exp4:** FP8 / MXFP8 *training* trial (perf experiment; MXFP8 stalled at step 1 on Blackwell).
- **Exp5:** Continue-train on the **failure-targeted synthetic** blend (clarify/stop_loop/abstain).
  The immediate next model.

**Q5.3 ⭐ Key Exp3 hyperparameters and the reasoning?**
A: `max_seq_length=8192` (long ToolMind), **lr=5e-5** (low, because we continue from a trained
checkpoint — high lr would overwrite learned behavior = forgetting), warmup 0.05, per-device batch 1 ×
**grad-accum 32** (effective batch 32), gradient checkpointing on, `adamw_torch_fused`,
`torch_compile=false`, `attn_implementation=flash_attention_4`, schema_dropout 0.15.

**Q5.4 Why `torch_compile=false`?**
A: `torch.compile` can't trace our FA4 custom op (TorchDynamo doesn't know the CuTe kernel). The fused
AdamW already gives most of the speedup without the tracing risk.

**Q5.5 What's the config inheritance system?**
A: Every YAML `extends:` a parent and deep-merges: scalars replaced by child, **lists replaced
entirely** (not appended). Tree: `base → train_common → train_lora_bf16 → train_blended_exp2 →
train_toolmind`, with `train_dpo` branching off. Keeps configs small and auditable.

**Q5.6 What's the training reliability stack?**
A: tmux for session persistence; **auto-resume** (validates `trainer_state.json`/`adapter_config.json`/
weights, falls back through corrupt checkpoints); a **watchdog** daemon (stall/NaN detection, graceful
then `os._exit`); a decoupled **Telegram status bot** reading `runtime/status.json` (`/status /health`).

**Q5.7 ⭐ PEFT overlay vs hard merge — when do you use each?**
A: **Overlay** = base + adapter at runtime (fast to load, swap adapters, but vLLM can't serve it).
**Hard merge** = fold `W + (B·A)·α/r` into base weights via `merge_and_unload()`, producing a standard
dense model for vLLM/BFCL/deploy. We merge **on CPU** (unified memory) to avoid GPU OOM during the merge.

---

## 6. Evaluation & results

**Q6.1 ⭐ What is BFCL and what are its categories?**
A: Berkeley Function Calling Leaderboard v4 — the standard tool-calling benchmark, 12 categories.
**Single-turn:** simple, multiple, parallel, parallel_multiple, irrelevance, live_simple,
live_multiple, live_relevance. **Multi-turn:** base, miss_func, miss_param, long_context. `-FC` mode is
the strictest (exact structured calls).

**Q6.2 ⭐ Quote the real Exp3 BFCL numbers.**
A: Single-turn: **simple 96.75%, multiple 95%, parallel 94%, parallel_multiple 92%, irrelevance 87.9%**;
live: **live_simple 77.9%, live_multiple 76.1%, live_relevance 68.75%**. Multi-turn: **base 28%,
miss_param 14.5%, miss_func 10.5%, long_context 13.5%**. **Overall average ≈ 62.9%.** Headline:
"92–96% on core single-turn, multi-turn is the open frontier."

**Q6.3 ⭐ "eval_loss looked great — why didn't you trust it?" (Lesson 3)**
A: Exp1 had eval_loss=0.022 (excellent) but multi-turn=0.25% (catastrophic). Loss only measures
single-turn format compliance; it's blind to multi-turn collapse. So we set
`load_best_model_at_end=false` and never select checkpoints on eval_loss — the real objective is the
BFCL composite, not the loss.

**Q6.4 ⭐ Why must BFCL use `Qwen/Qwen3-8B` and NOT `Qwen3-8B-FC`? (Bug #4)**
A: The `-FC` suffix routes BFCL to the Hermes/OpenAI parser, which expects a different output shape than
our `<tool_call>` format → every prediction fails parsing → ~0% regardless of quality. Use the plain
name so the right parser is selected.

**Q6.5 ⭐ What is TauBench and why did Exp3 score ~0?**
A: TauBench is an *agent-level* benchmark (stateful multi-turn workflows with real API/state changes) —
harder than BFCL's static categories, served via vLLM. Exp3 scored ~0 (1/115 retail). **Root cause is
a tool-call FORMAT mismatch, not a capability gap:** in direct inference the model emits **XLAM
Python-style** calls `[get_weather(city='Tokyo')]`, not the `<tool_call>` JSON that TauBench's hermes
parser expects → it sees zero tool calls. (We confirmed this with a 12-scenario inference showcase —
see `docs/exp3_inference_showcase.md`: the model selects tools, extracts args, does parallel + multi-turn
correctly; it just serializes in XLAM format.)

**Q6.6 ⭐ What does "narrate instead of act" mean (multi-turn diagnosis)?**
A: On BFCL multi-turn (16.6% overall: base 28 / miss_param 14.5 / miss_func 10.5 / long_ctx 13.5), the
dominant failure is the model **describing** what it would do in prose instead of **emitting the call**
(158/800 prose turns; `<think>` leakage only 1/800). BFCL is all-or-nothing per trajectory, so one prose
turn fails the whole trajectory. Single-turn AST is already ~95%, so it's a multi-turn *behavior* gap,
not a knowledge gap.

**Q6.7 What's the failure taxonomy?**
A: A two-level (V1/V2) classifier: `malformed_json`, `partial_json`, `no_tool_call`, `wrong_tool`,
`tool_hallucination`, `argument_drift`, `missing_arguments`, `type_mismatch`, `format_drift`. It tells
us *what kind* of error dominates so we can target data/DPO at it (the diagnose→generate→retrain loop).

**Q6.8 What are the "levers" to lift multi-turn without retraining?**
A: (a) stronger eval **system prompt** ("emit only the call, keep going until done"), (b) **greedy
decoding** (temp 0), (c) confirm the FC handler + tool-call-parser so it isn't scored a spurious 0.
These are cheap and recover the narrate/stop-early portion; genuine state-mismatch failures need data.

---

## 7. DPO stage specifics

**Q7.1 How do you build preference pairs?**
A: Scan SFT data for assistant turns with `tool_calls`; the gold call is `chosen`; generate `rejected`
by **programmatic corruption** — 4 strategies: `drop_required_arg`, `hallucinate_arg`, `swap_tool`,
`corrupt_value`. Yield: ~9,500 train / 500 val pairs from ~50k rows (~40k skipped, no tool call).

**Q7.2 What's the known weakness of the current DPO pairs?**
A: They're arg/tool corruptions the model **already discriminates easily** (large logp margin → low
training headroom). The real failure is *narrate-instead-of-act*, so we need a
**`narrate_instead_of_act`** corruption (rejected = prose, chosen = the call) and to **rebuild pairs
from the exp5 checkpoint** so DPO sharpens the *current* policy's actual mistakes.

**Q7.3 What's the DPO perf blocker?**
A: ~3–6 min/step (594 steps → 20–35h). Likely the dual forward pass over a 151k-vocab on long prompts
(median ~1,740 tok with schemas). Mitigations: subsample ~3k pairs, length-filter > 3k tok, smaller
`max_length`. Validated end-to-end on a smoke run (loss starts at 0.6931); full run not yet done.

**Q7.4 DPO go/no-go criteria?**
A: **Keep** if hallucination/irrelevance/live_relevance improve AND single-turn regresses < 2pp.
**Mode collapse** (format breaks) → raise β→0.3, lower lr→1e-5. **No movement** → revisit corruption mix
or use teacher-generated negatives.

---

## 8. Synthetic data generation

**Q8.1 ⭐ Why generate synthetic data, and how?**
A: To target the **measured** failure modes directly. A **72B teacher** (Qwen2.5-72B-Instruct-AWQ via
vLLM) generates examples using **real tool schemas sampled from our own training data** (no toy APIs).
Three modes: `clarify` (→ INVALID_PARAMETER / hallucinated args), `stop_loop` (→ INFINITE_LOOP),
`abstain` (→ BFCL miss_func). This is the "diagnose → generate → retrain" closed loop.

**Q8.2 ⭐ How did you get the reject rate so low?**
A: **Structured-JSON decoding** (vLLM `StructuredOutputsParams`/xgrammar with a per-example tool-name
enum) makes invalid JSON and "narration on a call turn" *structurally impossible* — this alone took the
dominant `json_parse_failed` class from 30–60% to ~0. Plus a script-controlled spec (domain + 50/30/20
sub-type quota + pre-chosen omitted param), a few-shot exemplar per mode, a behavioral validator, and a
recalibrated judge. Observed clarify yield: **92.7% (3984/4300, 0 parse fails)**.

**Q8.3 Why a separate venv for generation?**
A: The 72B teacher needs vLLM + AWQ (`awq_marlin`) + `ninja` (FlashInfer JIT-compiles the sampler).
Those live in the **parent venv**, not the project venv. Single GB10 → one 72B teacher at a time,
sequential generation.

---

## 9. Hardware & quantization

**Q9.1 ⭐ Describe the hardware and why it shapes the design.**
A: One **NVIDIA GB10 (DGX Spark, Grace-Blackwell, sm_121)**, **128GB unified CPU+GPU memory**, CUDA 13,
PyTorch cu130, ARM64. Unified memory → never OOM for an 8B model (weights ~16GB, +optimizer ~48GB);
enables CPU-side merges and running the 72B teacher. Bleeding-edge sm_121 → had to hand-roll the FA4
patch. cu130 wheels mandatory (don't install cu121/124).

**Q9.2 What was the FP8 training experiment (exp4)?**
A: Test whether FP8 speeds the training loop on Blackwell. Via **Transformer Engine** (TE 2.14.1) +
`accelerate` FP8 backend (no trainer code change). Caveat: PEFT wraps the base `nn.Linear` as
`lora.Linear(base_layer=...)`, so we must confirm FP8 actually converts the **base_layer** (else no
speedup; dims must be /16). **MXFP8 block-scaling stalled at step 1** — likely TE/Blackwell unsuited
without custom kernels; parked.

**Q9.3 Quantization for *serving* vs *training* — keep them separate.**
A: **Training** = FP8/MXFP8 trial (exp4) to speed the loop. **Serving** = compare AWQ/GPTQ/bf16 (and
MXFP8 only if the stall is ever fixed) for tok/s + BFCL accuracy delta. The 72B *teacher* uses AWQ.

**Q9.4 What is AWQ?**
A: Activation-aware Weight Quantization — 4-bit weight quant that protects the salient weight channels
(scaled by activation magnitude), preserving accuracy. We use the `awq_marlin` kernel in vLLM for the
teacher.

---

## 10. Demo

**Q10.1 ⭐ What does the demo show and why is it scoped that way?**
A: A Gradio chat over `merged_toolmind_exp3_final` served by vLLM (`--enable-auto-tool-choice
--tool-call-parser hermes`), 6 tools (weather/currency are **real & keyless** via Open-Meteo /
frankfurter; create_file is real; web_search/email/calendar are stubbed) with network-failure
fallbacks. It renders each 🔧 tool call visibly, handles **parallel** calls (hero shot = 3-city
parallel weather). Scoped to single/parallel (our 92–96% strength) and **recorded** — never live-bet an
8B model in a long agent loop (its weak MT regime). Greedy decoding (temp 0) = deterministic/rehearsable.

**Q10.2 The "wow" for non-technical viewers?**
A: **Base-vs-final side-by-side** (base narrates/hallucinates calls; ours emits clean calls) + the
**diagnose→generate→retrain loop diagram** (frontier-lab rigor) + headline numbers (96% single-turn,
~2,751 distinct tools, ~10k teacher-generated targeted examples).

---

## 11. Curveballs / deep gotchas (the ones that separate "ran a script" from "understands it")

**C1. "Your overall BFCL is 62.9% — isn't that mediocre?"**
→ Reframe: it's dragged down by multi-turn (10–28%), which is the *known frontier* for an 8B model.
Core single-turn is **92–96%**, irrelevance ~88%. The average mixes an essentially-solved regime with
an open research one; cite the *per-category* numbers, not the mean.

**C2. "How do you know the base model isn't just bad at tools, vs bad at the format?"**
→ Base scores 0% single-turn but **32% multi-turn** out of the box — it clearly *can* reason about
tools; ~800 SFT steps recovered single-turn to 86%. So it's format/dialect, not capability. (Lesson 1.)

**C3. "Prove your masking is correct."**
→ The `{% generation %}` markers yield an assistant-token mask; we set non-assistant labels to -100.
Verified by Bug #1's fix (collator must preserve -100) and Bug #5 (pad≠EOS so `<|im_end|>` stays in the
loss). If masking were wrong, the model wouldn't learn to terminate turns / would train on schemas.

**C4. "Why not just train longer / bigger LR to fix multi-turn?"**
→ That's exactly what causes forgetting (Exp1). We deliberately use a **low lr (5e-5)** on a continued
checkpoint and **blend** rather than over-optimize a single objective. Multi-turn needs the right
*data/behavior* signal (continuity, anti-narration), not more gradient on single-turn.

**C5. "Your model passes BFCL but fails TauBench — contradiction?"**
→ No: BFCL (with the correct non-`-FC` parser) accepts our format; TauBench's hermes parser expects
`<tool_call>` JSON while the model emits XLAM `[func(args)]`. It's a **serialization mismatch**. The
showcase proves the underlying decisions (tool choice, args, parallel, multi-turn chaining) are correct.
Fix = a format adapter at the serving boundary, or retrain with `<tool_call>` targets.

**C6. "Why low-rank? Why would a rank-16 update be enough for 8B weights?"**
→ Empirically, fine-tuning deltas have low intrinsic rank — the task ("speak tool-call format") is a
narrow reparameterization, not relearning language. r=16 across all 7 projections captures it; we'd
raise r only if capacity-bound (we're not).

**C7. "What's the single most expensive bug you hit?"**
→ `DataCollatorWithPadding` overwriting -100 labels (Bug #1): hundreds of steps with *no* learning
because the loss signal was padding noise. Everything downstream depended on fixing it. Runner-up: the
`-FC` parser routing 86% real accuracy to a fake 0%.

**C8. "Why not full fine-tuning given 128GB?"**
→ Memory isn't the constraint; **forgetting and reproducibility** are. PEFT localizes the update,
keeps the base intact (cheap adapter swaps, easy ablations), and is less destructive to pretrained
multi-turn behavior. Full FT would worsen the very forgetting we're fighting.

**C9. "How is your synthetic data not just garbage the teacher made up?"**
→ Tools are **real schemas sampled from our training set**, generation is **structured-decoded**
(invalid JSON impossible), each mode has a **behavioral validator** + **judge** pass, and modes map to
**measured** failure categories. 92.7% yield with 0 parse failures.

**C10. "What would you do next with another month?"**
→ exp5 (failure-targeted SFT) → DPO with a `narrate_instead_of_act` strategy rebuilt from exp5 →
GRPO spike (reward real task success) → fix the TauBench format adapter → smaller-model size/accuracy
curve. Through-line: close the multi-turn/agentic gap.

---

## 12. 30-second cheat-sheet (numbers & names to never fumble)

- Base: **Qwen3-8B**, 36L/4096h/32Q-8KV (GQA), vocab ~151.7k, bf16.
- Hardware: **1× GB10 Blackwell, 128GB unified, sm_121, CUDA 13**.
- LoRA: **r=16, α=32, dropout 0.05**, all 7 projections.
- Exp3 lr **5e-5**, seq **8192**, eff-batch **32**, FA4 attn, schema-dropout 0.15.
- Data: **xLAM 60k (format) + ToolACE (TUS≥0.30, multi-turn) + ToolMind 10k (dependency)**.
- Results: single-turn **92–96%**, irrelevance **88%**, multi-turn **10–28%**, overall **62.9%**.
- Forgetting result: xLAM-only = single 85.95% / multi **0.25%**.
- DPO: **β=0.1**, loss starts **0.6931**, implicit ref (adapter-disable), ~9.5k pairs.
- Teacher: **Qwen2.5-72B-AWQ** via vLLM, structured decoding, clarify yield **92.7%**.
- Key bugs: collator -100 overwrite; `-FC` parser=0%; pad=EOS kills terminator; `dict(messages)`.
- Frontier: multi-turn "**narrate instead of act**"; TauBench 0 = **XLAM-vs-`<tool_call>` format**, not capability.
```
