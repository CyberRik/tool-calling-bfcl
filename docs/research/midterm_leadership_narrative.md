# ToolCallLM — Mid-Term Review: Leadership Narrative Blueprint

**Audience:** Otsuka managers, Givery engineers, mixed technical backgrounds — most new to tool-calling research.
**Source of truth:** `docs/research/midterm_narrative_audit.md`.
**Purpose:** the communication plan (messages, arc, emphasis, tone) — not the slides.

> **Plain-language anchor (use this framing throughout):** We are teaching a small AI model to *do things*, not just talk about them — to take a plain-English request and correctly operate software tools and APIs (look something up, file a request, automate a step). "Tool-calling" = that skill. Everything else is detail.

---

## Part A — The 6 Core Messages (what the room should remember)

If the audience forgets the slides but remembers six sentences, make them these. Ordered by priority.

**1. We built an AI that reliably turns plain English into correct software actions — and for single requests, it's already near the best in its size class.**
*Why it lands:* concrete, positive, demoable. This is the headline and the trust anchor.

**2. The hard part isn't making one correct action — it's holding a back-and-forth conversation that takes several steps.** That's the real frontier of this field, not just our project.
*Why it lands:* reframes the gap as the *industry's* hard problem, not a shortfall of ours.

**3. We discovered a clear trade-off: as the model got better at single actions, it got weaker at multi-step conversations — and we learned to predict this from the training data itself.**
*Why it lands:* turns a complication into a *discovery* and a capability (prediction), which is what research is supposed to produce.

**4. We found the specific missing ingredient.** The model learned to "keep going until it finishes a task," but rarely to "recognize when no tool fits and pause to ask or decline." That one behavior explains most of the remaining gap.
*Why it lands:* converts a vague weakness into a precise, fixable cause — managers hear "addressable," engineers hear "actionable."

**5. That insight changed our direction — from "add more data and hope" to "diagnose exactly what's missing, then generate data for it."** We've built that pipeline; it produces high-quality, correctly-formatted examples with a 93% acceptance rate.
*Why it lands:* shows a deliberate, evidence-driven pivot and a working method, not trial-and-error.

**6. We also made our results trustworthy and our training reliable** — we fixed how performance is measured (removing false failures), added automatic recovery for multi-day training, and resolved a hardware-speed question with a clear, evidence-backed decision.
*Why it lands:* demonstrates engineering maturity and that the numbers can be believed.

*(Optional 7th, only if the room is technical and time allows):* **A standard shortcut metric (training "loss") was actively misleading here**, so we changed how we judge success — a methodology lesson that protects future work.

---

## Part B — The Story Arc

A five-beat arc. Each beat is one idea, told as a turn in a story, not a status update.

**Beat 1 — The goal, in human terms (the "why care").**
AI that *acts*, not just chats. Frame the value: an assistant that can actually complete a task is worth far more than one that only describes how. We measure this on a public industry test so our progress is objective.

**Beat 2 — The early win (the "we can do this").**
The model started out understanding tools but "speaking" them in the wrong format — so it scored near zero. A short round of training fixed that completely: single-action accuracy jumped to ~86–96%, near the best for a model this size. *Show the demo here* — plain English in, correct actions out, including several at once.

**Beat 3 — The honest twist (the "but here's what we learned").**
As we made single actions excellent, multi-step conversations got weaker. Rather than hide this, we studied it — and learned something genuinely useful: the model's conversational skills move up or down in a *predictable* way based on what's in the training data. In one case we predicted a specific drop before training, and it happened exactly as forecast.

**Beat 4 — The root cause and the pivot (the "so we changed how we work").**
We traced the gap to one missing behavior: knowing when *not* to act — pausing to ask for a missing detail, or declining when no tool fits. Our richest training data teaches "always finish with a tool," which is usually good but crowds out that complementary skill. So we changed strategy: diagnose the precise gap, then generate targeted examples that teach the missing behavior. We've built that generator and it works reliably.

**Beat 5 — Where we are, where we're going (the "what's next").**
Single actions: strong. Multi-step: the active frontier, now well understood and being targeted directly. The next training run (**EXP4**) starts fresh from the original model and uses a *behavior-balanced* mix of data — including the new purpose-built examples for asking, declining, and stopping — rather than building further on the previous model, which had over-learned "always use a tool." Then a refinement step. Close on the line: *"Single-step is solved; multi-step is the frontier — and we now know precisely how to attack it."*

> Plain-language note for the room: "starting fresh from base" = it's cheaper to avoid teaching a habit than to un-teach it later. The previous model learned to always reach for a tool; the next one is trained from the start on a balanced diet that also teaches restraint.

---

## Part C — Highlight vs. Backup

### Highlight on main slides (the spine)
- **Single-turn result** — the ~96% number, framed as "near best-in-class for this size." The strongest, most legible win.
- **The live demo / recording** — open with it; it makes everything concrete.
- **The trade-off discovery** — single-step up, multi-step down, *and predictable from data*.
- **The specific cause** — "knows how to act, learning when not to." Name it in plain terms (don't lead with the benchmark category name).
- **The pivot to targeted data + the generator's reliability** (93% yield) — the methodology highlight.
- **One credibility slide** — measurement fixed + reliability + the hardware-speed decision, one line each.

### Move to backup (bring out only if asked)
- **Per-category benchmark tables** — detail that dilutes the message; have them ready for engineers.
- **The hardware-speed (FP8) root cause** — a strong engineering story, but a tangent for managers; one sentence on main, full detail in backup.
- **Measurement-handler/format history** — important for credibility *if challenged*, confusing if volunteered.
- **The training-stack migration (Unsloth) and refinement (DPO/DoRA) plans** — these are *planned and not yet evaluated*; present as roadmap, never as results.
- **TauBench (the agent test)** — mention only if asked; its current runs had measurement issues, so it is **not** a number to quote as a conclusion. If raised, say: "an earlier agent-level test; we're re-running it cleanly before drawing conclusions."
- **One number to handle with care:** the "live relevance" dip is partly a measurement-sensitivity effect, not confirmed capability loss. Don't feature it; if asked, describe it as under verification.

---

## Part D — Tone & Technical Depth

**Tone:**
- **Confident but honest.** Lead with the win; present the gap as a *discovery we understand*, not a problem we're hiding. Honesty here reads as credibility, not weakness.
- **Neutral research language.** Say "reduced," "trade-off," "did not transfer," "sensitivity." Avoid "catastrophic," "collapse," "failure," "broken."
- **Discovery-framed, not task-framed.** Every section answers "what did we learn / decide," not "what did we do."
- **Industry-contextualized.** Repeatedly remind the room that multi-step agentic capability is hard *for everyone* — this protects the narrative and is true.

**Technical depth — the rule:** include a technical detail **only if it changes a conclusion.** Three earn their place; the rest go to backup.

| Include on main (changes a conclusion) | Keep in backup (detail only) |
|---|---|
| Data composition predicts capability → justifies the pivot | Benchmark category names and per-category deltas |
| The missing "when not to act" behavior → names the fix | Model/LoRA hyperparameters, sequence lengths |
| FP8 isn't supported on our GPU yet → justifies BF16 (1 line) | FP8 root-cause mechanism, Transformer-Engine internals |
| (technical room only) "loss" misled us → we changed our success metric | Masking/collator bug specifics, handler/format mechanics |

**Define every term on first use, in one clause:**
- *BFCL* → "a public industry test for tool-calling accuracy."
- *Single-turn vs multi-turn* → "single action vs. a multi-step back-and-forth."
- *ToolACE / ToolMind* → "two training datasets — one for conversations, one for complex multi-step tasks." (Don't name them unless showing the data mix.)
- *FP8 / Unsloth* → "a faster training mode" / "a more efficient training toolkit." (Backup only.)

**Pacing:** spend the most time on Beats 2–4 (win → twist → pivot). Beats 1 and 5 are short bookends. The demo carries Beat 2 — let it breathe.

**Anticipate three questions, answer in one line each:**
- *"Did fine-tuning make the model worse?"* → "No — single actions improved; one multi-step skill needs more of a specific kind of data, which we're now generating."
- *"How do you know your numbers are real?"* → "We fixed a measurement issue that previously caused false failures, and we only report verified results."
- *"When will multi-step be solved?"* → "Next phase tests our targeted data; we'll report measured movement on the specific gaps."

---

### One-paragraph version (if you have 60 seconds with an executive)

> We're teaching a small, deployable AI to carry out tasks by operating software tools, and for single requests it's already near the best in its size class — we can show it live. The research frontier is multi-step conversations, where we found a clear, useful pattern: the model's conversational skill is predictable from its training data, and the main thing it's missing is knowing when *not* to act — when to pause and ask, or decline. That discovery changed our approach: instead of adding generic data, we now diagnose the exact gap and generate targeted examples to fill it, with a reliable pipeline already built. Single-step is solved; multi-step is the frontier, and we now know precisely how to attack it.
