You are building a professional presentation slide deck for a Japanese corporate audience
(internal stakeholder review at Otsuka Shokai / internship supervisors).
The two uploaded documents contain all the content.

---

## DESIGN RULES (follow strictly)

- Font size: minimum 28pt body, 40pt+ for section titles, 60pt+ for headline numbers
- Max 4 bullet points per slide, max 10 words per bullet
- One key idea per slide — do not pack multiple concepts together
- Use a clean, minimal Japanese corporate aesthetic: white or near-white backgrounds,
  one accent color (deep blue or charcoal), generous whitespace
- All large numbers (percentages, time savings, data counts) should be visually prominent —
  big, bold, centered, not buried in a list
- No decorative clip art or stock photos — clean data visualizations and simple diagrams only
- Professional formal language throughout (no casual phrasing)
- English slide text only (the presenter will speak in Japanese)

---

## SLIDE STRUCTURE

Build exactly these slides in this order:

---

### SLIDE 1 — Title

- Title: **"Phase 2 — Week 1 Progress Report"**
- Subtitle: "Internship Week 5 | AI Tool-Calling Model | Team A"
- Date: June 2026

---

### SLIDE 2 — Agenda

Simple numbered list, 5 items:

1. EXP5_1: Training Speed Breakthrough
2. Otsuka Shokai Sales AI — DPO Dataset
3. Scientific Diagnostic: Gold-History Evaluation
4. Results & Key Finding
5. Next Steps — EXP6

---

### SLIDE 3 — Where We Stand (context slide)

- Headline stat (large, positive color): **"Single-Turn Accuracy: 94–97%"**
- Subtext: "Multi-Turn (Agentic): 13–34% — the unsolved problem"
- One sentence: "Phase 2 goal: understand WHY multi-turn fails and build the fix."

---

### SLIDE 4 — EXP5_1: The Training Speed Problem

- Headline (large, centered): **"Previous training runs: 30–35 hours each"**
- One sentence below: "Slow iteration = slow progress. We needed to fix this first."

---

### SLIDE 5 — EXP5_1: What We Changed

4 bullets, each one change + its effect:

- NF4 4-bit quantization → model weights: 16 GB → 4–5 GB
- Flash Attention 2 → O(N) memory at 8192 token context
- group_by_length → 2.12× measured speedup (847s → 399s on same data)
- adamw_8bit optimizer → ~12 GB VRAM saved on optimizer states

*Source: configs/train_exp5_unsloth.yaml — all numbers measured on real hardware*

---

### SLIDE 6 — EXP5_1: Result

- Big number, centered, very large: **"~1 Day"**
- Caption: "Training time — down from 30–35 hours"
- One line below: "No accuracy regression. Same 94–97% single-turn result."

---

### SLIDE 7 — Otsuka Shokai Sales DPO — What & Why

- Title: "Teaching the AI How a Veteran Salesperson Thinks"
- 3 bullets:
  - Interviewed 2 veteran Otsuka Shokai B2B salespeople
  - Extracted 7 core sales principles ("暗黙知" — tacit knowledge)
  - Generated 300 preference pairs: Chosen (veteran logic) vs Rejected (naive AI response)

---

### SLIDE 8 — The 7 Sales Principles

Display as a clean table or grid with 7 rows:

| # | Principle | Situation |
|---|---|---|
| 1 | Silent Client | Follow-up emails going unanswered after a good first meeting |
| 2 | Price Objection | Customer likes the proposal but says the price is too high |
| 3 | Budget Timing | "Let's do it next fiscal year when the budget comes in" |
| 4 | IT Resistance | Decision-maker is positive but internal IT dept is blocking |
| 5 | Discovery First | First meeting with an unknown prospect — how to approach |
| 6 | Competitor | Customer is also talking to a cheaper competitor |
| 7 | Decision Maker | Contact hinted that the real decision-maker is someone else |

---

### SLIDE 9 — DPO Example Preference Pair

Title: "Example: Silent Client Scenario"

**Situation (show in both Japanese and English):**

Japanese: 「先週の初回訪問は好感触でしたが、その後2週間のフォローアップメールに返信がありません。どう対応すべきでしょうか？」

English: "The first visit last week went well, but two follow-up emails over two weeks have gone unanswered. What should you do?"

**Chosen (veteran — show in green):**
"Stop emailing. Call directly. Get a clear read on the deal's status. Decide next move from there."

**Rejected (naive AI — show in red/orange):**
"Wait a few more days. Send a third email with case studies. Don't seem pushy."

*Full Japanese text available in PHASE2_WEEK1_PROGRESS_REPORT.md §4.4 Example 1*

---

### SLIDE 10 — DPO Dataset Summary

- Big number, centered: **"300"**
- Caption: "Preference pairs — Japanese B2B sales domain"
- Stats below:
  - 270 train / 30 val
  - 7 principles | 7 Otsuka solution contexts (ERP, security, M365, CAD, cloud, hardware, WMS)
  - Teacher model: Qwen2.5-72B-AWQ
- Status line: "DPO training infrastructure built and validated. Ready to run."

---

### SLIDE 11 — The Diagnostic Problem (setup for gold-history)

Title: "Why Are Multi-Turn Scores Stuck at 13–34%?"

Two-column layout:

| Hypothesis A: Bad Policy | Hypothesis B: Exposure Bias |
|---|---|
| Model picks wrong action even with perfect context | Model is right per step, but early mistakes cascade |
| Fix: more / better training data | Fix: recovery training |

Bottom line (bold, centered):
**"These require opposite fixes. We had to measure, not guess."**

---

### SLIDE 12 — What Is the Gold-History Evaluation?

Simple 3-step diagram (left to right):

**Step 1** → Feed model perfect gold history up to turn T−1

**Step 2** → Ask model: "What is the correct next action at turn T?"

**Step 3** → Score turn T in isolation. Discard model output. Repeat for every turn.

Caption: "Teacher-forcing: removes error accumulation. Measures per-step policy quality only."

---

### SLIDE 13 — Gold-History Results

Clean table — make the "Gap" column visually prominent (bold, accent color):

| Category | Step-Acc (BFCL format) | Step-Acc (Train format) | FC Rollout | **Gap** |
|---|---|---|---|---|
| multi_turn_base | 64.7% | 68.8% | 34% | **+30.7 pp** |
| multi_turn_miss_func | 56.5% | 53.3% | 13.5% | **+43 pp** |
| multi_turn_miss_param | 57.1% | 54.5% | 24% | **+33 pp** |
| multi_turn_long_context | 57.8% | 66.2% | 20% | **+37.8 pp** |

*Source: outputs/step_eval_gold_history_exp5_1/ — 800 entries, all 4 categories*

---

### SLIDE 14 — The Key Finding (most visually striking slide in the deck)

- Very large centered number: **"+30 to +43 pp"**
- Subtitle: "Step accuracy above rollout — consistent across ALL 4 categories"
- Two lines below (with checkmarks):
  - ✓ "The model knows the right next move when shown correct context"
  - ✓ "The failure is compounding — not policy quality"
- Bottom (bold): **"Verdict: Exposure Bias. Fix = Recovery Training."**

---

### SLIDE 15 — The Math

Title: "Why 60% Per-Step Becomes 8% Per Trajectory"

Show visually (large formula or diagram):

```
P(correct trajectory) = P(correct step)^N

0.60^5 = 7.8%
```

Alongside: actual rollout scores (13.5% miss_func, 34% base)

Caption: "All-or-nothing scoring punishes any single mistake across 4–6 turns."

---

### SLIDE 16 — Serialization Format: Ruled Out

Title: "Was the Training Format Causing the Gap?"

- BFCL eval format (Mode A) vs Training format (Mode B) difference: **only ±3–4 pp**
- No consistent direction across categories
- One line: "Format difference is noise. The problem is behavioral, not syntactic."

---

### SLIDE 17 — EXP6: What We Do Next

Title: "EXP6 — Recovery Training"

3 bullets:

- Build ~5–8k recovery trajectories: model sees `{"error":...}` → issues one corrective action
- Rebalance training blend: cut "give up on error" data, add recovery data at 15–25%
- Continue-train from EXP5_1 (~400 steps) → validate → full retrain if metrics move

---

### SLIDE 18 — EXP6: Expected Impact

Simple before/after table:

| Category | Current Rollout | Expected Post-EXP6 |
|---|---|---|
| multi_turn_base | 34% | 40–45% |
| multi_turn_miss_func | 13.5% | 25–30% |
| multi_turn_miss_param | 24% | 35–40% |
| multi_turn_long_context | 20% | 30–35% |

Caption: "If per-step accuracy rises from ~60% to ~70%, trajectory scores follow the math."

---

### SLIDES 19 onward — Product Progress Report

Use the second uploaded document (product progress report) for all remaining slides.
Follow the same design rules as slides 1–18:
- One idea per slide
- Large numbers prominent
- Max 4 bullets, max 10 words each
- Same visual style and accent color

---

### FINAL SLIDE — Summary

4 bullets, one line each:

- EXP5_1: Training time cut to ~1 day (from 30–35h) via Unsloth NF4 QLoRA
- Otsuka DPO: 300 preference pairs from veteran salesperson tacit knowledge
- Gold-history eval: exposure bias confirmed (+30–43 pp gap across all 4 categories)
- EXP6: Recovery training — teach the model to correct its own mistakes

---

## IMPORTANT NOTES FOR GENERATION

- Do not invent any numbers. Every stat must come from the two uploaded documents.
- Slides 13 and 14 are the most important — make them visually clear and impactful.
- The Japanese audience values precision and data — show exact numbers, not vague descriptions.
- Keep transitions simple (fade only). No animations.
- If slide count prompt appears, target 20+ slides minimum.
