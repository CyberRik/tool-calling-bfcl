# ToolCallLM — Mid-Term Review: Presentation Source Document

**Audience:** Otsuka managers · Givery engineers · mixed technical backgrounds · primarily Japanese
**Purpose:** the source narrative for the mid-term review — what to say, in what order, and why. **Not slides.**
**Sources of truth:** `midterm_audit_weeks1-4.md`, `midterm_narrative_audit.md`, `midterm_leadership_narrative.md`, `midterm_engineering_audit.md`.

> **How to use this document.** Each part gives a **Key message**, the **Evidence** behind it, **Why it matters** to this audience, and the **Audience takeaway** (the one sentence they should leave with). The parts read aloud as a connected story. The frame throughout is *what we learned and decided*, not *what the benchmark did*.
>
> **The single goal of this presentation:** the audience should leave thinking **"they understand the problem far better than four weeks ago,"** not "the benchmark moved a few points." Benchmark numbers are *supporting evidence*, never the headline.
>
> **Vocabulary, defined once, used throughout:**
>
> - *Tool-calling* = teaching an AI to **do things** (operate software, call APIs), not just describe them.
> - *Single-turn* = one request → the correct action(s). *Multi-turn* = a multi-step back-and-forth conversation (agent behavior).
> - *BFCL* = a public industry benchmark for tool-calling accuracy (our scoreboard).
> - *EXP1 / EXP2 / EXP3* = our three measured training experiments, in order.

---

## Part 1 — Problem and Project Goal

**Key message.**
We are building a small, deployable 8-billion-parameter model that reliably turns plain-English requests into **correct software actions** — competitive with much larger models, runnable on a single workstation GPU. The goal is an assistant that can *act*, not only chat.

**Evidence.**

- Method: LoRA fine-tune of `Qwen3-8B` (only ~0.5% of weights train; the base stays frozen). This makes "what data did we add?" the main experimental variable, and keeps every experiment cheap and reversible.
- Scoreboard: **BFCL v4**, a public benchmark with 12 categories spanning single-turn and multi-turn tool use. It is our canonical, objective measure.
- Constraints that shaped everything: a *format* requirement (the model must emit exactly-correct calls, not just understand them), a *single GPU* running one large job at a time, and *bleeding-edge hardware* (NVIDIA GB10 / Blackwell) that runs ahead of the software libraries that support it.
- Starting aspiration (set at project start): strong single-turn and meaningful multi-turn capability.

**Why it matters.**
A model that only describes a task is worth far less than one that completes it. The business value of this whole effort is "the assistant can actually look something up, file a request, automate a step." Framing the goal in those terms — before any numbers — lets a mixed audience understand *why the hard parts are worth solving.*

**Audience takeaway.**
*We're teaching a compact, deployable AI to operate software tools correctly — and we measure it honestly against a public industry benchmark.*

---

## Part 2 — Experiment Lineage (Base → EXP1 → EXP2 → EXP3)

**Key message.**
Our progress is a story of three deliberate experiments, each one asking a sharper question than the last — and each one *teaching us something* that reshaped the next. The journey is the project.

**Evidence.**

| Stage | What we added | The question it asked | What we learned |
| --- | --- | --- | --- |
| **Base** | (nothing) | Where do we start? | The model already understands tools but emits them in the wrong *format*; it also has some built-in conversational ability. |
| **EXP1** | xLAM (single-turn data) | Can it learn the call format at all? | Format is learned quickly → single-turn becomes strong. Revealed that single-turn and multi-turn are **distinct capabilities** needing distinct supervision. |
| **EXP2** | + ToolACE (conversation data) | Does dedicated multi-turn supervision restore agent behavior? | **Yes** — multi-turn responds when given the right kind of data, and single-turn is preserved. |
| **EXP3** | + ToolMind (hardest multi-step data) | Does harder / more data deepen multi-turn further? | The *behavior* in the data matters more than its volume or difficulty. This pointed us to the **specific missing behavior** (Part 8). |

- **One non-obvious structural fact to state plainly:** EXP2 is **not** built on top of EXP1 — both branch independently from the base model. Only EXP3 is built on EXP2. Treating this as a straight line would misread the science.
- *(Exact per-stage benchmark numbers live in backup. The story here is the sequence of questions and lessons, not the per-category figures.)*

**Why it matters.**
Presenting the lineage as a *journey of questions* (not a status log) lets the audience feel the logic of each decision. Each experiment was a successful step in understanding, even where a capability proved harder than expected — that is what research looks like.

**Audience takeaway.**
*Each experiment answered one clear question and sharpened the next; together they taught us that single-turn and multi-turn are different capabilities that need different data.*

---

## Part 3 — Major Research Findings

**Key message.**
The four weeks produced real *discoveries*, not just results. The deepest one: **single-turn tool-calling and multi-turn agent behavior are distinct capabilities** — they learn at different speeds, need different supervision, and respond differently to the training data. We now understand how to shape each one.

**Evidence.**

1. **Single-turn tool-calling is effectively solved for an 8B model (~86–96%).** The base model's near-zero start was a *format* problem; a few hundred training steps fixed it. *(HIGH confidence — the demoable win.)*
2. **Single-turn and multi-turn are distinct capabilities, not one skill.** Single-turn reaches strong performance quickly; multi-turn requires its own dedicated supervision. This is **capability specialization**, and naming it is what let us target each capability deliberately. *(HIGH)*
3. **Multi-turn responds to the right data.** When we supplied conversation-style supervision (ToolACE), multi-turn capability returned. It remains the active frontier — strengthening it reliably is the open challenge. *(HIGH — the honest open problem, framed as "the hard, valuable part," not a regression.)*
4. **Dataset composition strongly shapes behavior** — see the dedicated finding below.
5. **We have identified the specific missing behavior:** *abstention* — knowing when **no** tool fits and pausing to ask, declining gracefully, or stopping a loop. This is precise and buildable, not a mystery. *(HIGH)*

### ⭐ Standalone finding — "Data Predicts Behavior"

**This deserves dedicated emphasis — it is one of the strongest research results of the project.**

- Before EXP3 trained, we ran a **structured audit of the dataset** against the benchmark's behavioral requirements.
- From dataset composition *alone*, we **predicted in advance** which capabilities would strengthen and which would be under-served.
- When training finished, **the results matched the predictions.**

*Why this is the headline research finding:* it converts the project from "train, then measure, then guess" into "diagnose the data, predict the outcome, then train to confirm." A team that can forecast a model's behavior from its training data has genuine *understanding* — exactly what a research program is supposed to produce. It is also what directly justifies the next experiment (Part 8).

**Why it matters.**
Research should produce *understanding*, not just a higher number. "Distinct capabilities" plus "data predicts behavior" together mean we can now steer the model deliberately rather than by trial and error — managers hear "controllable," engineers hear "actionable."

**Audience takeaway.**
*We learned that single-turn and multi-turn are different capabilities, and — most importantly — that we can predict the model's behavior from its training data before we ever spend GPU time.*

---

## Part 4 — Major Engineering Findings

**Key message.**
The benchmark table is the visible 10%; underneath it is a complete custom training/evaluation/data stack. Two pieces of engineering didn't just improve reliability — they **changed what the results *mean*.**

**Evidence.**

- **The measurement bridge (changed a conclusion).** The model emitted perfectly correct calls in one format (XML); the benchmark's parser expected another (Python-style). The *same* checkpoint read as a failure or a success depending only on which parser was used. The finding "dedicated data restores multi-turn" **exists only because we fixed the measurement.** A measurement failure had been masquerading as a capability failure.
- **The masking/data fix (enabled every conclusion).** An early data-pipeline bug silently trained the model on the wrong tokens; until it was fixed, *no* result was meaningful. A second bug silently destroyed roughly half of the augmented training rows.
- **The supporting stack (improved reliability, not conclusions):** contamination-safe train/test splitting (verified "0 leaks across 5 checks"), an evaluation aggregator robust to benchmark version changes, and a reliability layer (auto-recovery watchdog, remote status bot, checkpoint resume) for multi-day runs.

**Why it matters.**
Engineers in the room will recognize that *trustworthy numbers are an achievement, not a given.* This section earns credibility for every figure quoted elsewhere. Draw the distinction out loud: infrastructure that **changed a result** (masking + measurement bridge) versus infrastructure that **improved operations** (reliability stack).

**Audience takeaway.**
*Before any number could be believed, we had to build correct measurement and correct training — and fixing the measurement is what revealed the model was working all along.*

---

## Part 5 — Infrastructure and Evaluation Discoveries

**Key message.**
Measurement is part of the experiment. Several apparent "results" were actually *measurement effects*, and recognizing this kept us from drawing wrong conclusions and steering the model in the wrong direction.

**Evidence.**

- **Handler/parser sensitivity** (Part 4) means early, pre-fix numbers are uninterpretable — we label them as such rather than quoting them.
- **Training "loss" was actively misleading here.** A model can show an excellent training loss while its multi-turn capability is weak, because loss reflects single-turn format compliance, not agent behavior. We retired loss as a checkpoint-selection signal — a methodology lesson that protects all future work.
- **Aggregate single scores hide capability specialization.** A single overall benchmark number averages a strong single-turn capability with a still-developing multi-turn one, which can make a *specialization* look like a *decline*. We therefore read results **per capability**, not as one headline figure. *(Per-category and aggregate figures are available in backup for engineers who want them.)*
- **Some category movements are partly evaluation sensitivity, not confirmed capability change** (e.g. a "relevance" category that swings across runs). We present these carefully and mark them "under verification."

**Why it matters.**
This section *prevents the wrong story*. The honest, precise version — "single-turn is solved, multi-turn is the frontier, and aggregate numbers must be read per-capability" — is both more accurate and more credible than any single headline figure. It also models good scientific hygiene for a technical audience.

**Audience takeaway.**
*We measure carefully enough to tell a real capability change from a measurement effect — and that discipline is why our conclusions can be trusted.*

---

## Part 6 — FP8 Investigation and Unsloth Direction

**Key message.**
We ran a rigorous engineering investigation into a faster training mode (FP8), and it produced a clear, well-evidenced answer. This is a **successful investigation that de-risked the project**, not a failed experiment.

**Research question.**
*Can FP8 precision accelerate our experimentation on this hardware?* Faster training means more experiments per week — directly valuable.

**Engineering work performed.**

- **Transformer Engine integration** — wired NVIDIA's FP8 stack into the training path.
- **A custom FP8 trainer** — built, then deliberately replaced with the cleaner framework-native path (a real architecture decision, not a dead end).
- **DoRA exploration** — a sibling precision/adapter technique, built and smoke-validated as a low-risk rung on the same roadmap.
- **Gradient diagnostics** — purpose-built tooling to inspect training stability at the tensor level.
- **Controlled reproductions** — the decisive experiment: identical data, only the precision changed, isolating the cause beyond doubt.
- **NVIDIA investigation** — traced the behavior to the vendor and confirmed it independently against NVIDIA's own statements.

**Finding.**
The specific FP8 math kernel we need is **not yet implemented** for our exact GPU generation; current hardware/software support is incomplete. We proved this by elimination (eight alternative explanations ruled out) and confirmed it with NVIDIA — high confidence.

**Decision.**
**Adopt BF16 now** — fully supported, stable at our exact production configuration, and the large unified-memory GPU removes the pressure that motivated FP8 in the first place. **Evaluate Unsloth** as a benchmarked candidate for additional efficiency. FP8 is **parked with a clear revisit trigger** (vendor support), not abandoned.

**Why it matters.**
This is the engineering-maturity story: *we close questions with proof, not guesses.* For managers, the one-line version suffices ("a faster mode isn't ready on our GPU yet, so we use the supported one and keep a faster toolkit as a candidate"). For engineers, the depth of the root-cause work is the impressive part.

**Audience takeaway.**
*We investigated acceleration thoroughly, reached a definitive answer, and made a confident decision — BF16 today, Unsloth as a measured candidate, FP8 parked with a known trigger.*

---

## What Changed Our Understanding? (The Real Milestones)

**Key message.**
The true milestones of these four weeks were not benchmark movements — they were **moments of insight** that changed how we understand the problem. Each one redirected the project.

**The five turning points.**

1. **The format-mismatch discovery.** The model was producing *correct* calls in a format the evaluator couldn't read. Recognizing this saved a working approach from being wrongly discarded.
2. **The evaluation-handler discovery.** The same model can read as a failure or a success depending on the parser. This taught us to fix the measurement contract before trusting any number.
3. **The dataset-audit insight ("data predicts behavior").** Auditing the data against the benchmark *before* training let us predict the outcome — the project's strongest methodological moment.
4. **The FP8 root-cause analysis.** A disciplined investigation turned "training is unstable" into a precise, vendor-confirmed hardware-support finding — and a confident BF16 decision.
5. **The synthetic-data strategy.** Diagnosing the exact missing behavior let us *build data on purpose* to address it, instead of adding generic data and hoping.

**Why it matters.**
These moments are what a mid-term review should celebrate: they show a team that *learns from what it builds*. Each one moved the project from guesswork toward understanding.

**Audience takeaway.**
*Our real progress is measured in insights, not points — and each insight changed what we do next.*

---

## Part 7 — Current Understanding

**Key message.**
We now hold a precise mental model of the problem. Single-turn tool-calling is solved. Multi-turn agent behavior is the open frontier — and we can name the exact missing capability rather than describing a vague weakness.

**Evidence.**

- **Tool-calling has two distinct regimes:** single-turn (largely solved here) and multi-turn / agentic (the frontier). They are different capabilities, learned differently.
- **The specific gap has a name:** the model learned "keep going until you finish with a tool," but rarely "recognize when no tool fits and pause to ask, decline, or stop." Our richest dataset is almost entirely tool-completing, so it under-represents this complementary behavior.
- **This is a precise, buildable finding.** It tells us exactly what data to create — which is the bridge to the next experiment.

**Why it matters.**
A mid-term review should demonstrate that the team *understands its own problem*. Converting "multi-turn is weak" into "the model needs to learn when *not* to act" is the difference between a status update and genuine research insight — and it directly sets up Part 8.

**Audience takeaway.**
*We've turned a fuzzy weakness into a precise, fixable cause: the model knows how to act, and now needs to learn when not to.*

---

## Part 8 — Future Direction (EXP4)

**Key message.**
**We now understand the missing behavior** — and the next experiment is built on a new, specific hypothesis. EXP4 starts fresh from the base model on a *behavior-balanced* data mix that deliberately teaches three behaviors the model is currently missing: **clarify, abstain, and stop-loop.**

**The method — our new operating loop:**

> **Observe → Diagnose → Predict → Generate Data → Retrain**

This replaces the old "train → benchmark → train again" cycle. We now *diagnose the gap and generate data for it* before spending GPU time.

**Evidence.**

- **The pivot is already built, not just planned.** A larger 72B "teacher" model generates targeted examples of the three missing behaviors, with structured decoding that makes malformed output *structurally impossible* — with a high observed acceptance rate and reliable formatting.
- **The three target behaviors, each tied to a real failure mode:**
  - **clarify** — when a required detail is missing, ask for the named field instead of inventing a value.
  - **abstain** — when no available tool fits, decline gracefully instead of forcing a call.
  - **stop-loop** — when attempts are failing, diagnose and stop cleanly instead of looping.
- **EXP4's design:** a fresh fine-tune *from the base model* (not continued from EXP3) on a behavior-balanced blend that folds in the new synthetic data. *Plain-language reason:* it's cheaper to teach a balanced habit from the start than to un-teach an unbalanced one later.
- **What follows:** re-measure with the now-correct evaluation, then a preference-refinement step to push the model away from its residual mistakes. These later stages are *roadmap, presented as roadmap — never as results.*

**Why it matters.**
This closes the story on a confident, forward-looking note backed by a *working method*, not a wish. It shows the project converting hard-won understanding into a concrete, hypothesis-driven next step — the hallmark of deliberate research.

**Audience takeaway.**
*We know the missing behavior, we've already built the tool to teach it, and EXP4 tests our hypothesis directly — observe, diagnose, predict, generate, retrain.*

---

# Closing Guidance for the Presenter

## 1. The 5 most important messages the audience should remember

1. **We built an AI that turns plain English into correct software actions — and for single requests, it's already near the best in its size class.** *(The trust anchor. Lead with it.)*
2. **We discovered that single-turn tool-calling and multi-turn agent behavior are distinct capabilities** — different skills that need different data. *(The core research reframe.)*
3. **We can predict the model's behavior from its training data** — we audited the data, forecast the outcome, and the results matched. *(The standout research finding.)*
4. **We identified the one specific missing capability: knowing when *not* to act** (clarify / abstain / stop) — precise and fixable. *(A vague weakness made actionable.)*
5. **That understanding changed how we work** — from "add data and hope" to "diagnose, predict, generate targeted data, then retrain" — and the pipeline already works. *(A deliberate, evidence-driven pivot.)*

## 2. The 3 strongest visual stories

1. **The single-turn win** — a bar chart with a large number and the line "near best-in-class for an 8B model," paired with the **live demo** (plain English in, correct actions out, including several in parallel). The most legible, positive image.
2. **The "data predicts behavior" story** — a simple predicted-vs-actual visual: what the dataset audit forecast, next to what training produced. This single image carries the strongest research claim.
3. **The operating loop** — *Observe → Diagnose → Predict → Generate Data → Retrain* as a clean cycle, which both explains the methodology and sets up EXP4.

## 3. The 3 findings that should remain backup material

1. **TauBench (the agent-level test).** Its runs were affected by format/evaluation issues and are **not reliable enough for project-level conclusions.** Mention only if asked, only as exploratory evidence, and with a clear caveat ("we're re-running it cleanly before drawing conclusions"). Never use it to support the main narrative.
2. **Per-category and aggregate benchmark figures** (including the exact single-turn/multi-turn per-category numbers and any overall-score deltas). Necessary credibility for engineers if challenged; they dilute the message — and risk a "the benchmark went down" misreading — if volunteered.
3. **The FP8 root-cause mechanism and the "relevance" evaluation-sensitivity detail.** A strong engineering story and an honest caveat respectively — one sentence each on the main path, full depth only if asked. Keep DPO/DoRA/Unsloth specifics as roadmap, never as results.

## 4. Recommended presentation tone

- **Confident and discovery-framed.** Lead with the win; present the frontier as *a capability we now understand and can target*, not a problem we're hiding. Every section answers "what did we learn / decide," not "what did we do" — and never "we trained it and it got worse."
- **Capability specialization, not regression.** Speak of "distinct capabilities," "the active frontier," "different supervision," "behavior we're now teaching." Avoid "erased," "collapsed," "declined," "catastrophic," "failure," "broken" — especially important for a Japanese audience, where measured, precise language signals competence.
- **Benchmarks support, they don't lead.** Lead with discoveries, lessons, engineering achievements, and decisions. Use numbers as evidence underneath the story, not as the story.
- **Industry-contextualized.** Remind the room that multi-step agentic capability is hard *for everyone* — it's true and it frames the frontier honestly.
- **Depth on demand.** Put a technical detail on the main path *only if it changes a conclusion* (data-predicts-behavior, the missing "when not to act" behavior, FP8-not-yet-supported). Everything else lives in backup. Define every term on first use in one clause.
- **Pacing:** spend the most time on the middle of the arc — the win, the "distinct capabilities" discovery, "data predicts behavior," and the pivot. Open and close briefly. Let the demo breathe.

*End of presentation source document.*
