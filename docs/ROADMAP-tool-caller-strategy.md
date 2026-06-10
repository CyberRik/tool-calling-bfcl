# Implementation Plan: The Tool-Calling Agent v2.0 (Innovative Approach)

## Objective
To fine-tune a robust Qwen3-8B model that excels in real-world tool-calling scenarios. We will utilize advanced alignment techniques (DPO) and Chain-of-Thought (CoT) reasoning to build a model that outperforms not only on BFCL but also on comprehensive multi-turn benchmarks like ToolBench.

## Background & Motivation
Optimizing purely for BFCL using standard SFT (Supervised Fine-Tuning) creates a brittle model. To build an ultra-exceptional model, we need to go beyond basic syntax imitation. By introducing "thinking before acting" and post-SFT preference alignment (RLHF alternatives), the model will learn *why* a tool is called, resulting in drastic improvements in error recovery, ambiguity handling, and multi-tool orchestration.

## Scope & Impact
1.  **Data Curation:** A balanced mix of xLAM, ToolACE, and synthetic negative constraints.
2.  **Innovation 1 (CoT):** Modifying the data format so the model generates a `<thought>` block before a `<tool_call>`.
3.  **Innovation 2 (DPO):** Following the SFT phase with a Direct Preference Optimization (DPO) alignment phase.
4.  **Expanded Evaluation:** Adding ToolBench to our CI/CD pipeline alongside BFCL and our custom Adversarial validation set.

## Proposed Solution & Implementation Steps

### Phase 1: The "Real-World" Data Mixture & CoT Formatting
We will utilize the `blend_datasets.py` script to create a highly specific, balanced mixture.
*   **35% Base FC Syntax (xLAM):** Strict JSON formatting and array handling.
*   **35% Conversational FC (ToolACE):** Multi-turn interactions and tool result injection.
*   **30% Synthetic Chain-of-Thought & Constraints:** We will generate data where the model first outputs a reasoning trace. Example: `<thought>The user asked for the weather in Paris. I have the 'get_weather' tool. I will call it.</thought><tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>`. This also includes negative constraints where the thought concludes a tool should *not* be used.

### Phase 2: Stage 1 Training - Supervised Fine-Tuning (SFT)
*   **Pad Token Fix:** Ensure `pad_token: "<|endoftext|>"` is set in `base.yaml` for training efficiency.
*   **LoRA Hyperparameters:** `r=64`, `alpha=128`, `num_train_epochs=3`. The high rank is required to memorize both JSON syntax and natural language reasoning (CoT).
*   **Outcome:** A strong foundational model capable of CoT tool usage.

### Phase 3: Stage 2 Training - Direct Preference Optimization (DPO)
This is the "Cool RL Thing". Full RLHF (PPO) is notoriously unstable and hard to tune. **DPO** is the modern, highly effective alternative supported out-of-the-box by the `trl` library.
1.  **Preference Dataset:** We generate pairs of responses for the same prompt.
    *   *Chosen:* The model correctly asks for missing parameters.
    *   *Rejected:* The model hallucinates the missing parameters and calls the tool anyway.
2.  **DPO Training:** We run a secondary training phase (`scripts/train_dpo.py`) using `DPOTrainer`. This actively *penalizes* the model for hallucinating, pushing its logits away from bad behaviors.

### Phase 4: Expanded Multi-Benchmark Evaluation Protocol
We expand beyond `bfcl-eval`.
1.  **ToolBench Evaluation:** ToolBench is an excellent framework for evaluating a model's ability to navigate complex, unseen APIs using rapid trial-and-error. We will integrate its evaluation harness.
2.  **Adversarial Prompts:** A custom script (`scripts/eval_robustness.py`) measuring **Clarification Rate** and **Hallucination Rate** on trick questions.
3.  **BFCL V4:** We maintain the existing BFCL pipeline to track baseline regressions.

## Verification & Rollback
*   **Verification:** The model will be considered successful if it achieves >80% on BFCL, >70% win-rate on ToolBench, and >90% accuracy on the custom Adversarial Prompt validation set.
*   **Rollback:** If DPO causes "mode collapse" (the model completely stops outputting XML tags due to over-penalization), we will roll back to the Stage 1 SFT adapter and iteratively decrease the DPO `beta` hyperparameter.
