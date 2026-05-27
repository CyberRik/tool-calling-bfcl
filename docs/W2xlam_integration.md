# ToolCallLM — Week 2 Infrastructure Stabilization & xLAM Integration

## Overview

This document summarizes the major technical changes, debugging sessions, architectural corrections, dataset integration work, and methodological decisions completed during **Week 2** of the ToolCallLM research project.

The project focus is **not** generic function-calling benchmark optimization.

The primary research direction is:

- multi-turn stability
- retrieval-heavy robustness
- long-context structured reasoning
- parser robustness
- structured-output persistence
- irrelevance detection
- failure-mode characterization
- trajectory continuity under context pressure

The goal of this phase was to transform the repository from:

> “a function-calling finetuning repo”

into:

> “a rigorously validated post-training reliability research platform.”

---

# Initial Research Context

## Baseline BFCL v4 Findings

### Week-1 BFCL Baseline

| Category | Score |
|---|---|
| simple_python | 95.25% |
| parallel | 93.00% |
| multiple | 95.50% |
| parallel_multiple | 90.00% |
| irrelevance | 82.92% |
| live_relevance | 87.50% |
| live_simple | 82.95% |
| live_multiple | 80.34% |

### Average

**88.43%**

---

## Primary Interpretation

Canonical single-turn function calling is approaching saturation.

However, degradation still appears under:

- live context
- retrieval pressure
- statefulness
- multi-turn execution
- instruction dilution
- schema persistence pressure

This directly motivated the Week-2 infrastructure stabilization and dataset methodology work.

---

# Major Infrastructure Problems Identified

The repository originally contained multiple silent correctness failures that would have invalidated finetuning conclusions.

---

# 1. BFCL Parser Mismatch

## Problem

`eval_bfcl.yaml` used:

```yaml
bfcl_model_name: "Qwen/Qwen3-8B-FC"