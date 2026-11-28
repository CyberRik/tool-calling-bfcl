---
title: ToolCallLM Replay
emoji: 🔧
colorFrom: gray
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Real exp3 function-calling transcripts, replayed
---

# ToolCallLM — exp3 replay

Qwen3-8B + LoRA (exp3), fine-tuned for function calling during an internship at
Otsuka Corporation (Tokyo, 2026).

This page plays back the model's **real recorded outputs** on 12 showcase scenarios:
single and parallel calls, tool selection, knowing when *not* to call a tool, asking
for missing parameters, and multi-turn chaining. Nothing is regenerated, and
latency is as measured. Each trace is judged against its stated expectation, and the
misses stay in: S7 leaks the call-list format into a plain answer, and S12 sends the
spam email it should have declined.

Code and training pipeline: [CyberRik/tool-calling-bfcl](https://github.com/CyberRik/tool-calling-bfcl)
