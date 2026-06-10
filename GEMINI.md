## ToolCallLM Project Conventions

## Run Summaries
Whenever generating a markdown summary for a fine-tuning run (e.g., `blended_exp2_run_summary.md`), **always** include a comparison to the baseline evaluation results (from the untuned model) in the BFCL Evaluation Results section. 
- Do not rely on hardcoded baseline numbers. Always fetch all the baseline evaluation logs dynamically on the go (e.g., from `outputs/bfcl_metrics_baseline_new/` and related folders).
- Ensure that you are always accurate and absolutely sure about your results before writing them into the summary.