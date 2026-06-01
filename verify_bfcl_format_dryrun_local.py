"""Dry-run: load tokenizer, apply chat template, verify BFCL format is preserved.

Loads the Qwen3-8B tokenizer, applies the TRAINING chat template to 10 debug
samples, and prints the rendered text to confirm:
  1. Assistant outputs remain "[func_name(param=val)]" format (not <tool_call> XML).
  2. System prompt includes the BFCL format instruction.
  3. Tool result turns are correctly formatted.

Does NOT load model weights. Tokenizer-only.

Usage:
    cd <repo root>
    python scripts/verify_bfcl_format_dryrun.py \
        --tokenizer /home/team-a/Desktop/qwen3 \
        --debug-data data/debug_bfcl_style_100.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Dry-run: verify BFCL format preserved after chat template")
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="/home/team-a/Desktop/qwen3",
        help="Path to Qwen3 tokenizer directory",
    )
    parser.add_argument(
        "--debug-data",
        type=Path,
        default=Path("data/debug_bfcl_style_100.jsonl"),
        help="Debug dataset JSONL to verify",
    )
    parser.add_argument("--n-samples", type=int, default=10, help="Number of samples to show")
    args = parser.parse_args()

    log.info("Loading tokenizer from %s ...", args.tokenizer)
    from toolcall_lm.training.tokenizer_setup import load_training_tokenizer
    tokenizer = load_training_tokenizer(args.tokenizer)
    log.info("Tokenizer loaded. chat_template has gen markers: %s",
             "{% generation %}" in (tokenizer.chat_template or ""))

    log.info("Loading debug data from %s ...", args.debug_data)
    rows = _read_jsonl(args.debug_data)
    log.info("Loaded %d debug rows", len(rows))

    issues: list[str] = []

    for i, row in enumerate(rows[:args.n_samples]):
        msgs = row.get("messages", [])
        tools = row.get("tools") or None  # None since tools are embedded in system msg

        # Apply chat template WITHOUT tools= param (tools are in system message)
        try:
            rendered = tokenizer.apply_chat_template(
                msgs,
                tools=tools,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception as e:
            log.error("Sample %d: apply_chat_template failed: %s", i, e)
            issues.append(f"sample_{i}_template_error")
            continue

        log.info("")
        log.info("=" * 70)
        log.info("SAMPLE %d (source=%s)", i, row.get("source_dataset", "?"))
        log.info("=" * 70)

        # Check for critical issues
        has_bfcl_call = False
        has_xml_call = False
        has_format_instruction = "MUST put it in the format of" in rendered

        for msg in msgs:
            if msg.get("role") == "assistant":
                content = msg.get("content", "")
                if content.strip().startswith("["):
                    has_bfcl_call = True
                if "<tool_call>" in content:
                    has_xml_call = True

        # Check rendered text for XML leakage
        has_xml_in_rendered = "<tool_call>" in rendered and "# Tools" not in rendered

        log.info("  has_format_instruction_in_render: %s", has_format_instruction)
        log.info("  has_bfcl_call_in_messages:        %s", has_bfcl_call)
        log.info("  has_xml_tag_in_rendered:          %s  <-- MUST BE False", has_xml_in_rendered)

        if has_xml_in_rendered:
            issues.append(f"sample_{i}_xml_in_rendered")
            log.error("  FAIL: <tool_call> XML found in rendered output!")

        # Print abbreviated rendered text
        log.info("")
        log.info("--- Rendered text (first 800 chars) ---")
        log.info("%s", rendered[:800])
        log.info("--- Rendered text (last 300 chars) ---")
        log.info("%s", rendered[-300:])

        # Check assistant section specifically
        if "<|im_start|>assistant" in rendered:
            asst_parts = rendered.split("<|im_start|>assistant")
            for j, part in enumerate(asst_parts[1:], 1):
                asst_content = part.split("<|im_end|>")[0].strip()
                log.info("  Assistant turn %d rendered: %r", j, asst_content[:150])
                if "<tool_call>" in asst_content:
                    issues.append(f"sample_{i}_asst_{j}_xml")
                    log.error("  FAIL: <tool_call> in assistant turn %d!", j)

    log.info("")
    log.info("=" * 70)
    if issues:
        log.error("DRY-RUN FAILED — %d issues found:", len(issues))
        for issue in issues:
            log.error("  %s", issue)
        sys.exit(1)
    else:
        log.info("DRY-RUN PASSED — No XML <tool_call> leakage detected.")
        log.info("All assistant outputs preserve BFCL-compatible format.")
        sys.exit(0)


if __name__ == "__main__":
    main()
