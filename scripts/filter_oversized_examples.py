#!/usr/bin/env python3
import json
import logging
from pathlib import Path
from transformers import AutoTokenizer

from toolcall_lm.data.masking import tokenize_conversation, truncate_to_max_length
from toolcall_lm.data.thought_injection import clone_and_inject_thought
from toolcall_lm.training.tokenizer_setup import load_training_tokenizer
from toolcall_lm.utils.config import load_config, apply_env_overrides

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Filter out oversized examples from JSONL.")
    parser.add_argument("--config", "-c", required=True, help="Path to training config.")
    parser.add_argument("--output", "-o", required=True, help="Path to output JSONL.")
    args = parser.parse_args()

    cfg = apply_env_overrides(load_config(args.config))
    
    input_file = Path(cfg.get("data", {}).get("train_file", "data/train/processed/train.jsonl"))
    output_file = Path(args.output)
    
    max_seq_length = cfg.get("tokenizer", {}).get("max_seq_length", 8192)
    model_name_or_path = cfg.get("model", {}).get("name", "")
    
    logger.info(f"Loading tokenizer from {model_name_or_path}")
    tokenizer = load_training_tokenizer(model_name_or_path)
    
    logger.info(f"Reading from {input_file}")
    logger.info(f"Writing to {output_file}")
    logger.info(f"Max seq length: {max_seq_length}")
    
    with open(input_file, "r") as fin, open(output_file, "w") as fout:
        total = 0
        kept = 0
        dropped_overlong = 0
        dropped_error = 0
        truncated = 0
        
        for line in fin:
            total += 1
            row = json.loads(line)
            messages = row.get("messages", [])
            tools = row.get("tools", None)
            
            # Inject thought to match the max possible length during training
            test_tools = clone_and_inject_thought(tools) if tools else None
            
            try:
                packed = tokenize_conversation(messages, tokenizer, tools=test_tools)
                seq_len = len(packed["input_ids"])
                
                if seq_len > max_seq_length:
                    trimmed = truncate_to_max_length(
                        messages, tokenizer, max_seq_length, tools=test_tools
                    )
                    
                    if trimmed is None:
                        dropped_overlong += 1
                        continue
                    
                    # Verify it fits now
                    packed_trimmed = tokenize_conversation(trimmed, tokenizer, tools=test_tools)
                    if len(packed_trimmed["input_ids"]) > max_seq_length:
                        dropped_overlong += 1
                        continue
                        
                    # It fits! Update row.messages to the truncated version.
                    row["messages"] = trimmed
                    truncated += 1
                    
                fout.write(json.dumps(row) + "\n")
                kept += 1
                
            except Exception as e:
                logger.warning(f"Error processing row {total}: {e}")
                dropped_error += 1
                
    logger.info(f"Finished. Total: {total}, Kept: {kept}, Truncated: {truncated}, Dropped (Overlong): {dropped_overlong}, Dropped (Error): {dropped_error}")

if __name__ == "__main__":
    main()
