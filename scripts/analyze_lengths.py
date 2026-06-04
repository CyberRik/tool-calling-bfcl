import json
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath('src'))
from toolcall_lm.utils.config import load_config, apply_env_overrides

def analyze_lengths():
    print("Loading tokenizer via project setup...")
    cfg = apply_env_overrides(load_config('configs/train_toolmind.yaml'))
    # Load base model tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, trust_remote_code=True)
    
    # Let's manually set the qwen training template since apply_chat_template might be failing
    # Or just use tokenizer.encode on stringified content for a robust fallback.
    
    all_lengths = []
    tm_lengths = []
    
    print("Processing dataset (this may take a minute)...")
    with open("data/train/processed/train_with_toolmind_10k.jsonl") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            is_tm = row.get("source_dataset") == "toolmind"
            
            messages = row.get("messages", [])
            tools = row.get("tools", [])
            
            # Simple text approximation that never fails
            # We dump everything to string and encode. This is roughly proportional to the actual token count.
            # To be slightly more accurate, we can format it like chatML
            text = ""
            if tools:
                text += json.dumps(tools) + "\n"
            for msg in messages:
                text += f"<|im_start|>{msg.get('role', '')}\n{msg.get('content', '')}<|im_end|>\n"
                if "tool_calls" in msg:
                    text += json.dumps(msg["tool_calls"])
            
            tokens = tokenizer.encode(text, add_special_tokens=False)
            l = len(tokens)
                
            all_lengths.append(l)
            if is_tm:
                tm_lengths.append(l)
                
            if (i + 1) % 10000 == 0:
                print(f"  ... processed {i + 1} rows")

    all_lengths = np.array(all_lengths)
    tm_lengths = np.array(tm_lengths)
    
    print("\n" + "="*40)
    print("1. OVERALL DISTRIBUTION (All 50k rows)")
    print("="*40)
    print(f"p50: {np.percentile(all_lengths, 50):.0f}")
    print(f"p75: {np.percentile(all_lengths, 75):.0f}")
    print(f"p90: {np.percentile(all_lengths, 90):.0f}")
    print(f"p95: {np.percentile(all_lengths, 95):.0f}")
    print(f"p99: {np.percentile(all_lengths, 99):.0f}")
    print(f"max: {np.max(all_lengths):.0f}")

    print("\n" + "="*40)
    print("TOOLMIND ONLY DISTRIBUTION (10k rows)")
    print("="*40)
    print(f"p50: {np.percentile(tm_lengths, 50):.0f}")
    print(f"p75: {np.percentile(tm_lengths, 75):.0f}")
    print(f"p90: {np.percentile(tm_lengths, 90):.0f}")
    print(f"p95: {np.percentile(tm_lengths, 95):.0f}")
    print(f"p99: {np.percentile(tm_lengths, 99):.0f}")
    print(f"max: {np.max(tm_lengths):.0f}")

    print("\n" + "="*40)
    print("2. TRUNCATION ESTIMATES @ 2048")
    print("="*40)
    print(f"Overall % > 2048:  {np.mean(all_lengths > 2048) * 100:.2f}%")
    print(f"ToolMind % > 2048: {np.mean(tm_lengths > 2048) * 100:.2f}%")

    print("\n" + "="*40)
    print("3. TRUNCATION ESTIMATES @ 4096")
    print("="*40)
    print(f"Overall % > 4096:  {np.mean(all_lengths > 4096) * 100:.2f}%")
    print(f"ToolMind % > 4096: {np.mean(tm_lengths > 4096) * 100:.2f}%")

    print("\n" + "="*40)
    print("4. DEPENDENCY CHAIN SURVIVAL ANALYSIS")
    print("="*40)
    print(f"Average ToolMind Length: {np.mean(tm_lengths):.0f} tokens")
    
if __name__ == '__main__':
    analyze_lengths()
