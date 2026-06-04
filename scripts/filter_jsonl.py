from transformers import AutoTokenizer
from toolcall_lm.utils.config import load_config, resolve_path
import json

# 1. Load config and tokenizer
cfg = load_config("configs/train_toolmind.yaml")
tokenizer = AutoTokenizer.from_pretrained(
    cfg.model.name, 
    trust_remote_code=True
)
tokenizer.padding_side = cfg.tokenizer.padding_side_train
tokenizer.pad_token = "<|endoftext|>"
max_seq_length = cfg.tokenizer.max_seq_length

# 2. Read the raw JSONL and filter
in_path = resolve_path("data/train/processed/train_with_toolmind_10k.jsonl") # go back to the original
out_path = resolve_path("data/train/processed/train_with_toolmind_10k_filtered.jsonl")

print(f"Reading from {in_path}")
print(f"Filtering examples > {max_seq_length} tokens...")

dropped = 0
kept = 0

with open(in_path, 'r') as f_in, open(out_path, 'w') as f_out:
    for line in f_in:
        data = json.loads(line)
        
        # Format the messages as the model expects WITH tools
        # We also want to simulate the MAXIMUM possible length (no schema dropout, JSON schema instead of python)
        text = tokenizer.apply_chat_template(
            data["messages"], 
            tools=data.get("tools"),
            tokenize=False,
            add_generation_prompt=False
        )
        
        # Tokenize to check length
        tokens = tokenizer.encode(text)
        
        # We can also add a small buffer just in case of random variations due to schema jitter in the training script.
        # But `dataset.py` truncates the *messages*. If tools + messages > max_seq_length, 
        # it truncates messages. But if tools ALONE + truncated messages > max_seq_length, it fails.
        # So checking if `len(tokens) <= max_seq_length` ensures the un-truncated version fits!
        if len(tokens) <= max_seq_length:
            f_out.write(line)
            kept += 1
        else:
            dropped += 1

print(f"Done! Kept {kept} examples, dropped {dropped} examples.")
print(f"Saved to {out_path}")
