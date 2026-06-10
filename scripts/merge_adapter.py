from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
import sys

# Reuse training's resize logic so the merge reproduces the EXACT embedding
# size the adapter was trained against (len(tokenizer) padded to a multiple of
# 64), instead of a hard-coded magic number that can silently drift.
from toolcall_lm.training.tokenizer_setup import resize_model_embeddings

base_path = sys.argv[1]
adapter_path = sys.argv[2]
output_path = sys.argv[3]

print(f"Loading tokenizer from {adapter_path}...")
tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)

print(f"Loading base model from {base_path}...")
base_model = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)

# Resize to match the adapter's tokenizer using the same pad_to_multiple_of=64
# that training used. Must happen BEFORE PeftModel.from_pretrained so the base
# vocab dim matches the adapter (and any saved embedding modules) on load.
before = base_model.get_input_embeddings().weight.shape[0]
resize_model_embeddings(base_model, tokenizer)
after = base_model.get_input_embeddings().weight.shape[0]
print(f"Resized token embeddings: {before} -> {after} (len(tokenizer)={len(tokenizer)})")

print(f"Loading adapter from {adapter_path}...")
model = PeftModel.from_pretrained(base_model, adapter_path)

print("Merging weights...")
model = model.merge_and_unload()

print(f"Saving merged model to {output_path}...")
model.save_pretrained(output_path)
tokenizer.save_pretrained(output_path)
print("Done!")
