from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
import sys

base_path = sys.argv[1]
adapter_path = sys.argv[2]
output_path = sys.argv[3]

print(f"Loading tokenizer from {adapter_path}...")
tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)

print(f"Loading base model from {base_path}...")
base_model = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)

print(f"Resizing token embeddings to 151680...")
base_model.resize_token_embeddings(151680)

print(f"Loading adapter from {adapter_path}...")
model = PeftModel.from_pretrained(base_model, adapter_path)

print("Merging weights...")
model = model.merge_and_unload()

print(f"Saving merged model to {output_path}...")
model.save_pretrained(output_path)
tokenizer.save_pretrained(output_path)
print("Done!")
