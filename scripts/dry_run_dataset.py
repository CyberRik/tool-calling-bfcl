from transformers import AutoTokenizer
from toolcall_lm.data.dataset import build_datasets
from toolcall_lm.utils.config import load_config, resolve_path
import json

cfg = load_config("configs/train_toolmind.yaml")
tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, trust_remote_code=True)
tokenizer.padding_side = cfg.tokenizer.padding_side_train
tokenizer.pad_token = "<|endoftext|>"

train_ds, val_ds = build_datasets(
    processed_path=resolve_path(cfg.data.train_file),
    tokenizer=tokenizer,
    max_seq_length=cfg.tokenizer.max_seq_length,
    val_fraction=cfg.data.val_fraction,
    split_seed=cfg.data.split_seed,
    drop_overlong=True,
    response_only=True
)
print(f"Success. Train len: {len(train_ds)}, Val len: {len(val_ds)}")
