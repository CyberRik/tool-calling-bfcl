"""Data layer: raw -> validated -> tokenized HuggingFace Dataset.

The pipeline is:

    raw JSONL (user-provided, any schema)
        |
        v  preprocess.py        (normalize to unified schema)
    processed JSONL (unified Message[] + tools[])
        |
        v  dataset.py           (split + tokenize via chat template)
    HF Dataset with input_ids + labels

The unified schema is enforced by `schema.py` using Pydantic — every example
must validate before it ever reaches the trainer.
"""
