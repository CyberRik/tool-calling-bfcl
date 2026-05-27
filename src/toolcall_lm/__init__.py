"""ToolCallLM — end-to-end tool-calling LLM fine-tuning + serving.

This package is organized into small sub-packages, each of which corresponds
to one stage of the pipeline:

    utils       infra glue (config, seed, logging, io, checkpoint)
    data        raw -> validated -> tokenized HuggingFace Dataset
    prompt      chat template + tool-schema rendering
    validators  parse + check model JSON outputs
    training    SFT with PEFT (LoRA/QLoRA)
    inference   load + generate + parse
    api         FastAPI server
    eval        BFCL runner + failure analysis
    tracking    optional W&B integration

Read the sub-package README in docs/ARCHITECTURE.md for the data flow.
"""

__version__ = "0.1.0"
