# Shortcut commands. These are exactly what the README documents; the Makefile
# just saves typing. Run `make help` to see them.

.PHONY: help verify download preprocess inspect train train-dry infer serve eval test download-xlam inspect-xlam download-toolace inspect-toolace

help:
	@echo "Common targets:"
	@echo "  make verify          check GPU, torch, transformers, bitsandbytes"
	@echo "  make download        fetch BFCL data into \$$DATA_DIR/bfcl"
	@echo "  make preprocess      raw training JSONL -> processed JSONL"
	@echo "  make inspect         print a few processed examples + schema check"
	@echo "  make train-dry       10-step smoke test on tiny slice"
	@echo "  make train           full LoRA SFT (configs/train_lora_bf16.yaml)"
	@echo "  make infer           non-interactive inference test prompts"
	@echo "  make serve           launch FastAPI server on \$$API_PORT"
	@echo "  make eval            run BFCL on the latest adapter"
	@echo "  make test            pytest suite"
	@echo ""
	@echo "xLAM dataset (isolated staging - does not affect training):"
	@echo "  make download-xlam      download Salesforce/xlam-function-calling-60k to data/xlam/raw/"
	@echo "  make inspect-xlam       print raw xLAM schema + statistics (no tokenizer needed)"
	@echo ""
	@echo "ToolACE dataset (isolated staging - does not affect training):"
	@echo "  make download-toolace   download Team-ACE/ToolACE to data/toolace/raw/ (public, no token)"
	@echo "  make inspect-toolace    print raw trajectory structure + depth/context stats"

verify:
	python scripts/verify_env.py

download:
	bash scripts/download_bfcl.sh

blend:
	python scripts/blend_datasets.py --recipe configs/blend_recipe.yaml

blend-intelligent:
	python scripts/generate_synthetic_negatives.py --count 5000
	python scripts/analyze_coverage.py --input ./data/xlam/raw/xlam-function-calling-60k.jsonl
	python scripts/intelligent_blend.py --recipe configs/blend_recipe.yaml

preprocess:
	python scripts/preprocess_data.py --config configs/base.yaml

inspect:
	python scripts/inspect_data.py --config configs/base.yaml --n 3

train-dry:
	python scripts/train.py --config configs/train_dry_run.yaml

train:
	python scripts/train.py --config configs/train_lora_bf16.yaml

infer:
	python scripts/inference.py --config configs/inference.yaml --mode batch

serve:
	python scripts/serve.py --config configs/inference.yaml

eval:
	python scripts/eval_bfcl.py --config configs/eval_bfcl.yaml

test:
	pytest -v

# ----- xLAM dataset (isolated staging) -----
# These targets do NOT modify data/train/raw/ and do NOT affect training.
# See docs/XLAM_INTEGRATION.md for the manual promotion workflow.

download-xlam:
	python scripts/download_xlam.py --config configs/base.yaml

inspect-xlam:
	python scripts/inspect_xlam.py --config configs/base.yaml

# ----- ToolACE dataset (isolated staging) -----
# These targets do NOT modify data/train/raw/ and do NOT affect training.
# ToolACE is a public dataset (Apache 2.0). No HF token needed.
# See docs/TOOLACE_INTEGRATION.md for the manual promotion workflow.

download-toolace:
	python scripts/download_toolace.py --config configs/base.yaml

inspect-toolace:
	python scripts/inspect_toolace.py

