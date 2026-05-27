# Dataset Blending Strategy

When fine-tuning ToolCallLM on multiple datasets (e.g., mixing single-turn tool calls from xLAM with multi-turn trajectories from ToolACE), you need to control the mixture ratio.

Because each dataset comes in a completely different raw JSON format, doing the blend *before* preprocessing allows us to safely mix them without touching the complex `data/schema.py` normalizer logic.

We have introduced a dedicated tool that samples, mixes, and globally shuffles your data before it hits the preprocessing pipeline.

## The Data Flow

```text
data/xlam/raw/xlam.jsonl      ─┐
                               │
data/toolace/raw/toolace.jsonl ├───► make blend ──► data/train/raw/blended.jsonl
                               │                          │
data/custom/raw/custom.jsonl  ─┘                          ▼
                                                    make preprocess
                                                          │
                                                          ▼
                                            data/train/processed/train.jsonl
```

## How it works

1. **Configure the Mix (`configs/blend_recipe.yaml`)**:
   Open `configs/blend_recipe.yaml`. Here, you define exactly which files to sample from and how much of each file you want. 

   You can mix using fractions (`weight: 0.7`) or exact numbers (`count: 500`).

   ```yaml
   datasets:
     - name: "xLAM (Base FC)"
       path: "./data/xlam/raw/xlam-function-calling-60k.jsonl"
       weight: 0.70  # Takes 70% of the dataset

     - name: "ToolACE (Multi-turn)"
       path: "./data/toolace/raw/toolace.jsonl"
       weight: 0.30  # Takes 30% of the dataset
   ```

2. **Run the Blender**:
   Run the following command in your terminal:
   ```bash
   make blend
   ```
   The script will randomly sample lines from each dataset, mix them together, perform a global shuffle, and output a single file: `data/train/raw/blended.jsonl`. 
   
   *(Note: By default, `clear_output_dir: true` is set in the config, meaning any old `.jsonl` files residing in `data/train/raw` will be deleted so you don't accidentally train on duplicates.)*

3. **Preprocess and Validate**:
   Now that the raw data is mixed in `data/train/raw`, you run the standard preprocessor:
   ```bash
   make preprocess
   ```
   The preprocessor will scan `blended.jsonl`, realize that some rows look like xLAM and some look like ToolACE, dispatch them to the correct schema converters (`_convert_xlam` / `_convert_toolace`), and output a unified, ready-to-train file at `data/train/processed/train.jsonl`.

## Running the Full Pipeline

If you tweak your mixture and want to recreate the training dataset from scratch, simply run:

```bash
make blend && make preprocess
```
