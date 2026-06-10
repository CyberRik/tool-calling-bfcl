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

### Advanced Strategies

- **Intelligent Diversity Sampling (`strategy: "diversity"`)**:
  Instead of random picking, this strategy scores ToolACE examples against an xLAM "coverage report." It prioritizes:
  - **Domain Novelty**: Tools from domains xLAM doesn't cover.
  - **Structural Depth**: Conversations with more turns than average.
  - **Resilience**: Examples containing error-recovery patterns.

- **Negative Constraints (Chat Injection)**:
  This teaches the model when *not* to call a tool. It takes regular chat data and injects irrelevant tool schemas. The model must learn to ignore the tools and continue the conversation normally.

2. **Run the Blender**:
   Run the following command in your terminal to execute the full intelligent pipeline (Synthetic Negatives -> Coverage Analysis -> Intelligent Mix):

   ```bash
   make blend-intelligent
   ```
   
   *(Note: By default, `clear_output_dir: true` is set in the config, meaning any old `.jsonl` files residing in `data/train/raw` will be deleted so you don't accidentally train on duplicates.)*

3. **Preprocess and Validate**:
   Now that the raw data is mixed in `data/train/raw`, you run the standard preprocessor:
   ```bash
   make preprocess
   ```

## Running the Full Pipeline

If you want to recreate the training dataset from scratch using the intelligent mix:

```bash
make blend-intelligent && make preprocess
```
