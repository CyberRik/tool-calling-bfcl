# Otsuka Shokai AI Sales Copilot — DPO dataset

Synthetic **DPO preference pairs** that teach a Qwen3 8B "AI Sales Copilot" to
prefer the relationship-driven, risk-aware judgment of Otsuka Shokai veteran
B2B salespeople over generic textbook advice.

## Files

| File | What it is |
|---|---|
| `otsuka_sales_dpo.json` | The dataset: **80** hand-curated pairs (primary deliverable). |
| `../../synthetic_data_gen/generate_otsuka_sales_dpo.py` | Reproducible 72B-teacher generator for scaling beyond 50. |

## Schema

A single **valid JSON array** (no markdown fences), ready for HF TRL DPO. Every
object has exactly three string fields, all in Japanese:

```json
{
  "prompt":   "【状況】… 若手営業がコパイロットに相談する状況",
  "chosen":   "ベテランの助言（行動＋戦略的理由）",
  "rejected": "新人／汎用AIのありがちな誤った助言"
}
```

Load with `datasets.load_dataset("json", data_files="otsuka_sales_dpo.json")`.

## The 7 seed principles (from 2 surveyed veterans)

Coverage is **weighted toward the principles the two veterans converged on most
strongly** (and the one flagged "Crucial"), rather than spread evenly. Counts:

| # | Principle | Pairs |
|---|---|---|
| 4 | **情シスを尊重する（最重要）** — never bypass IT; resolve their migration/ops concerns before leaning on the decision-maker | **17** |
| 7 | **championの面子を守る** — don't abruptly demand the real decision-maker; earn the champion's cooperative introduction | **15** |
| 1 | **曖昧さは直接潰す** — client goes silent → phone to ascertain status, don't email-chase | **14** |
| 5 | **ヒアリング優先** — first meeting → discovery & relationship-building, not slides | **13** |
| 2 | **値引きは最終手段** — price objection → defend ROI/value first, not discounts/scale-down | 7 |
| 3 | **予算待ちの先延ばし** — "wait for next budget" → align go-live schedule, secure intent; verify budget reality | 7 |
| 6 | **競合の作法** — never badmouth competitors; clarify the customer's decision criteria, win on value | 7 |

The first four are where both reps agreed most decisively in the survey
(principle 4 is explicitly the crucial one; principle 1 was a unanimous "call,
don't email"). Principles 2/3/6 were either more nuanced or split between the
two reps, so they're kept at the baseline of 7.

Scenarios are flavored with realistic Otsuka contexts (ERP/SMILE V, security
UTM/EDR, Microsoft 365 / AWS, CAD, network, PC/MFP) and Japanese B2B etiquette
(根回し, 顔を立てる, 稟議・階層的承認, 敬語).

## Regenerating / scaling

Needs the GB10 72B teacher in the parent venv (see the repo's synthetic-data-gen
notes for `awq_marlin` / `enforce_eager`):

```bash
python synthetic_data_gen/generate_otsuka_sales_dpo.py \
    --num-examples 50 \
    --output data/otsuka_sales/otsuka_sales_dpo_generated.json \
    --enforce-eager
```

The generator rotates all 7 principles × Otsuka contexts, validates the schema,
and de-duplicates prompts.
