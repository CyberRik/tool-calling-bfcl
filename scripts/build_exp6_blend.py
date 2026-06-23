"""Assemble the EXP6 recovery/abstain blend.

Strategy (decided after the gold-history step-eval, docs/GOLD_HISTORY_STEP_EVAL.md):
the existing v3 blend is fully `source_dataset`-tagged, so we REUSE its single-turn
base (`exp4_base`, protects AST) plus its `abstain`/`clarify` rows, and SWAP OUT the
old `toolmind` recovery (graph-synthesized, non-BFCL) for our executor-grounded,
multi-backend recovery + abstain arcs.

  KEEP from v3 blend : exp4_base (sampled to --base-target), abstain, clarify
  ADD (new raw)      : --recovery files (multi-backend executor-grounded)
                       --abstain-new files (multi-backend miss_func/miss_param)
                       --recovery files already include recovery_gfs_capped
  DROP               : toolmind

Every row keeps/gets a `source_dataset` tag so the downstream 8192-safe pre-pass
(`scripts/prepare_exp5_blend.py`) and any audit can break the blend down by source.

Usage (smoke):
    python scripts/build_exp6_blend.py \
        --base-blend data/train/processed/exp5_blend_v3_moderate_8192safe.jsonl \
        --base-target 20000 \
        --recovery data/train/raw/recovery_trading_bot.jsonl,data/train/raw/recovery_gfs_capped.jsonl \
        --abstain-new data/train/raw/abstain_trading_bot.jsonl \
        --out data/train/processed/exp6_smoke_blend.jsonl --seed 42
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path


def _load(path: str) -> list[dict]:
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def _by_source(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        out[r.get("source_dataset", "<none>")].append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-blend", required=True,
                    help="Source-tagged v3 blend to harvest exp4_base/abstain/clarify from.")
    ap.add_argument("--base-target", type=int, default=20000)
    ap.add_argument("--singleturn-file", default="",
                    help="Optional external single-turn corpus to use as exp4_base "
                         "(e.g. the full 40k for a from-BASE run). If unset, exp4_base "
                         "is harvested from --base-blend.")
    ap.add_argument("--recovery", default="",
                    help="Comma-separated recovery raw files (multi-backend + capped GFS).")
    ap.add_argument("--recovery-target", type=int, default=0,
                    help="Cap total recovery rows (0 = keep all).")
    ap.add_argument("--abstain-new", default="",
                    help="Comma-separated NEW abstain raw files (multi-backend).")
    ap.add_argument("--keep-clarify", action="store_true", default=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    blend: list[dict] = []
    manifest: dict[str, int] = {}

    # --- harvest from the source-tagged base blend ---
    base_rows = _by_source(_load(args.base_blend))

    # single-turn base: external corpus (from-BASE runs) or harvested from base-blend.
    if args.singleturn_file:
        exp4 = _load(args.singleturn_file)
        for r in exp4:
            r["source_dataset"] = "exp4_base"
    else:
        exp4 = base_rows.get("exp4_base", [])
    rng.shuffle(exp4)
    exp4 = exp4[: args.base_target]
    blend += exp4
    manifest["exp4_base"] = len(exp4)

    for src in ("abstain", "clarify"):
        rows = base_rows.get(src, [])
        blend += rows
        manifest[f"{src}_v3"] = len(rows)

    # --- new executor-grounded recovery (multi-backend + capped GFS) ---
    rec: list[dict] = []
    for f in [p for p in args.recovery.split(",") if p]:
        rows = _load(f)
        for r in rows:
            r.setdefault("source_dataset", "recovery_exec")
        rec += rows
    rng.shuffle(rec)
    if args.recovery_target:
        rec = rec[: args.recovery_target]
    blend += rec
    manifest["recovery_exec"] = len(rec)

    # --- new multi-backend abstain (miss_func / miss_param) ---
    abst: list[dict] = []
    for f in [p for p in args.abstain_new.split(",") if p]:
        rows = _load(f)
        for r in rows:
            r["source_dataset"] = "abstain_exec"
        abst += rows
    blend += abst
    manifest["abstain_exec"] = len(abst)

    rng.shuffle(blend)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in blend:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest_path = out.with_suffix(out.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(
        {"sources": manifest, "total": len(blend), "base_blend": args.base_blend,
         "recovery_files": args.recovery, "abstain_new_files": args.abstain_new,
         "seed": args.seed}, indent=2))

    print(f"EXP6 blend: {len(blend)} rows -> {out}")
    for k, v in manifest.items():
        print(f"  {k:16s} {v}")
    print(f"manifest: {manifest_path}")


if __name__ == "__main__":
    main()
