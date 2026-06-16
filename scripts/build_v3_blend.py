"""Build the EXP5 v3 "moderate" blend with STRATIFIED, auditable downsampling.

WHY STRATIFIED (not random.sample)
----------------------------------
exp4_base_30k carries no provenance tag, but it is NOT homogeneous: its value to
BFCL lives in a few thin behavioral strata that a blind 30k->20k random cut would
let drift (sampling variance) -- most importantly the ~3.7% text/abstain-target
rows (irrelevance / miss_func signal) and the ~1% multi-turn rows. We therefore
stratify base on a compact BFCL-relevant key and take each stratum proportionally
(largest-remainder rounding to hit the exact target), so every behavior survives
at its original share. clarify/abstain are structurally homogeneous (verified) so
a seeded proportional draw is sufficient; we still stratify them on user_turns.

Every emitted row is tagged with `source_dataset` so the downstream
prepare_exp5_blend pre-pass and any future audit can break down by source. The
manifest records per-source counts AND the per-stratum before/after for base, so
the downsample is fully auditable.

    python scripts/build_v3_blend.py
"""
from __future__ import annotations
import argparse
import collections
import json
import math
import random
from pathlib import Path

DATA = Path("data/train/processed")

# Target recipe (user-confirmed "Moderate"): base 20k + TM 20k + clarify 2k + abstain 1.5k
SOURCES = {
    "exp4_base": {"file": DATA / "exp4_base_30k.jsonl", "target": 20000, "strat": "base"},
    "toolmind":  {"file": DATA / "toolmind_recovery_20k.jsonl", "target": 20000, "strat": "all"},
    "clarify":   {"file": DATA / "synthetic_multiturn_clarify.jsonl", "target": 2000, "strat": "uturns"},
    "abstain":   {"file": DATA / "synthetic_multiturn_abstain.jsonl", "target": 1500, "strat": "uturns"},
}


def load(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def base_key(r: dict) -> str:
    """Compact BFCL-relevant stratification key for base rows."""
    msgs = r["messages"]
    calls = sum(len(m.get("tool_calls") or []) for m in msgs)
    asst = [m for m in msgs if m.get("role") == "assistant"]
    fc = len(asst[-1].get("tool_calls") or []) if asst else 0
    multi = any(m.get("role") == "tool" for m in msgs)
    final = "text" if fc == 0 else ("single" if fc == 1 else "parallel")
    cbkt = "0" if calls == 0 else "1" if calls == 1 else "2" if calls == 2 else "3-4" if calls <= 4 else "5+"
    return f"final={final}|calls={cbkt}|multi={int(multi)}"


def uturns_key(r: dict) -> str:
    return f"uturns={sum(1 for m in r['messages'] if m.get('role') == 'user')}"


def stratified_sample(rows: list[dict], target: int, keyfn, rng: random.Random):
    """Proportional allocation per stratum with largest-remainder rounding."""
    strata: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        strata[keyfn(r)].append(r)
    n = len(rows)
    # ideal real-valued quota per stratum
    quotas = {k: len(v) * target / n for k, v in strata.items()}
    alloc = {k: int(math.floor(q)) for k, q in quotas.items()}
    # distribute the remainder by largest fractional part
    short = target - sum(alloc.values())
    rema = sorted(strata, key=lambda k: quotas[k] - alloc[k], reverse=True)
    for k in rema[:short]:
        alloc[k] += 1
    chosen, report = [], {}
    for k, group in strata.items():
        take = min(alloc[k], len(group))
        rng.shuffle(group)
        chosen.extend(group[:take])
        report[k] = {"available": len(group), "taken": take,
                     "orig_pct": round(100 * len(group) / n, 2),
                     "taken_pct": round(100 * take / target, 2)}
    rng.shuffle(chosen)
    return chosen, report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA / "exp5_blend_v3_moderate.jsonl"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    blend, manifest_sources, strat_reports = [], {}, {}
    for name, cfg in SOURCES.items():
        rows = load(cfg["file"])
        if cfg["strat"] == "all" or cfg["target"] >= len(rows):
            picked = rows[:cfg["target"]]
            rng.shuffle(picked)
        elif cfg["strat"] == "base":
            picked, strat_reports["exp4_base"] = stratified_sample(rows, cfg["target"], base_key, rng)
        else:  # uturns
            picked, strat_reports[name] = stratified_sample(rows, cfg["target"], uturns_key, rng)
        for r in picked:
            r["source_dataset"] = name  # tag for downstream audit (TM already 'toolmind')
        blend.extend(picked)
        manifest_sources[name] = {"available": len(rows), "taken": len(picked)}
        print(f"  {name:12s}: {len(rows):6d} -> {len(picked):6d}")

    rng.shuffle(blend)
    out = Path(args.out)
    with open(out, "w", encoding="utf-8") as f:
        for r in blend:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "recipe": "v3_moderate_stratified",
        "seed": args.seed,
        "sources": manifest_sources,
        "total_rows": len(blend),
        "output": str(out),
        "stratified_downsample_report": strat_reports,
        "notes": "Stratified base downsample preserves BFCL behavior shares "
                 "(esp. ~3.7% text/abstain target, ~1% multi-turn). 100% recovery "
                 "gold in TM, no stoploop. All rows tagged source_dataset.",
    }
    with open(str(out) + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n  total: {len(blend)} rows -> {out}")
    print(f"  manifest: {out}.manifest.json")


if __name__ == "__main__":
    main()
