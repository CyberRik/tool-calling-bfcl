"""Dataset diagnostics and visualization helpers for ToolACE_HighValue splits."""

from __future__ import annotations

import json
import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any

from .splitter import SplitResult


@dataclass(frozen=True)
class SplitDivergence:
    tus_jsd: float
    curriculum_tier_jsd: float
    subset_type_jsd: float
    tool_family_jsd: float
    fingerprint_family_leakage_count: int
    schema_overlap_count: int


@dataclass(frozen=True)
class LongContextAudit:
    n_gt_2048: int
    n_gt_4096: int
    mean_rid_long_context: float
    mean_esd_long_context: float
    truncation_risk_estimate: float
    warnings: list[str]


@dataclass(frozen=True)
class CurriculumAudit:
    tier_counts: dict[str, int]
    enough_tier1_warmup: bool
    enough_tier2_chaining: bool
    enough_tier34_advanced: bool
    tus_monotonic_across_tiers: bool
    subset_diversity_per_tier: dict[str, int]
    warnings: list[str]


@dataclass(frozen=True)
class RepresentativeSamples:
    highest_tus_examples: list[dict[str, Any]]
    lowest_tus_examples: list[dict[str, Any]]
    best_chained_dependency_examples: list[dict[str, Any]]
    best_clarification_flow_examples: list[dict[str, Any]]
    highest_context_pressure_examples: list[dict[str, Any]]
    by_subset_tier_bucket: dict[str, list[dict[str, Any]]]


@dataclass(frozen=True)
class DatasetReport:
    core_counts: dict[str, Any]
    structural_metrics: dict[str, Any]
    behavioral_flags: dict[str, float]
    split_quality: dict[str, Any]
    long_context_audit: LongContextAudit
    curriculum_audit: CurriculumAudit
    representative_samples: RepresentativeSamples

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rows_from_split_result(split_result: SplitResult | dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    if isinstance(split_result, SplitResult):
        return {
            "train": split_result.train,
            "val": split_result.val,
            "test": split_result.test,
            "quarantine": split_result.quarantine,
        }
    return {
        "train": list(split_result.get("train") or []),
        "val": list(split_result.get("val") or []),
        "test": list(split_result.get("test") or []),
        "quarantine": list(split_result.get("quarantine") or []),
    }


def _all_non_quarantine(rows: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    return rows["train"] + rows["val"] + rows["test"]


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(statistics.median(values))


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _percentiles(values: list[float], ps: list[int]) -> dict[str, float]:
    if not values:
        return {f"p{p}": 0.0 for p in ps}
    s = sorted(values)
    out: dict[str, float] = {}
    for p in ps:
        idx = (len(s) - 1) * (p / 100.0)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            out[f"p{p}"] = float(s[lo])
        else:
            frac = idx - lo
            out[f"p{p}"] = float(s[lo] + frac * (s[hi] - s[lo]))
    return out


def _dist(rows: list[dict[str, Any]], key: str) -> Counter[str]:
    c: Counter[str] = Counter()
    for r in rows:
        c[str((r.get("analysis") or {}).get(key) or "unknown")] += 1
    return c


def _tool_family_dist(rows: list[dict[str, Any]]) -> Counter[str]:
    c: Counter[str] = Counter()
    for r in rows:
        for fam in (r.get("fingerprint") or {}).get("tool_families") or []:
            c[str(fam)] += 1
    return c


def _prob(dist: Counter[str], support: set[str]) -> dict[str, float]:
    total = sum(dist.values())
    if total <= 0:
        return {k: 0.0 for k in support}
    return {k: float(dist.get(k, 0) / total) for k in support}


def _jsd(a: Counter[str], b: Counter[str]) -> float:
    support = set(a.keys()) | set(b.keys())
    pa = _prob(a, support)
    pb = _prob(b, support)
    m = {k: 0.5 * (pa[k] + pb[k]) for k in support}

    def _kld(p: dict[str, float], q: dict[str, float]) -> float:
        out = 0.0
        for k, pv in p.items():
            if pv <= 0:
                continue
            qv = max(q.get(k, 0.0), 1e-12)
            out += pv * math.log2(pv / qv)
        return out

    return 0.5 * _kld(pa, m) + 0.5 * _kld(pb, m)


def _tus_bins(rows: list[dict[str, Any]]) -> Counter[str]:
    c: Counter[str] = Counter()
    for r in rows:
        tus = float((r.get("analysis") or {}).get("trajectory_utility_score") or 0.0)
        if tus < 0.30:
            c["low"] += 1
        elif tus < 0.60:
            c["mid"] += 1
        else:
            c["high"] += 1
    return c


def _split_divergence(train: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> SplitDivergence:
    train_fp = {str((r.get("fingerprint") or {}).get("family_key") or "") for r in train}
    eval_fp = {str((r.get("fingerprint") or {}).get("family_key") or "") for r in eval_rows}
    fp_leak = len((train_fp & eval_fp) - {""})

    train_schema = {str((r.get("fingerprint") or {}).get("param_schema_signature") or "") for r in train}
    eval_schema = {str((r.get("fingerprint") or {}).get("param_schema_signature") or "") for r in eval_rows}
    schema_overlap = len((train_schema & eval_schema) - {"", "none"})

    return SplitDivergence(
        tus_jsd=_jsd(_tus_bins(train), _tus_bins(eval_rows)),
        curriculum_tier_jsd=_jsd(_dist(train, "curriculum_tier"), _dist(eval_rows, "curriculum_tier")),
        subset_type_jsd=_jsd(_dist(train, "subset_type"), _dist(eval_rows, "subset_type")),
        tool_family_jsd=_jsd(_tool_family_dist(train), _tool_family_dist(eval_rows)),
        fingerprint_family_leakage_count=fp_leak,
        schema_overlap_count=schema_overlap,
    )


def audit_long_context_signal(split_result: SplitResult | dict[str, Any]) -> LongContextAudit:
    rows = _rows_from_split_result(split_result)
    all_rows = _all_non_quarantine(rows)

    tok = [int((r.get("analysis") or {}).get("estimated_tokens") or 0) for r in all_rows]
    rid = [float((r.get("analysis") or {}).get("reinjection_density") or 0.0) for r in all_rows]
    esd = [float((r.get("analysis") or {}).get("esd") or 0.0) for r in all_rows]
    long_rows = [
        r
        for r in all_rows
        if int((r.get("analysis") or {}).get("estimated_tokens") or 0) > 2048
    ]
    very_long_rows = [
        r
        for r in all_rows
        if int((r.get("analysis") or {}).get("estimated_tokens") or 0) > 4096
    ]

    long_rid = [float((r.get("analysis") or {}).get("reinjection_density") or 0.0) for r in long_rows]
    long_esd = [float((r.get("analysis") or {}).get("esd") or 0.0) for r in long_rows]

    warnings: list[str] = []
    mean_long_esd = _mean(long_esd)
    if mean_long_esd < 0.4:
        warnings.append("mean_long_context_esd < 0.4: long-context continuation supervision is weak")

    # Heuristic truncation risk estimate:
    # high if large token tail and low ESD, scaled to [0, 1].
    tail_share = (len(very_long_rows) / max(1, len(all_rows)))
    avg_tok = _mean([float(t) for t in tok])
    esd_penalty = max(0.0, 0.5 - mean_long_esd) * 2.0
    tok_pressure = min(1.0, avg_tok / 4096.0)
    truncation_risk = min(1.0, 0.45 * tail_share + 0.35 * tok_pressure + 0.20 * esd_penalty)

    return LongContextAudit(
        n_gt_2048=len(long_rows),
        n_gt_4096=len(very_long_rows),
        mean_rid_long_context=_mean(long_rid),
        mean_esd_long_context=mean_long_esd,
        truncation_risk_estimate=float(round(truncation_risk, 4)),
        warnings=warnings,
    )


def audit_curriculum_progression(split_result: SplitResult | dict[str, Any]) -> CurriculumAudit:
    rows = _rows_from_split_result(split_result)
    all_rows = _all_non_quarantine(rows)
    n = len(all_rows)
    tier_counts = _dist(all_rows, "curriculum_tier")

    # Heuristic minimum capacities by stage
    enough_t1 = int(tier_counts.get("1", 0)) >= max(50, int(0.10 * n))
    enough_t2 = int(tier_counts.get("2", 0)) >= max(50, int(0.08 * n))
    enough_t34 = (int(tier_counts.get("3", 0)) + int(tier_counts.get("4", 0))) >= max(30, int(0.05 * n))

    tier_tus: dict[str, list[float]] = defaultdict(list)
    tier_subset: dict[str, set[str]] = defaultdict(set)
    for r in all_rows:
        a = r.get("analysis") or {}
        tier = str(a.get("curriculum_tier") or "0")
        tier_tus[tier].append(float(a.get("trajectory_utility_score") or 0.0))
        tier_subset[tier].add(str(a.get("subset_type") or "unknown"))

    mean_by_tier = {k: _mean(v) for k, v in tier_tus.items()}
    ordered_tiers = [t for t in ("1", "2", "3", "4") if t in mean_by_tier]
    monotonic = True
    for i in range(1, len(ordered_tiers)):
        prev_t = ordered_tiers[i - 1]
        cur_t = ordered_tiers[i]
        if mean_by_tier[cur_t] + 1e-8 < mean_by_tier[prev_t]:
            monotonic = False
            break

    subset_div = {tier: len(vals) for tier, vals in tier_subset.items()}
    warnings: list[str] = []
    if not enough_t1:
        warnings.append("Tier 1 warmup is underpowered")
    if not enough_t2:
        warnings.append("Tier 2 chaining phase is underpowered")
    if not enough_t34:
        warnings.append("Tier 3/4 advanced phase is underpowered")
    if not monotonic:
        warnings.append("TUS monotonicity across tiers is violated")
    for tier, diversity in subset_div.items():
        if tier in {"1", "2", "3", "4"} and diversity < 2:
            warnings.append(f"Tier {tier} subset diversity is low")

    return CurriculumAudit(
        tier_counts={k: int(v) for k, v in tier_counts.items()},
        enough_tier1_warmup=enough_t1,
        enough_tier2_chaining=enough_t2,
        enough_tier34_advanced=enough_t34,
        tus_monotonic_across_tiers=monotonic,
        subset_diversity_per_tier=subset_div,
        warnings=warnings,
    )


def sample_representative_trajectories(
    split_result: SplitResult | dict[str, Any],
    k: int = 5,
    seed: int = 1234,
) -> RepresentativeSamples:
    rows = _rows_from_split_result(split_result)
    all_rows = _all_non_quarantine(rows)
    rng = random.Random(seed)

    def _sample_view(r: dict[str, Any]) -> dict[str, Any]:
        a = r.get("analysis") or {}
        return {
            "source_row_hash": a.get("source_row_hash"),
            "subset_type": a.get("subset_type"),
            "curriculum_tier": a.get("curriculum_tier"),
            "trajectory_utility_score": a.get("trajectory_utility_score"),
            "estimated_tokens": a.get("estimated_tokens"),
            "context_pressure": a.get("context_pressure"),
            "tool_families": (r.get("fingerprint") or {}).get("tool_families") or [],
            "messages_preview": [
                {
                    "role": m.get("role"),
                    "content": (str(m.get("content") or "")[:140] if m.get("content") else ""),
                    "n_tool_calls": len(m.get("tool_calls") or []),
                }
                for m in (r.get("messages") or [])[:4]
            ],
            "split": r.get("split"),
        }

    # Stable random tie-break to keep sampling deterministic under a fixed seed.
    with_tie = [(rng.random(), r) for r in all_rows]
    sorted_tus = [
        r
        for _, r in sorted(
            with_tie,
            key=lambda t: (
                float((t[1].get("analysis") or {}).get("trajectory_utility_score") or 0.0),
                t[0],
            ),
        )
    ]
    highest = [_sample_view(r) for r in sorted_tus[-k:][::-1]]
    lowest = [_sample_view(r) for r in sorted_tus[:k]]

    chain = [
        r
        for r in all_rows
        if str((r.get("analysis") or {}).get("subset_type") or "") == "chained_dependency"
    ]
    chain = sorted(chain, key=lambda r: float((r.get("analysis") or {}).get("trajectory_utility_score") or 0.0), reverse=True)

    clar = [
        r
        for r in all_rows
        if str((r.get("analysis") or {}).get("subset_type") or "") == "clarification_flow"
    ]
    clar = sorted(clar, key=lambda r: float((r.get("analysis") or {}).get("trajectory_utility_score") or 0.0), reverse=True)

    ctx = sorted(
        all_rows,
        key=lambda r: (
            int((r.get("analysis") or {}).get("estimated_tokens") or 0),
            float((r.get("analysis") or {}).get("cpi") or 0.0),
        ),
        reverse=True,
    )

    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        a = r.get("analysis") or {}
        subset = str(a.get("subset_type") or "unknown")
        tier = str(a.get("curriculum_tier") or "0")
        tus = float(a.get("trajectory_utility_score") or 0.0)
        bucket = "low" if tus < 0.30 else ("mid" if tus < 0.60 else "high")
        key = f"{subset}|tier{tier}|{bucket}"
        if len(by_bucket[key]) < k:
            by_bucket[key].append(_sample_view(r))

    return RepresentativeSamples(
        highest_tus_examples=highest,
        lowest_tus_examples=lowest,
        best_chained_dependency_examples=[_sample_view(r) for r in chain[:k]],
        best_clarification_flow_examples=[_sample_view(r) for r in clar[:k]],
        highest_context_pressure_examples=[_sample_view(r) for r in ctx[:k]],
        by_subset_tier_bucket=dict(by_bucket),
    )


def generate_dataset_report(split_result: SplitResult | dict[str, Any]) -> DatasetReport:
    rows = _rows_from_split_result(split_result)
    all_rows = _all_non_quarantine(rows)
    passing_rows = [
        r
        for r in all_rows
        if bool((r.get("analysis") or {}).get("hard_criteria_passed"))
    ]

    fingerprint_families = {
        str((r.get("fingerprint") or {}).get("family_key") or "")
        for r in all_rows
    } - {""}
    tool_families = {
        str(f)
        for r in all_rows
        for f in ((r.get("fingerprint") or {}).get("tool_families") or [])
        if f
    }
    subset_types = {
        str((r.get("analysis") or {}).get("subset_type") or "unknown")
        for r in all_rows
    }

    depth = [float((r.get("analysis") or {}).get("trajectory_depth") or 0) for r in all_rows]
    rid = [float((r.get("analysis") or {}).get("reinjection_density") or 0.0) for r in all_rows]
    esd = [float((r.get("analysis") or {}).get("esd") or 0.0) for r in all_rows]
    tus = [float((r.get("analysis") or {}).get("trajectory_utility_score") or 0.0) for r in all_rows]

    def _flag_pct(flag: str) -> float:
        return 100.0 * sum(1 for r in all_rows if bool((r.get("analysis") or {}).get(flag))) / max(1, len(all_rows))

    eval_rows = rows["val"] + rows["test"]
    split_div = _split_divergence(rows["train"], eval_rows)
    split_quality = {
        "train_vs_eval": asdict(split_div),
        "train_size": len(rows["train"]),
        "val_size": len(rows["val"]),
        "test_size": len(rows["test"]),
    }

    long_context = audit_long_context_signal(split_result)
    curriculum = audit_curriculum_progression(split_result)
    reps = sample_representative_trajectories(split_result, seed=1234)

    return DatasetReport(
        core_counts={
            "total_trajectories": len(all_rows) + len(rows["quarantine"]),
            "passing_trajectories": len(passing_rows),
            "quarantined_trajectories": len(rows["quarantine"]),
            "train_size": len(rows["train"]),
            "val_size": len(rows["val"]),
            "test_size": len(rows["test"]),
            "unique_fingerprint_families": len(fingerprint_families),
            "unique_tool_families": len(tool_families),
            "unique_subset_types": len(subset_types),
        },
        structural_metrics={
            "trajectory_depth": {"mean": _mean(depth), "median": _median(depth)},
            "reinjection_density": {"mean": _mean(rid), "median": _median(rid)},
            "esd": {"mean": _mean(esd), "median": _median(esd)},
            "tus": {"mean": _mean(tus), "median": _median(tus)},
            "tus_percentiles": _percentiles(tus, [10, 25, 50, 75, 90, 95, 99]),
            "curriculum_tier_distribution": dict(_dist(all_rows, "curriculum_tier")),
            "subset_type_distribution": dict(_dist(all_rows, "subset_type")),
        },
        behavioral_flags={
            "has_chained_call_pct": _flag_pct("has_chained_call"),
            "has_state_reuse_pct": _flag_pct("has_state_reuse"),
            "has_error_recovery_pct": _flag_pct("has_error_recovery"),
            "has_clarification_pct": _flag_pct("has_clarification"),
            "has_parallel_calls_pct": _flag_pct("has_parallel_calls"),
            "has_delayed_constraint_pct": _flag_pct("has_delayed_constraint"),
            "has_long_context_pct": _flag_pct("has_long_context"),
        },
        split_quality=split_quality,
        long_context_audit=long_context,
        curriculum_audit=curriculum,
        representative_samples=reps,
    )


def report_to_markdown(report: DatasetReport) -> str:
    """Render DatasetReport to a human-readable markdown note."""
    r = report.as_dict()
    core = r["core_counts"]
    sm = r["structural_metrics"]
    bf = r["behavioral_flags"]
    sq = r["split_quality"]["train_vs_eval"]
    lc = r["long_context_audit"]
    ca = r["curriculum_audit"]

    def _table(rows: list[tuple[str, Any]]) -> str:
        lines = ["| Metric | Value |", "|---|---|"]
        for k, v in rows:
            lines.append(f"| {k} | {v} |")
        return "\n".join(lines)

    def _hist(counter: dict[str, Any], width: int = 28) -> str:
        total = sum(int(v) for v in counter.values()) or 1
        lines: list[str] = []
        for k, v in sorted(counter.items(), key=lambda kv: str(kv[0])):
            n = int(v)
            bar = "#" * int(round(width * (n / total)))
            lines.append(f"- `{k}` {n:>5} |{bar}")
        return "\n".join(lines)

    md: list[str] = []
    md.append("# ToolACE HighValue Dataset Diagnostics")
    md.append("")
    md.append("## Core Counts")
    md.append(
        _table(
            [
                ("Total trajectories", core["total_trajectories"]),
                ("Passing trajectories", core["passing_trajectories"]),
                ("Quarantined trajectories", core["quarantined_trajectories"]),
                ("Train / Val / Test", f'{core["train_size"]} / {core["val_size"]} / {core["test_size"]}'),
                ("Unique fingerprint families", core["unique_fingerprint_families"]),
                ("Unique tool families", core["unique_tool_families"]),
                ("Unique subset_types", core["unique_subset_types"]),
            ]
        )
    )
    md.append("")
    md.append("## Structural Metrics")
    md.append(
        _table(
            [
                ("Mean / Median depth", f'{sm["trajectory_depth"]["mean"]:.3f} / {sm["trajectory_depth"]["median"]:.3f}'),
                ("Mean / Median RID", f'{sm["reinjection_density"]["mean"]:.3f} / {sm["reinjection_density"]["median"]:.3f}'),
                ("Mean / Median ESD", f'{sm["esd"]["mean"]:.3f} / {sm["esd"]["median"]:.3f}'),
                ("Mean / Median TUS", f'{sm["tus"]["mean"]:.3f} / {sm["tus"]["median"]:.3f}'),
                ("TUS p90 / p95 / p99", f'{sm["tus_percentiles"]["p90"]:.3f} / {sm["tus_percentiles"]["p95"]:.3f} / {sm["tus_percentiles"]["p99"]:.3f}'),
            ]
        )
    )
    md.append("")
    md.append("### Curriculum Tier Distribution")
    md.append(_hist(sm["curriculum_tier_distribution"]))
    md.append("")
    md.append("### Subset Type Distribution")
    md.append(_hist(sm["subset_type_distribution"]))
    md.append("")
    md.append("## Behavioral Flags")
    md.append(
        _table(
            [(k.replace("_pct", "").replace("_", " "), f"{v:.2f}%") for k, v in bf.items()]
        )
    )
    md.append("")
    md.append("## Split Quality (Train vs Eval)")
    md.append(
        _table(
            [
                ("TUS distribution divergence (JSD)", f'{sq["tus_jsd"]:.4f}'),
                ("Curriculum tier divergence (JSD)", f'{sq["curriculum_tier_jsd"]:.4f}'),
                ("Subset type divergence (JSD)", f'{sq["subset_type_jsd"]:.4f}'),
                ("Tool family divergence (JSD)", f'{sq["tool_family_jsd"]:.4f}'),
                ("Fingerprint family leakage count", sq["fingerprint_family_leakage_count"]),
                ("Schema overlap count", sq["schema_overlap_count"]),
            ]
        )
    )
    md.append("")
    md.append("## Long Context Audit")
    md.append(
        _table(
            [
                ("Trajectories >2048 tokens", lc["n_gt_2048"]),
                ("Trajectories >4096 tokens", lc["n_gt_4096"]),
                ("Mean RID (long subset)", f'{lc["mean_rid_long_context"]:.3f}'),
                ("Mean ESD (long subset)", f'{lc["mean_esd_long_context"]:.3f}'),
                ("Truncation risk estimate", f'{lc["truncation_risk_estimate"]:.3f}'),
            ]
        )
    )
    if lc["warnings"]:
        md.append("")
        md.append("Warnings:")
        for w in lc["warnings"]:
            md.append(f"- {w}")
    md.append("")
    md.append("## Curriculum Readiness Audit")
    md.append(
        _table(
            [
                ("Enough Tier 1 warmup", ca["enough_tier1_warmup"]),
                ("Enough Tier 2 chaining", ca["enough_tier2_chaining"]),
                ("Enough Tier 3/4 advanced", ca["enough_tier34_advanced"]),
                ("TUS monotonic across tiers", ca["tus_monotonic_across_tiers"]),
            ]
        )
    )
    md.append("")
    md.append("Tier counts:")
    md.append(_hist(ca["tier_counts"]))
    md.append("")
    if ca["warnings"]:
        md.append("Warnings:")
        for w in ca["warnings"]:
            md.append(f"- {w}")
    md.append("")
    md.append("## Representative Examples")
    md.append("- Highest TUS examples: see `representative_samples.highest_tus_examples` in JSON report")
    md.append("- Lowest TUS examples: see `representative_samples.lowest_tus_examples` in JSON report")
    md.append("- Best chained_dependency examples: see JSON report")
    md.append("- Best clarification_flow examples: see JSON report")
    md.append("- Highest context-pressure examples: see JSON report")
    return "\n".join(md) + "\n"


def save_report_files(report: DatasetReport, json_path: str, md_path: str) -> None:
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report.as_dict(), f, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(report_to_markdown(report))
