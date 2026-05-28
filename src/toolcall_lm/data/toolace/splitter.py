"""Cluster-aware ToolACE split engine with leakage and purity checks."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .dedup import (
    OverlapResult,
    TrajectoryFingerprint,
    compute_trajectory_fingerprint,
    detect_bfcl_overlap,
)


SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class SplitLeakageReport:
    exact_hash_overlap: int
    fingerprint_overlap: int
    near_duplicate_role_overlap: int
    identical_param_schema_overlap: int
    bfcl_quarantine_in_eval: int
    leaks: list[str]


@dataclass(frozen=True)
class SplitResult:
    train: list[dict[str, Any]]
    val: list[dict[str, Any]]
    test: list[dict[str, Any]]
    quarantine: list[dict[str, Any]]
    stats: dict[str, Any]
    purity_report: SplitLeakageReport


def _validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    s = train_ratio + val_ratio + test_ratio
    if abs(s - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio}+{val_ratio}+{test_ratio}={s}"
        )
    if min(train_ratio, val_ratio, test_ratio) <= 0:
        raise ValueError("All split ratios must be > 0.")


def _bin_tus(value: float) -> str:
    if value < 0.30:
        return "low"
    if value < 0.60:
        return "mid"
    return "high"


def _cluster_key(fp: TrajectoryFingerprint, analysis: dict[str, Any]) -> str:
    tier = int(analysis.get("curriculum_tier") or 0)
    # Cluster key should preserve workflow families and stratification dimensions.
    return "|".join(
        [
            fp.family_key,  # strongest boundary: no crossing this key
            fp.subset_type,
            str(tier),
            ",".join(fp.tool_families) if fp.tool_families else "none",
        ]
    )


def _split_size_targets(n: int, train_ratio: float, val_ratio: float) -> dict[str, int]:
    train_n = int(round(n * train_ratio))
    val_n = int(round(n * val_ratio))
    test_n = max(0, n - train_n - val_n)
    return {"train": train_n, "val": val_n, "test": test_n}


def _dist_counter(rows: list[dict[str, Any]], key: str) -> Counter[str]:
    c: Counter[str] = Counter()
    for r in rows:
        c[str((r.get("analysis") or {}).get(key) or "unknown")] += 1
    return c


def _tus_bins(rows: list[dict[str, Any]]) -> Counter[str]:
    c: Counter[str] = Counter()
    for r in rows:
        a = r.get("analysis") or {}
        c[_bin_tus(float(a.get("trajectory_utility_score") or 0.0))] += 1
    return c


def _expected_dist(total_dist: Counter[str], ratio: float) -> dict[str, float]:
    total = sum(total_dist.values()) or 1
    return {k: ratio * v / total for k, v in total_dist.items()}


def _score_assignment(
    split_name: str,
    split_rows: list[dict[str, Any]],
    candidate_cluster: list[dict[str, Any]],
    targets: dict[str, int],
    total_subset_dist: Counter[str],
    total_tier_dist: Counter[str],
) -> float:
    # Lower score is better.
    current_n = len(split_rows)
    target_n = targets[split_name]
    size_penalty = abs((current_n + len(candidate_cluster)) - target_n) / max(1, target_n)

    # Distribution penalties
    merged = split_rows + candidate_cluster
    subset_dist = _dist_counter(merged, "subset_type")
    tier_dist = _dist_counter(merged, "curriculum_tier")
    tus_dist = _tus_bins(merged)

    subset_penalty = 0.0
    tier_penalty = 0.0
    tus_penalty = 0.0

    for k, expected in _expected_dist(total_subset_dist, targets[split_name] / max(1, sum(targets.values()))).items():
        observed = subset_dist[k] / max(1, len(merged))
        subset_penalty += abs(observed - expected)
    for k, expected in _expected_dist(total_tier_dist, targets[split_name] / max(1, sum(targets.values()))).items():
        observed = tier_dist[k] / max(1, len(merged))
        tier_penalty += abs(observed - expected)

    for k in ("low", "mid", "high"):
        global_prop = sum(1 for _ in merged)  # avoid zero division by referencing merged size
        del global_prop
        # approximate TUS preservation by balancing bins towards target fraction
        observed = tus_dist[k] / max(1, len(merged))
        # heuristic expected around 1/3 if unknown; this remains softly weighted
        tus_penalty += abs(observed - (1 / 3))

    return 2.0 * size_penalty + 1.5 * subset_penalty + 1.2 * tier_penalty + 0.4 * tus_penalty


def split_trajectories(
    trajectories: list[dict[str, Any]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int = 1234,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Cluster-aware split that prevents fingerprint-family crossing."""
    _validate_ratios(train_ratio, val_ratio, test_ratio)

    rng = random.Random(seed)
    targets = _split_size_targets(len(trajectories), train_ratio, val_ratio)

    # Build strict clusters: same family key cannot cross splits.
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in trajectories:
        fp: TrajectoryFingerprint = row["fingerprint_obj"]
        analysis = row.get("analysis") or {}
        key = _cluster_key(fp, analysis)
        clusters[key].append(row)

    cluster_list = list(clusters.values())
    rng.shuffle(cluster_list)
    cluster_list.sort(key=len, reverse=True)

    total_subset_dist = _dist_counter(trajectories, "subset_type")
    total_tier_dist = _dist_counter(trajectories, "curriculum_tier")

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for cluster in cluster_list:
        scores = {
            s: _score_assignment(
                s,
                splits[s],
                cluster,
                targets,
                total_subset_dist,
                total_tier_dist,
            )
            for s in SPLIT_NAMES
        }
        best = min(scores, key=scores.get)
        splits[best].extend(cluster)

    stats = {
        "targets": targets,
        "actual_sizes": {k: len(v) for k, v in splits.items()},
        "subset_type_distribution": {k: dict(_dist_counter(v, "subset_type")) for k, v in splits.items()},
        "curriculum_tier_distribution": {k: dict(_dist_counter(v, "curriculum_tier")) for k, v in splits.items()},
        "tus_bins": {k: dict(_tus_bins(v)) for k, v in splits.items()},
        "n_clusters": len(cluster_list),
    }

    return splits["train"], splits["val"], splits["test"], stats


def validate_split_purity(
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    test: list[dict[str, Any]],
) -> SplitLeakageReport:
    """Validate eval purity across train/val/test."""
    eval_rows = val + test
    leaks: list[str] = []

    train_hashes = {str((r.get("analysis") or {}).get("source_row_hash") or "") for r in train}
    eval_hashes = {str((r.get("analysis") or {}).get("source_row_hash") or "") for r in eval_rows}
    exact_hash_overlap = len((train_hashes & eval_hashes) - {""})
    if exact_hash_overlap:
        leaks.append(f"Exact row-hash overlap found: {exact_hash_overlap}")

    train_fps = {str((r.get("fingerprint") or {}).get("family_key") or "") for r in train}
    eval_fps = {str((r.get("fingerprint") or {}).get("family_key") or "") for r in eval_rows}
    fingerprint_overlap = len((train_fps & eval_fps) - {""})
    if fingerprint_overlap:
        leaks.append(f"Fingerprint family overlap found: {fingerprint_overlap}")

    # Near-duplicate role sequence overlap (exact role sequence proxy)
    train_roles = {str((r.get("fingerprint") or {}).get("role_sequence") or "") for r in train}
    eval_roles = {str((r.get("fingerprint") or {}).get("role_sequence") or "") for r in eval_rows}
    near_duplicate_role_overlap = len((train_roles & eval_roles) - {""})
    if near_duplicate_role_overlap:
        leaks.append(f"Near-duplicate role-sequence overlap found: {near_duplicate_role_overlap}")

    # Identical parameter schema overlap
    train_params = {str((r.get("fingerprint") or {}).get("param_schema_signature") or "") for r in train}
    eval_params = {str((r.get("fingerprint") or {}).get("param_schema_signature") or "") for r in eval_rows}
    identical_param_schema_overlap = len((train_params & eval_params) - {"", "none"})
    if identical_param_schema_overlap:
        leaks.append(
            f"Identical parameter-schema signatures across train/eval: {identical_param_schema_overlap}"
        )

    bfcl_quarantine_in_eval = sum(
        1
        for r in eval_rows
        if bool((r.get("overlap") or {}).get("quarantine"))
    )
    if bfcl_quarantine_in_eval:
        leaks.append(f"BFCL quarantine rows leaked into eval: {bfcl_quarantine_in_eval}")

    return SplitLeakageReport(
        exact_hash_overlap=exact_hash_overlap,
        fingerprint_overlap=fingerprint_overlap,
        near_duplicate_role_overlap=near_duplicate_role_overlap,
        identical_param_schema_overlap=identical_param_schema_overlap,
        bfcl_quarantine_in_eval=bfcl_quarantine_in_eval,
        leaks=leaks,
    )


def run_contamination_aware_split(
    trajectories: list[dict[str, Any]],
    bfcl_queries: list[str],
    bfcl_tools: list[str],
    train_ratio: float = 0.90,
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    semantic_threshold: float = 0.72,
    seed: int = 1234,
) -> SplitResult:
    """Full pipeline:
    1) BFCL overlap detection
    2) fingerprint attachment
    3) quarantine extraction
    4) cluster-aware splitting
    5) purity validation
    """
    enriched: list[dict[str, Any]] = []
    quarantine: list[dict[str, Any]] = []

    for row in trajectories:
        fp = compute_trajectory_fingerprint(row)
        overlap: OverlapResult = detect_bfcl_overlap(
            trajectory=row,
            bfcl_queries=bfcl_queries,
            bfcl_tools=bfcl_tools,
            semantic_threshold=semantic_threshold,
        )

        out_row = dict(row)
        out_row["fingerprint_obj"] = fp
        out_row["fingerprint"] = fp.as_dict()
        out_row["overlap"] = {
            "overlap_score": overlap.overlap_score,
            "overlap_types": overlap.overlap_types,
            "quarantine": overlap.quarantine,
        }

        if overlap.quarantine:
            out_row["split"] = "quarantine"
            quarantine.append(out_row)
        else:
            enriched.append(out_row)

    train, val, test, stats = split_trajectories(
        enriched,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    for r in train:
        r["split"] = "train"
    for r in val:
        r["split"] = "val"
    for r in test:
        r["split"] = "test"

    purity = validate_split_purity(train=train, val=val, test=test)
    stats = dict(stats)
    stats["n_quarantine"] = len(quarantine)
    stats["purity"] = {
        "exact_hash_overlap": purity.exact_hash_overlap,
        "fingerprint_overlap": purity.fingerprint_overlap,
        "near_duplicate_role_overlap": purity.near_duplicate_role_overlap,
        "identical_param_schema_overlap": purity.identical_param_schema_overlap,
        "bfcl_quarantine_in_eval": purity.bfcl_quarantine_in_eval,
        "leaks": purity.leaks,
    }

    return SplitResult(
        train=train,
        val=val,
        test=test,
        quarantine=quarantine,
        stats=stats,
        purity_report=purity,
    )


def export_split_jsonl(
    split_result: SplitResult,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Export split files:
    - toolace_train.jsonl
    - toolace_val.jsonl
    - toolace_test.jsonl
    - toolace_quarantine.jsonl
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths = {
        "train": out / "toolace_train.jsonl",
        "val": out / "toolace_val.jsonl",
        "test": out / "toolace_test.jsonl",
        "quarantine": out / "toolace_quarantine.jsonl",
    }

    data_map = {
        "train": split_result.train,
        "val": split_result.val,
        "test": split_result.test,
        "quarantine": split_result.quarantine,
    }
    for name, rows in data_map.items():
        with paths[name].open("w", encoding="utf-8") as f:
            for r in rows:
                # Do not emit non-serializable helper objects.
                row = dict(r)
                row.pop("fingerprint_obj", None)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (out / "toolace_split_stats.json").open("w", encoding="utf-8") as f:
        json.dump(split_result.stats, f, ensure_ascii=False, indent=2)

    return paths
