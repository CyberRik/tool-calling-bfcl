from __future__ import annotations

from toolcall_lm.data.toolace.diagnostics import (
    audit_curriculum_progression,
    audit_long_context_signal,
    generate_dataset_report,
    sample_representative_trajectories,
)
from toolcall_lm.data.toolace.splitter import validate_split_purity


def _mk_row(
    *,
    row_hash: str,
    family: str,
    param_sig: str,
    split: str,
    subset_type: str = "basic_reinjection",
    tier: int = 1,
    tus: float = 0.35,
    esd: float = 0.45,
    rid: float = 1.0,
    depth: int = 4,
    tokens: int = 900,
    hard_pass: bool = True,
) -> dict:
    return {
        "messages": [
            {"role": "user", "content": "sample query"},
            {"role": "assistant", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c0", "content": '{"ok":true}'},
            {"role": "assistant", "content": "done"},
        ],
        "tools": [],
        "analysis": {
            "source_row_hash": row_hash,
            "hard_criteria_passed": hard_pass,
            "subset_type": subset_type,
            "curriculum_tier": tier,
            "trajectory_utility_score": tus,
            "esd": esd,
            "reinjection_density": rid,
            "trajectory_depth": depth,
            "estimated_tokens": tokens,
            "has_chained_call": subset_type == "chained_dependency",
            "has_state_reuse": False,
            "has_error_recovery": False,
            "has_clarification": subset_type == "clarification_flow",
            "has_parallel_calls": False,
            "has_delayed_constraint": False,
            "has_long_context": tokens > 4096,
        },
        "fingerprint": {
            "family_key": family,
            "param_schema_signature": param_sig,
            "role_sequence": "user->assistant->tool->assistant",
            "tool_families": ["weather"],
        },
        "overlap": {"quarantine": split == "quarantine"},
        "split": split,
    }


def _mk_split(train: list[dict], val: list[dict], test: list[dict], quarantine: list[dict] | None = None) -> dict:
    return {"train": train, "val": val, "test": test, "quarantine": quarantine or []}


def test_divergence_identical_vs_disjoint():
    # identical distributions -> near-zero divergence
    train = [
        _mk_row(row_hash="a1", family="f1", param_sig="p1", split="train", subset_type="basic_reinjection", tier=1, tus=0.35),
        _mk_row(row_hash="a2", family="f2", param_sig="p2", split="train", subset_type="reinjection_chain", tier=2, tus=0.55),
    ]
    val = [
        _mk_row(row_hash="b1", family="f3", param_sig="p3", split="val", subset_type="basic_reinjection", tier=1, tus=0.36),
    ]
    test = [
        _mk_row(row_hash="c1", family="f4", param_sig="p4", split="test", subset_type="reinjection_chain", tier=2, tus=0.54),
    ]
    rep_identical = generate_dataset_report(_mk_split(train, val, test))
    jsd_identical = rep_identical.split_quality["train_vs_eval"]["subset_type_jsd"]
    assert jsd_identical < 0.05

    # disjoint distributions -> higher divergence
    val2 = [_mk_row(row_hash="d1", family="f5", param_sig="p5", split="val", subset_type="clarification_flow", tier=3, tus=0.72)]
    test2 = [_mk_row(row_hash="e1", family="f6", param_sig="p6", split="test", subset_type="clarification_flow", tier=3, tus=0.74)]
    rep_disjoint = generate_dataset_report(_mk_split(train, val2, test2))
    jsd_disjoint = rep_disjoint.split_quality["train_vs_eval"]["subset_type_jsd"]
    assert jsd_disjoint > jsd_identical


def test_long_context_audit_warning_threshold():
    split_low_esd = _mk_split(
        train=[_mk_row(row_hash="a", family="f1", param_sig="p1", split="train", tokens=5000, esd=0.2)],
        val=[],
        test=[],
    )
    audit_low = audit_long_context_signal(split_low_esd)
    assert any("mean_long_context_esd < 0.4" in w for w in audit_low.warnings)

    split_high_esd = _mk_split(
        train=[_mk_row(row_hash="b", family="f2", param_sig="p2", split="train", tokens=5000, esd=0.6)],
        val=[],
        test=[],
    )
    audit_high = audit_long_context_signal(split_high_esd)
    assert not any("mean_long_context_esd < 0.4" in w for w in audit_high.warnings)


def test_curriculum_readiness_underpowered_and_monotonic():
    # Underpowered 3/4
    rows = [
        _mk_row(row_hash=f"u{i}", family=f"fu{i}", param_sig=f"pu{i}", split="train", tier=1, tus=0.30 + i * 0.001)
        for i in range(80)
    ] + [
        _mk_row(row_hash=f"v{i}", family=f"fv{i}", param_sig=f"pv{i}", split="train", tier=2, tus=0.45 + i * 0.001)
        for i in range(60)
    ]
    audit = audit_curriculum_progression(_mk_split(train=rows, val=[], test=[]))
    assert audit.enough_tier34_advanced is False
    assert any("Tier 3/4 advanced phase is underpowered" in w for w in audit.warnings)

    # Monotonic progression holds
    rows2 = [
        _mk_row(row_hash="m1", family="fm1", param_sig="pm1", split="train", tier=1, tus=0.30),
        _mk_row(row_hash="m2", family="fm2", param_sig="pm2", split="train", tier=2, tus=0.45),
        _mk_row(row_hash="m3", family="fm3", param_sig="pm3", split="train", tier=3, tus=0.65),
        _mk_row(row_hash="m4", family="fm4", param_sig="pm4", split="train", tier=4, tus=0.80),
    ]
    audit2 = audit_curriculum_progression(_mk_split(train=rows2, val=[], test=[]))
    assert audit2.tus_monotonic_across_tiers is True


def test_representative_sampling_deterministic_and_categories():
    split = _mk_split(
        train=[
            _mk_row(row_hash="a1", family="f1", param_sig="p1", split="train", subset_type="chained_dependency", tier=2, tus=0.81, tokens=1300),
            _mk_row(row_hash="a2", family="f2", param_sig="p2", split="train", subset_type="clarification_flow", tier=3, tus=0.71, tokens=1200),
            _mk_row(row_hash="a3", family="f3", param_sig="p3", split="train", subset_type="basic_reinjection", tier=1, tus=0.21, tokens=5000),
        ],
        val=[],
        test=[],
    )
    s1 = sample_representative_trajectories(split, k=2, seed=42)
    s2 = sample_representative_trajectories(split, k=2, seed=42)
    assert s1.highest_tus_examples == s2.highest_tus_examples
    assert len(s1.best_chained_dependency_examples) >= 1
    assert len(s1.best_clarification_flow_examples) >= 1
    assert len(s1.highest_context_pressure_examples) >= 1


def test_split_leakage_checks_overlap_and_clean():
    # Overlapping fingerprint family between train and eval should be detected.
    train = [_mk_row(row_hash="h1", family="same_fam", param_sig="sig1", split="train")]
    val = [_mk_row(row_hash="h2", family="same_fam", param_sig="sig2", split="val")]
    test = [_mk_row(row_hash="h3", family="other_fam", param_sig="sig3", split="test")]
    leak = validate_split_purity(train, val, test)
    assert leak.fingerprint_overlap > 0

    # Clean split should produce zero leakage counters.
    train2 = [_mk_row(row_hash="x1", family="f1", param_sig="p1", split="train")]
    val2 = [_mk_row(row_hash="x2", family="f2", param_sig="p2", split="val")]
    test2 = [_mk_row(row_hash="x3", family="f3", param_sig="p3", split="test")]
    clean = validate_split_purity(train2, val2, test2)
    assert clean.fingerprint_overlap == 0
    assert clean.exact_hash_overlap == 0
