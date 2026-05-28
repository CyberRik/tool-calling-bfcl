from __future__ import annotations

from toolcall_lm.data.failure_driven_sampling import (
    aggregate_failure_modes,
    rank_failure_modes,
    recommend_synthesis_targets,
)


def test_aggregate_and_rank_failure_modes():
    report = {
        "by_category": {
            "missing_arguments": 41,
            "wrong_tool": 18,
            "hallucinated_defaults": 11,
        }
    }
    agg = aggregate_failure_modes(report)
    ranked = rank_failure_modes(agg)
    assert list(ranked.keys())[0] == "missing_arguments"
    assert ranked["missing_arguments"] > ranked["wrong_tool"] > ranked["hallucinated_defaults"]


def test_aggregate_from_events_shape():
    report = {
        "events": [
            {"category": "wrong_tool"},
            {"category": "wrong_tool"},
            {"category": "missing_arguments"},
        ]
    }
    agg = aggregate_failure_modes(report)
    assert agg["wrong_tool"] == 2
    assert agg["missing_arguments"] == 1


def test_recommend_synthesis_targets():
    ranked = {"missing_arguments": 0.41, "wrong_tool": 0.18, "hallucinated_defaults": 0.11}
    rec = recommend_synthesis_targets(ranked, total_budget=500)
    assert rec["missing_arguments"]["suggested_complexity_tier"] == 2
    assert rec["wrong_tool"]["suggested_complexity_tier"] == 3
    assert rec["hallucinated_defaults"]["suggested_complexity_tier"] == 1
    assert rec["missing_arguments"]["recommended_samples"] > rec["wrong_tool"]["recommended_samples"]
