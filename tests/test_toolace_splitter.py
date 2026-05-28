from __future__ import annotations

import json

from toolcall_lm.data.toolace.dedup import compute_trajectory_fingerprint, detect_bfcl_overlap
from toolcall_lm.data.toolace.splitter import (
    export_split_jsonl,
    run_contamination_aware_split,
    split_trajectories,
    validate_split_purity,
)


def _fc(name: str, args: dict, call_id: str = "c0") -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _row(
    query: str,
    tool_name: str,
    subset_type: str,
    tier: int,
    row_hash: str,
    with_chain: bool = False,
) -> dict:
    messages = [
        {"role": "user", "content": query},
        {"role": "assistant", "tool_calls": [_fc(tool_name, {"city": "paris"}, "c0")]},
        {"role": "tool", "tool_call_id": "c0", "content": '{"city":"paris","temp":18}'},
        {"role": "assistant", "content": "It is 18C in Paris."},
    ]
    if with_chain:
        messages.extend(
            [
                {"role": "assistant", "tool_calls": [_fc("get_forecast", {"city": "paris"}, "c1")]},
                {"role": "tool", "tool_call_id": "c1", "content": '{"forecast":"sunny"}'},
                {"role": "assistant", "content": "Forecast is sunny."},
            ]
        )
    tools = [
        {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": "weather tool",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    return {
        "messages": messages,
        "tools": tools,
        "analysis": {
            "subset_type": subset_type,
            "curriculum_tier": tier,
            "trajectory_utility_score": 0.55 if with_chain else 0.35,
            "source_row_hash": row_hash,
        },
    }


def test_detect_bfcl_overlap_exact_and_quarantine():
    row = _row("What is the weather in Paris?", "get_weather", "basic_reinjection", 1, "h1")
    result = detect_bfcl_overlap(
        trajectory=row,
        bfcl_queries=["What is the weather in Paris?"],
        bfcl_tools=["get_weather"],
    )
    assert result.quarantine is True
    assert "exact_query_overlap" in result.overlap_types


def test_compute_trajectory_fingerprint_contains_structural_bits():
    row = _row("check weather", "get_weather", "reinjection_chain", 2, "h2", with_chain=True)
    fp = compute_trajectory_fingerprint(row)
    assert fp.family_key
    assert "assistant" in fp.role_sequence
    assert "tool->assistant" in fp.reinjection_pattern
    assert fp.subset_type == "reinjection_chain"


def test_split_trajectories_keeps_family_together():
    # Two identical workflows should share same family and remain in one split.
    r1 = _row("weather a", "get_weather", "basic_reinjection", 1, "ha")
    r2 = _row("weather b", "get_weather", "basic_reinjection", 1, "hb")
    for r in (r1, r2):
        fp = compute_trajectory_fingerprint(r)
        r["fingerprint_obj"] = fp
        r["fingerprint"] = fp.as_dict()
        r["overlap"] = {"quarantine": False, "overlap_score": 0.0, "overlap_types": []}
    train, val, test, _stats = split_trajectories([r1, r2], 0.6, 0.2, 0.2, seed=1234)

    def _split_name(row):
        if row in train:
            return "train"
        if row in val:
            return "val"
        return "test"

    assert _split_name(r1) == _split_name(r2)


def test_run_pipeline_and_validate_purity():
    rows = [
        _row("weather in paris", "get_weather", "basic_reinjection", 1, "x1"),
        _row("forecast in paris", "get_weather", "reinjection_chain", 2, "x2", with_chain=True),
        _row("stock quote for AAPL", "get_stock_quote", "basic_reinjection", 1, "x3"),
        _row("team score yesterday", "get_match_score", "basic_reinjection", 1, "x4"),
    ]
    result = run_contamination_aware_split(
        trajectories=rows,
        bfcl_queries=["stock quote for AAPL"],
        bfcl_tools=["get_stock_quote", "finance"],
        train_ratio=0.5,
        val_ratio=0.25,
        test_ratio=0.25,
        seed=1234,
    )
    # BFCL exact overlap row should be quarantined.
    assert any("stock quote" in (q.get("messages")[0].get("content") or "") for q in result.quarantine)

    purity = validate_split_purity(result.train, result.val, result.test)
    assert purity.fingerprint_overlap == 0
    assert purity.bfcl_quarantine_in_eval == 0


def test_export_split_jsonl(tmp_path):
    rows = [
        _row("weather in delhi", "get_weather", "basic_reinjection", 1, "z1"),
        _row("route to airport", "get_route", "reinjection_chain", 2, "z2", with_chain=True),
    ]
    result = run_contamination_aware_split(
        trajectories=rows,
        bfcl_queries=[],
        bfcl_tools=[],
        train_ratio=0.5,
        val_ratio=0.25,
        test_ratio=0.25,
        seed=42,
    )
    paths = export_split_jsonl(result, tmp_path)
    assert paths["train"].exists()
    assert paths["val"].exists()
    assert paths["test"].exists()
    assert paths["quarantine"].exists()
