"""Diagnostic: trace boundary-diff offset drift on failing rows."""
import json
import sys

sys.path.insert(0, "/workspace/src")
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", trust_remote_code=True)

with open("/workspace/data/train/processed/exp4_40k_merged.jsonl", encoding="utf-8") as f:
    rows = [json.loads(f.readline()) for _ in range(20)]


def find_all(haystack, needle, start=0):
    k = len(needle)
    out = []
    for i in range(start, len(haystack) - k + 1):
        if haystack[i : i + k] == needle:
            out.append(i)
    return out


resp_header = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
user_header = tok.encode("<|im_start|>user\n", add_special_tokens=False)
tool_header = tok.encode("<|im_start|>tool\n", add_special_tokens=False)

for row_idx in [1, 2, 7, 11, 17, 19]:
    row = rows[row_idx]
    messages = row["messages"]
    tools = row.get("tools")

    base_kw = {"tokenize": True, "add_generation_prompt": False}
    if tools:
        base_kw["tools"] = tools

    full_ids = tok.apply_chat_template(messages, **base_kw)

    # Ground-truth assistant span starts from full_ids via token search
    gt_resp_starts = find_all(full_ids, resp_header)
    gt_end_starts = sorted(
        find_all(full_ids, user_header) + find_all(full_ids, tool_header)
    )

    asst_turn_indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]

    sys.stdout.buffer.write(
        f"\n=== row {row_idx}: {len(messages)} msgs, {len(asst_turn_indices)} asst turns, "
        f"{len(full_ids)} total toks ===\n".encode()
    )
    sys.stdout.buffer.write(
        f"  asst header positions in full_ids: {gt_resp_starts}\n".encode()
    )
    sys.stdout.buffer.write(
        f"  end-of-span positions (user/tool): {gt_end_starts}\n\n".encode()
    )

    for turn_num, msg_i in enumerate(asst_turn_indices):
        pk = dict(base_kw)
        pk["add_generation_prompt"] = True
        prefix_ids = tok.apply_chat_template(messages[:msg_i], **pk)
        end_ids = tok.apply_chat_template(messages[: msg_i + 1], **base_kw)
        prefix_len = len(prefix_ids)
        end_len = len(end_ids)
        span_len = end_len - prefix_len

        # What the boundary-diff marks as trainable
        bd_span = full_ids[prefix_len : min(end_len, len(full_ids))]

        # What token-search marks as trainable for this turn
        if turn_num < len(gt_resp_starts):
            gt_start = gt_resp_starts[turn_num] + len(resp_header)
            gt_end = next((p for p in gt_end_starts if p > gt_resp_starts[turn_num]), len(full_ids))
            ts_span = full_ids[gt_start:gt_end]
        else:
            gt_start, gt_end = -1, -1
            ts_span = []

        delta = len(bd_span) - len(ts_span)

        sys.stdout.buffer.write(
            f"  turn {turn_num} (msg[{msg_i}]):  "
            f"prefix_len={prefix_len}  end_len={end_len}  bd_span={len(bd_span)}  "
            f"ts_span={len(ts_span)}  delta={delta:+d}\n".encode()
        )

        if delta != 0:
            # Decode just the EXTRA tokens
            if len(bd_span) > len(ts_span):
                extra = full_ids[min(end_len, len(full_ids)) - abs(delta) : min(end_len, len(full_ids))]
                extra_dec = tok.decode(extra, skip_special_tokens=False)
                sys.stdout.buffer.write(
                    f"    *** BD has {abs(delta)} EXTRA tokens at end: {extra_dec[:120]!r}\n".encode()
                )
                # Also check if prefix_len is off
                if turn_num < len(gt_resp_starts):
                    expected_content_start = gt_resp_starts[turn_num] + len(resp_header)
                    prefix_drift = prefix_len - expected_content_start
                    if prefix_drift != 0:
                        sys.stdout.buffer.write(
                            f"    *** prefix_len drift={prefix_drift:+d} "
                            f"(prefix_len={prefix_len}, expected={expected_content_start})\n".encode()
                        )
            else:
                sys.stdout.buffer.write(
                    f"    *** BD is {abs(delta)} tokens SHORT vs token-search\n".encode()
                )

sys.stdout.buffer.write(b"\nDone.\n")
