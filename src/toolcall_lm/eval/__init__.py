"""Evaluation: BFCL benchmark + custom failure analysis + run comparison.

Public V2 symbols:
    FailureCategory     — enum of all taxonomy categories
    FailureRecord       — structured per-failure dataclass
    EventLogger         — append-only JSONL event logger
    classify_output_v2  — classify a single output string, returns list[FailureRecord]
    v1_category         — map a FailureCategory to its V1 string equivalent
    v2_category         — map a V1 string to a FailureCategory
"""

from .event_log import EventLogger
from .failure_analysis import classify_output, classify_output_v2
from .taxonomy import FailureCategory, FailureRecord, v1_category, v2_category

__all__ = [
    "EventLogger",
    "FailureCategory",
    "FailureRecord",
    "classify_output",
    "classify_output_v2",
    "v1_category",
    "v2_category",
]
