"""Lightweight append-only JSONL event logger.

Records three event streams into separate files under a configurable directory:

    parser_events.jsonl     — one line per parse attempt (strategy, failure type)
    validation_events.jsonl — one line per validate_call() call
    failure_events.jsonl    — one line per row classified by failure_analysis

Usage
-----
    from pathlib import Path
    from toolcall_lm.eval.event_log import EventLogger

    logger = EventLogger(log_dir=Path("outputs/run_001/events"))
    logger.log_parser(candidates, example_id="ex_042")
    logger.log_validation(results, example_id="ex_042")
    logger.log_failure(records, example_id="ex_042", source_file="multi_turn_base_result.json")

When ``log_dir`` is None (the default), every method is a no-op.  The rest of
the pipeline never needs to check for None; just pass None for "no logging".

File format
-----------
Each line is a complete JSON object.  Every object has:

    event_type  : "parser" | "validation" | "failure"
    ts          : ISO-8601 UTC timestamp (e.g. "2026-05-27T04:17:00.123456+00:00")
    example_id  : string passed by the caller, or null

See docs/FAILURE_TAXONOMY.md for field-by-field format documentation.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # Imported only for type-checking to avoid circular imports at runtime.
    from ..validators.json_parser import ToolCallCandidate
    from ..validators.tool_call_validator import ValidationResult
    from .taxonomy import FailureRecord


class EventLogger:
    """Append-only JSONL event logger.

    All public methods are safe no-ops when ``log_dir`` is None.

    Parameters
    ----------
    log_dir : Path | str | None
        Directory to write event files into.  Created on demand.
        Pass None to disable all logging (default).
    include_timestamps : bool
        Whether to add a ``ts`` field to every event.  Default True.
    """

    def __init__(
        self,
        log_dir: Path | str | None = None,
        include_timestamps: bool = True,
    ) -> None:
        self._dir: Path | None = Path(log_dir) if log_dir is not None else None
        self._ts = include_timestamps
        if self._dir is not None:
            self._dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ parser

    def log_parser(
        self,
        candidates: "list[ToolCallCandidate]",
        *,
        example_id: str | None = None,
        raw_text_len: int | None = None,
    ) -> None:
        """Log the outcome of one parse_tool_calls() call.

        Parameters
        ----------
        candidates :
            List returned by parse_tool_calls().
        example_id :
            Optional identifier for the example (e.g. BFCL row id).
        raw_text_len :
            Length of the raw model output string (avoid logging the full text
            to keep the JSONL concise; callers can pass len(text)).
        """
        if self._dir is None:
            return
        record: dict[str, Any] = {
            "event_type": "parser",
            "example_id": example_id,
            "n_candidates": len(candidates),
            "n_parsed": sum(1 for c in candidates if c.parsed is not None),
        }
        if raw_text_len is not None:
            record["raw_text_len"] = raw_text_len
        record["candidates"] = [
            {
                "raw_span_len": len(c.raw_span),
                "parsed": c.parsed is not None,
                "error": c.error,
                "strategy_used": c.strategy_used,
                "failure_type": c.failure_type,
                "parser_stage": c.parser_stage,
            }
            for c in candidates
        ]
        self._append("parser_events.jsonl", record)

    # -------------------------------------------------------------- validation

    def log_validation(
        self,
        results: "list[ValidationResult]",
        *,
        example_id: str | None = None,
    ) -> None:
        """Log the outcome of one or more validate_call() calls.

        Parameters
        ----------
        results :
            List of ValidationResult objects (one per ToolCallCandidate).
        example_id :
            Optional identifier for the example.
        """
        if self._dir is None:
            return
        record: dict[str, Any] = {
            "event_type": "validation",
            "example_id": example_id,
            "n_results": len(results),
            "n_valid": sum(1 for r in results if r.valid),
            "results": [
                {
                    "valid": r.valid,
                    "categories": r.categories,
                    "matched_tool": r.matched_tool,
                    "hallucinated_tool_name": r.hallucinated_tool_name,
                    "normalized_tool_name": r.normalized_tool_name,
                    "schema_failure_type": r.schema_failure_type,
                }
                for r in results
            ],
        }
        self._append("validation_events.jsonl", record)

    # ----------------------------------------------------------------- failure

    def log_failure(
        self,
        records: "list[FailureRecord]",
        *,
        example_id: str | None = None,
        source_file: str | None = None,
    ) -> None:
        """Log the failure taxonomy classification for one example.

        Parameters
        ----------
        records :
            List of FailureRecord objects produced by _classify_row_v2().
        example_id :
            Optional identifier for the example.
        source_file :
            Optional name of the BFCL result file this example came from.
        """
        if self._dir is None:
            return
        record: dict[str, Any] = {
            "event_type": "failure",
            "example_id": example_id,
            "source_file": source_file,
            "n_failures": len(records),
            "categories": [r.category.value for r in records],
            "v1_categories": [r.v1_category for r in records],
            "records": [r.to_dict() for r in records],
        }
        self._append("failure_events.jsonl", record)

    # ----------------------------------------------------------------- private

    def _append(self, filename: str, obj: dict[str, Any]) -> None:
        """Append one JSON line to ``<log_dir>/<filename>``."""
        assert self._dir is not None
        if self._ts:
            obj["ts"] = datetime.now(timezone.utc).isoformat()
        path = self._dir / filename
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
