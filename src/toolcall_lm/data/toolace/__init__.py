"""ToolACE-specific data utilities.

Sub-modules:

    analyzer.py  — structural trajectory analysis and TUS scoring.
                   Entry point: analyze_trajectory(messages, tools).
"""

from .analyzer import TrajectoryAnalysis, analyze_trajectory
from .dedup import OverlapResult, TrajectoryFingerprint, compute_trajectory_fingerprint, detect_bfcl_overlap, load_bfcl_eval_queries
from .diagnostics import (
    CurriculumAudit,
    DatasetReport,
    LongContextAudit,
    RepresentativeSamples,
    SplitDivergence,
    generate_dataset_report,
    report_to_markdown,
    sample_representative_trajectories,
)
from .splitter import (
    SplitLeakageReport,
    SplitResult,
    export_split_jsonl,
    run_contamination_aware_split,
    split_trajectories,
    validate_split_purity,
)

__all__ = [
    "TrajectoryAnalysis",
    "analyze_trajectory",
    "OverlapResult",
    "TrajectoryFingerprint",
    "compute_trajectory_fingerprint",
    "detect_bfcl_overlap",
    "load_bfcl_eval_queries",
    "SplitDivergence",
    "LongContextAudit",
    "CurriculumAudit",
    "RepresentativeSamples",
    "DatasetReport",
    "generate_dataset_report",
    "sample_representative_trajectories",
    "report_to_markdown",
    "SplitLeakageReport",
    "SplitResult",
    "split_trajectories",
    "validate_split_purity",
    "run_contamination_aware_split",
    "export_split_jsonl",
]
