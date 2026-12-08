#!/usr/bin/env python3
"""CLI entry point for the run-metrics, calibrate-thresholds, binarize,
report, attribution-analysis, and reverse-only-metrics stages."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from counterdiff.pipeline import build_parser

_SUPPORTED = (
    "cmd_run_metrics", "cmd_calibrate_thresholds", "cmd_binarize", "cmd_report", "cmd_attribution_analysis",
    "cmd_reverse_only_metrics",
)

if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    if args.func.__name__ not in _SUPPORTED:
        parser.error(
            "run_evaluation.py only supports run-metrics, calibrate-thresholds, binarize, report, "
            "attribution-analysis, and reverse-only-metrics"
        )
    args.func(args)
