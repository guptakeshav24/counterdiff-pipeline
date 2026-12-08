#!/usr/bin/env python3
"""Compatibility entry point for reverse-only metric analysis.

Preferred usage:
    python scripts/run_evaluation.py --config configs/config.yaml \\
        reverse-only-metrics --score-logs attribution_scoring_map.log

Reuses existing thresholds and excludes comparisons with any failed metric.
Writes <build_dir>/outputs/reverse_only_metrics.csv without modifying inputs.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from counterdiff.pipeline import cmd_reverse_only_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--score-logs", type=Path, nargs="+", required=True,
        help="Complete run-metrics logs or the grep-prefixed scoring map used for attribution.",
    )
    cmd_reverse_only_metrics(parser.parse_args())


if __name__ == "__main__":
    main()
