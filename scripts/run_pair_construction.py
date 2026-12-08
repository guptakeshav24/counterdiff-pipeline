#!/usr/bin/env python3
"""CLI entry point for the filter-data and build-pairs stages."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from counterdiff.pipeline import build_parser

if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    if args.func.__name__ not in ("cmd_filter_data", "cmd_build_pairs"):
        parser.error("run_pair_construction.py only supports filter-data and build-pairs")
    args.func(args)
