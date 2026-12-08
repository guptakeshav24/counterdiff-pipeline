#!/usr/bin/env python3
"""Creates a small-sample test setup: a derived config pointing at a
separate build_dir (so its pairs.pkl/progress files can't collide with or
be mistaken for the real run's), plus a truncated filtered_rows.pkl
containing only a handful of rows per property.

editing_model.output_dir is deliberately left untouched, still pointing at
the real, shared generated_edits cache -- editing_model.edit() skips
regenerating an edit whose output file already exists, so rows already
seen (like the row this conversation has been hand-testing) reuse their
cached edit instead of paying for GPU time again; only genuinely new rows
generate fresh ones, into that same shared cache.

Usage:
    python scripts/make_test_subset.py --config configs/config.yaml --test-config configs/test_config.yaml --n 5 --properties action,viewpoint
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from counterdiff.pipeline import _load_config


def _redirect_build_segment(value: str) -> str:
    """Renames a "build" path component to "build_test", wherever it
    appears -- handles both the absolute form (".../{model}/build") and
    the relative form ("build/{model}") configs/default.yaml uses."""
    parts = value.split("/")
    parts = ["build_test" if part == "build" else part for part in parts]
    return "/".join(parts)


def _redirect_build_dir(value, in_editing_model: bool = False):
    # editing_model is skipped entirely so its output_dir keeps pointing
    # at the real generated_edits cache (see module docstring).
    if isinstance(value, dict):
        return {
            key: _redirect_build_dir(v, in_editing_model=in_editing_model or key == "editing_model")
            for key, v in value.items()
        }
    if isinstance(value, str) and not in_editing_model:
        return _redirect_build_segment(value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="the real config to base the test config on")
    parser.add_argument("--test-config", required=True, help="where to write the derived test config")
    parser.add_argument("--n", type=int, default=5, help="rows to keep per property")
    parser.add_argument(
        "--properties", default="existence,replacement,location,viewpoint,action", help="comma-separated property names"
    )
    args = parser.parse_args()

    properties = args.properties.split(",")

    with open(args.config) as f:
        raw_config = yaml.safe_load(f)

    config = _load_config(Path(args.config))  # {model}-substituted, to find the real filtered_rows.pkl
    with open(config["output"]["filtered_rows_path"], "rb") as f:
        rows = pickle.load(f)

    subset = []
    for property_name in properties:
        matching = [r for r in rows if r.property is not None and r.property.value == property_name]
        subset.extend(matching[: args.n])
    counts = ", ".join(f"{p}={sum(1 for r in subset if r.property.value == p)}" for p in properties)
    print(f"Keeping {len(subset)} rows: {counts}")

    test_raw_config = _redirect_build_dir(raw_config)
    test_config_path = Path(args.test_config)
    test_config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(test_config_path, "w") as f:
        yaml.safe_dump(test_raw_config, f)

    test_config = _load_config(test_config_path)
    filtered_rows_path = Path(test_config["output"]["filtered_rows_path"])
    filtered_rows_path.parent.mkdir(parents=True, exist_ok=True)
    with open(filtered_rows_path, "wb") as f:
        pickle.dump(subset, f)

    print(f"Wrote test config to {test_config_path}")
    print(f"  build_dir: {test_config['build_dir']}")
    print(f"  editing_model.output_dir (unchanged, reuses cache): {test_config['editing_model']['output_dir']}")
    print(f"Wrote {len(subset)} rows to {filtered_rows_path}")
    print(f"\nNext: python scripts/run_pair_construction.py --config {test_config_path} build-pairs")


if __name__ == "__main__":
    main()
