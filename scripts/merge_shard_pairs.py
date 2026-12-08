#!/usr/bin/env python3
"""Merges the per-shard output from shard_for_multi_gpu.py back into the
single file the next pipeline stage expects: pairs.pkl for build-pairs, scored_pairs.pkl for run-metrics.

Usage:
    SHARDS=build/instruct_pix2pix/shard_configs
    python scripts/merge_shard_pairs.py --shard-configs "$SHARDS/build-pairs_gpu0.yaml" "$SHARDS/build-pairs_gpu1.yaml" --config configs/default.yaml --stage build-pairs
"""

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import yaml

from counterdiff.pipeline import _load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-configs", nargs="+", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--stage", choices=["build-pairs", "run-metrics"], required=True)
    args = parser.parse_args()

    output_key = "pairs_path" if args.stage == "build-pairs" else "scored_pairs_path"

    merged = []
    for shard_config_path in args.shard_configs:
        with open(shard_config_path) as f:
            shard_config = yaml.safe_load(f)
        shard_output_path = shard_config["output"][output_key]
        try:
            with open(shard_output_path, "rb") as f:
                merged.extend(pickle.load(f))
        except FileNotFoundError:
            # .get(), not [...]: a shard config written before build_dir was
            # added to configs/*.yaml won't have this key at all, and this
            # error message is not the place to also crash on that.
            build_dir = shard_config.get("build_dir", "build")
            raise FileNotFoundError(
                f"{shard_output_path} (shard config {shard_config_path}) doesn't exist. "
                f"This means {args.stage} either never finished for this shard or never "
                f"ran at all ({output_key} is written up front, even empty, as soon as "
                f"{args.stage} starts — see pipeline.py's cmd_{args.stage.replace('-', '_')}). "
                f"Check that shard's {args.stage} log under {build_dir}/logs/ for a crash."
            ) from None

    # _load_config, not a plain yaml.safe_load, so {model} in the output
    # path is already resolved to match where everything else actually lives.
    base_config = _load_config(Path(args.config))
    output_path = Path(base_config["output"][output_key])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(merged, f)

    noun = "pairs" if args.stage == "build-pairs" else "scored (pair, metric) results"
    print(f"Merged {len(merged)} {noun} from {len(args.shard_configs)} shards into {output_path}")


if __name__ == "__main__":
    main()
