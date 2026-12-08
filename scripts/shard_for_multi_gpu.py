#!/usr/bin/env python3
"""Splits either filtered_rows.pkl (for build-pairs) or pairs.pkl (for
run-metrics) into N shards and writes one config file per shard, so that
stage can run as N separate processes, one per GPU, via
CUDA_VISIBLE_DEVICES. Scoring saved pairs is independent.
For build-pairs, sibling targets depend on rows sharing the source image.
Splitting those rows across shards can change the chosen target properties.

Run the earlier pipeline stage first, then this, then launch one process
per shard. For build-pairs:

    python scripts/run_pair_construction.py --config configs/default.yaml filter-data
    python scripts/shard_for_multi_gpu.py --config configs/default.yaml --num-gpus 2 --stage build-pairs
    SHARDS=build/instruct_pix2pix/shard_configs

    CUDA_VISIBLE_DEVICES=0 python scripts/run_pair_construction.py --config "$SHARDS/build-pairs_gpu0.yaml" build-pairs &
    CUDA_VISIBLE_DEVICES=1 python scripts/run_pair_construction.py --config "$SHARDS/build-pairs_gpu1.yaml" build-pairs &
    wait

    python scripts/merge_shard_pairs.py --shard-configs "$SHARDS/build-pairs_gpu0.yaml" "$SHARDS/build-pairs_gpu1.yaml" --config configs/default.yaml --stage build-pairs

Same shape for run-metrics, once pairs.pkl already exists:

    python scripts/shard_for_multi_gpu.py --config configs/default.yaml --num-gpus 2 --stage run-metrics
    SHARDS=build/instruct_pix2pix/shard_configs

    CUDA_VISIBLE_DEVICES=0 python scripts/run_evaluation.py --config "$SHARDS/run-metrics_gpu0.yaml" run-metrics &
    CUDA_VISIBLE_DEVICES=1 python scripts/run_evaluation.py --config "$SHARDS/run-metrics_gpu1.yaml" run-metrics &
    wait

    python scripts/merge_shard_pairs.py --shard-configs "$SHARDS/run-metrics_gpu0.yaml" "$SHARDS/run-metrics_gpu1.yaml" --config configs/default.yaml --stage run-metrics
"""

import argparse
import copy
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import yaml

from counterdiff.pipeline import _load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--num-gpus", type=int, required=True)
    parser.add_argument("--stage", choices=["build-pairs", "run-metrics"], required=True)
    args = parser.parse_args()

    base_config_path = Path(args.config)
    # _load_config, not a plain yaml.safe_load, so {model} in build_dir and
    # every output path is already resolved before any shard config below
    # copies and overrides individual paths from it.
    base_config = _load_config(base_config_path)

    if args.stage == "build-pairs":
        input_path = Path(base_config["output"]["filtered_rows_path"])
        launch_script, launch_subcommand = "scripts/run_pair_construction.py", "build-pairs"
    else:
        input_path = Path(base_config["output"]["pairs_path"])
        launch_script, launch_subcommand = "scripts/run_evaluation.py", "run-metrics"

    with open(input_path, "rb") as f:
        items = pickle.load(f)

    # Shard directories live next to the base config's own input file, not
    # a hardcoded local path, so this respects wherever the config
    # actually points (e.g. a shared filesystem mount), not just the local
    # checkout.
    base_output_dir = input_path.parent

    # Per-shard config files live under the config's own build_dir too, so
    # they land next to everything else the run generates (e.g. on the
    # shared filesystem for configs/config.yaml), not always in a local
    # ./build regardless of which config is active. Namespaced by stage
    # (build-pairs_gpuN vs run-metrics_gpuN) so sharding both stages for
    # the same model doesn't have one stage's shard configs overwrite the
    # other's.
    shard_config_dir = Path(base_config["build_dir"]) / "shard_configs"
    shard_config_dir.mkdir(parents=True, exist_ok=True)
    shard_config_paths = []

    for gpu_index in range(args.num_gpus):
        shard_items = items[gpu_index :: args.num_gpus]
        shard_dir = base_output_dir / f"{args.stage}_gpu{gpu_index}"
        shard_dir.mkdir(parents=True, exist_ok=True)

        shard_input_path = shard_dir / input_path.name
        with open(shard_input_path, "wb") as f:
            pickle.dump(shard_items, f)

        shard_config = copy.deepcopy(base_config)
        if args.stage == "build-pairs":
            shard_config["output"]["filtered_rows_path"] = str(shard_input_path)
            shard_config["output"]["pairs_path"] = str(shard_dir / "pairs.pkl")
            shard_config["output"]["labeled_pairs_path"] = str(shard_dir / "labeled_pairs.pkl")
            shard_config["output"]["small_region_labeled_pairs_path"] = str(
                shard_dir / "small_region_labeled_pairs.pkl"
            )
            # Each shard gets its own generated_edits folder too, so N
            # processes writing image files at once can't race on the
            # same filename.
            shard_config["editing_model"]["output_dir"] = str(shard_dir / "generated_edits")
        else:
            shard_config["output"]["pairs_path"] = str(shard_input_path)
            shard_config["output"]["scored_pairs_path"] = str(shard_dir / "scored_pairs.pkl")

        shard_config_path = shard_config_dir / f"{args.stage}_gpu{gpu_index}.yaml"
        with open(shard_config_path, "w") as f:
            yaml.safe_dump(shard_config, f)
        shard_config_paths.append(shard_config_path)

        print(f"gpu{gpu_index}: {len(shard_items)} items -> {shard_config_path}")

    print("\nLaunch one process per GPU, then merge:\n")
    for gpu_index, path in enumerate(shard_config_paths):
        print(f"CUDA_VISIBLE_DEVICES={gpu_index} python {launch_script} --config {path} {launch_subcommand} &")
    print("wait")
    print(
        "\npython scripts/merge_shard_pairs.py --shard-configs "
        + " ".join(str(p) for p in shard_config_paths)
        + f" --config {base_config_path} --stage {args.stage}"
    )


if __name__ == "__main__":
    main()
