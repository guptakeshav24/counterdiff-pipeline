#!/usr/bin/env python3
"""Helps decide whether action/viewpoint's low reverse-direction recovery
rate reflects real drift the editing model left behind, or an over-sensitive VLM checker
flagging pairs that look fine.

Cross-checks the checker's "drifted" vs "recovered" verdict on REVERSE
pairs against four metrics that don't depend on that checker at all.
If "drifted" pairs also look meaningfully different on these independent
metrics compared to "recovered" ones, that's evidence the drift is real.
If "drifted" pairs look just as similar as "recovered" ones on every one
of these metrics, that points toward the checker flagging something that
isn't really there.

Run: python scripts/analyze_reverse_drift.py [config_path] [--properties action,viewpoint]
"""

from __future__ import annotations

import argparse
import pickle
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from counterdiff.metrics.embedding import CLIPSimilarityMetric, DINOSimilarityMetric
from counterdiff.metrics.pixel import LPIPSMetric, SSIMMetric
from counterdiff.pipeline import _load_config
from counterdiff.types import PairKind, Property


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", default="configs/config.yaml")
    # Score all five properties by default.
    # Choosing fewer properties reduces the number of pairs scored.
    parser.add_argument("--properties", default=",".join(p.value for p in Property))
    # None (unlimited), not a small default: --sample only caps how many
    # drifted image paths get printed for manual eyeballing at the end,
    # it was never a cap on the scoring pass above it.
    parser.add_argument(
        "--sample", type=int, default=None, help="drifted image paths to print per property (default: all)"
    )
    args = parser.parse_args()

    target_properties = {p.strip() for p in args.properties.split(",")}
    config = _load_config(Path(args.config))

    with open(config["output"]["pairs_path"], "rb") as f:
        pairs = pickle.load(f)

    reverse_pairs = [
        p for p in pairs if p.kind == PairKind.REVERSE and p.property.value in target_properties
    ]
    print(f"Reverse pairs for {sorted(target_properties)}: {len(reverse_pairs)}\n")

    metrics = [SSIMMetric(), LPIPSMetric(), CLIPSimilarityMetric(), DINOSimilarityMetric()]

    # scores[property][metric_name]["drifted" | "recovered"] -> list[float]
    scores: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    drifted_examples: dict[str, list] = defaultdict(list)

    for i, pair in enumerate(reverse_pairs, start=1):
        if i % 50 == 0 or i == len(reverse_pairs):
            print(f"scored {i}/{len(reverse_pairs)} pairs", flush=True)

        result = pair.checker_results.get(pair.property)
        if result is None:
            continue
        bucket = "drifted" if result.changed else "recovered"
        prop = pair.property.value

        if bucket == "drifted":
            drifted_examples[prop].append(pair)

        for metric in metrics:
            try:
                raw_score = metric.score(pair.before_image, pair.after_image, instruction=pair.instruction)
            except Exception as e:
                print(f"  (skipping {metric.name} on {pair.source_row_id}: {e})")
                continue
            scores[prop][metric.name][bucket].append(raw_score)

    for prop in sorted(scores):
        print(f"=== {prop} ===")
        for metric_name, buckets in scores[prop].items():
            drifted_vals = buckets.get("drifted", [])
            recovered_vals = buckets.get("recovered", [])
            d_med = statistics.median(drifted_vals) if drifted_vals else float("nan")
            r_med = statistics.median(recovered_vals) if recovered_vals else float("nan")
            print(
                f"  {metric_name:20s} drifted median={d_med:.3f} (n={len(drifted_vals)})   "
                f"recovered median={r_med:.3f} (n={len(recovered_vals)})"
            )
        print()

    for prop in sorted(drifted_examples):
        limit_label = "all" if args.sample is None else f"up to {args.sample}"
        print(f"=== {prop}: drifted pairs to look at directly ({limit_label}) ===")
        for pair in drifted_examples[prop][: args.sample]:
            print(f"  row={pair.source_row_id}  before={pair.before_image}  after={pair.after_image}")
        print()


if __name__ == "__main__":
    main()
