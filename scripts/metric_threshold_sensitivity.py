#!/usr/bin/env python3
"""
Metric threshold sensitivity analysis: recomputes precision, recall,
and F1 for every metric and property across a small sweep of
calibration percentiles.

This sweeps each metric's own score cutoff, not the small_region_threshold 
config value that decides which pairs count as small-region in the first 
place that split stays fixed throughout the sweep.

Run: python scripts/metric_threshold_sensitivity.py [config_path] [percentile1,percentile2,...]
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from counterdiff.evaluation.binarize import binarize_score, resolve_threshold
from counterdiff.evaluation.calibration import calibrate_thresholds
from counterdiff.evaluation.confusion import LabeledPair, compute_confusion_by_property_and_metric
from counterdiff.pipeline import _load_config, _metric_directions


def _label_at_percentile(scored_pairs, higher_score_means_more_similar, percentile):
    thresholds = calibrate_thresholds(scored_pairs, higher_score_means_more_similar, percentile=percentile)
    labeled_pairs = []
    small_region_labeled_pairs = []
    for scored_pair in scored_pairs:
        try:
            threshold = resolve_threshold(scored_pair.metric_name, scored_pair.property.value, thresholds)
        except KeyError:
            continue
        labeled_pair = LabeledPair(
            property=scored_pair.property,
            metric_name=scored_pair.metric_name,
            metric_label=binarize_score(
                scored_pair.raw_score, threshold, higher_score_means_more_similar[scored_pair.metric_name]
            ),
            ground_truth_label=scored_pair.ground_truth_label,
        )
        labeled_pairs.append(labeled_pair)
        if scored_pair.is_small_region:
            small_region_labeled_pairs.append(labeled_pair)
    return labeled_pairs, small_region_labeled_pairs


def main() -> None:
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/config.yaml"
    percentiles = [float(p) for p in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1.0, 2.0, 5.0, 10.0, 20.0]

    config = _load_config(Path(config_path))
    with open(config["output"]["scored_pairs_path"], "rb") as f:
        scored_pairs = pickle.load(f)

    higher_score_means_more_similar = _metric_directions()

    # is_small_region on each ScoredPair already reflects the main-pool vs
    # small-region split, set once during run-metrics, so there's nothing
    # to recompute here beyond grouping by it.
    main_confusion_by_percentile = {}
    small_confusion_by_percentile = {}
    for percentile in percentiles:
        labeled_pairs, small_region_labeled_pairs = _label_at_percentile(
            scored_pairs, higher_score_means_more_similar, percentile
        )
        main_confusion_by_percentile[percentile] = compute_confusion_by_property_and_metric(labeled_pairs)
        small_confusion_by_percentile[percentile] = compute_confusion_by_property_and_metric(
            small_region_labeled_pairs
        )

    all_keys = sorted(
        {key for confusion in main_confusion_by_percentile.values() for key in confusion},
        key=lambda key: (key[0].value, key[1]),
    )

    print("Main pool: precision / recall / F1 at each calibration percentile\n")
    header = f"{'property':12s} {'metric':24s}" + "".join(f"{'p' + str(p):>24s}" for p in percentiles)
    print(header)
    for prop, metric in all_keys:
        row = f"{prop.value:12s} {metric:24s}"
        for percentile in percentiles:
            counts = main_confusion_by_percentile[percentile].get((prop, metric))
            if counts is None:
                row += f"{'(no threshold)':>24s}"
            else:
                row += f"{f'{counts.precision:.2f}/{counts.recall:.2f}/{counts.f1:.2f}':>24s}"
        print(row)

    print("\nSmall-region recall at each calibration percentile (the central result's sensitivity check)\n")
    print(f"{'property':12s} {'metric':24s}" + "".join(f"{'p' + str(p):>12s}" for p in percentiles))
    for prop, metric in all_keys:
        row = f"{prop.value:12s} {metric:24s}"
        for percentile in percentiles:
            counts = small_confusion_by_percentile[percentile].get((prop, metric))
            row += f"{counts.recall:>12.3f}" if counts is not None else f"{'n/a':>12s}"
        print(row)

    # Printed separately from the two tables above rather than left for the
    # reader to subtract by hand: a metric whose recall rises with percentile
    # on both main pool and small-region can still have its *gap* change
    # sign between percentiles, which isn't visible by eye from two
    # same-direction recall tables side by side -- this is exactly what
    # surfaced detector_grounded's gap flipping sign on existence between
    # p5 and p10 when checked by hand, which this table now makes direct.
    print("\nSmall-region recall gap (main pool minus small-region) at each calibration percentile\n")
    print(f"{'property':12s} {'metric':24s}" + "".join(f"{'p' + str(p):>12s}" for p in percentiles))
    for prop, metric in all_keys:
        row = f"{prop.value:12s} {metric:24s}"
        for percentile in percentiles:
            main_counts = main_confusion_by_percentile[percentile].get((prop, metric))
            small_counts = small_confusion_by_percentile[percentile].get((prop, metric))
            if main_counts is None or small_counts is None:
                row += f"{'n/a':>12s}"
            else:
                gap = main_counts.recall - small_counts.recall
                row += f"{gap:>+12.3f}"
        print(row)


if __name__ == "__main__":
    main()
