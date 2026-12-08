#!/usr/bin/env python3
"""
This script recommends a detection threshold for DetectorGroundedMetric and SegmentationConsistencyMetric.
It only prints the result; it does not save or change the threshold used by detect_all.
For each sampled image, it takes the highest detection score across the generated vocabulary, then chooses
a low percentile of these scores as the threshold. This helps avoid cases where nothing is detected,
causing an error and excluding the pair from the metric's results.

Detection fails only when every word scores below the threshold, so the script uses the best score
across the whole vocabulary rather than one specific word. A background object can therefore prevent the
error even if the intended subject is missed. There is no need to filter rows by their existing captions,
because the vocabulary is built from the image and edit instruction, not the dataset's caption.

Run: python scripts/calibrate_detection_threshold.py [config_path] [sample_size]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from counterdiff.checkers._detection import detect_all
from counterdiff.data.compbench_loader import load_compbench_train_split
from counterdiff.metrics.detector import _vocabulary_for_image
from counterdiff.pipeline import _load_config


def main() -> None:
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/config.yaml"
    sample_size = int(sys.argv[2]) if len(sys.argv) > 2 else 100

    config = _load_config(Path(config_path))
    percentile = config["threshold_calibration_percentile"]

    rows = load_compbench_train_split(
        Path(config["dataset"]["table_path"]), Path(config["dataset"]["image_root"])
    )
    print(f"Rows available to sample from: {len(rows)}")

    rng = np.random.default_rng(42)
    sample = rng.choice(rows, size=min(sample_size, len(rows)), replace=False)

    max_scores = []
    for i, row in enumerate(sample):
        vocabulary = _vocabulary_for_image(row.input_image, row.instruction)
        detections = detect_all(row.input_image, vocabulary, score_threshold=0.0)
        max_scores.append(max((d.score for d in detections), default=0.0))
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(sample)} done", flush=True)

    max_scores_arr = np.array(max_scores)
    recommended = float(np.percentile(max_scores_arr, percentile))

    print()
    print(f"n={len(max_scores_arr)}, median={np.median(max_scores_arr):.3f}")
    print(f"Recommended score_threshold (p{percentile:g} of per-row best score): {recommended:.3f}")
    print(f"At this threshold, ~{percentile:g}% of these rows would still raise the no-detection ValueError.")
    print()
    print("Other percentiles, for comparison (lower threshold = fewer crashes, but weaker matches accepted as real):")
    for p in (1.0, 2.0, percentile, 10.0, 20.0):
        print(f"  p{p:g}: threshold={np.percentile(max_scores_arr, p):.3f}  (~{p:g}% of rows would still crash)")


if __name__ == "__main__":
    main()
