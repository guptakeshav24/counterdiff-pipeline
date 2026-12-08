#!/usr/bin/env python3
"""
Prints raw numbers cmd_report's normalized output can't show on its own:

1. TP/FP/FN/TN counts per property/metric, since cmd_report only prints
   precision/recall/F1, which silently reads as 0.0 both when a group has
   zero pairs and when it has pairs but no true positives.
2. The reverse-direction recovery rate per property: of the PairKind.REVERSE
   pairs (edit, then undo via a second, independently written instruction),
   what fraction did the property's own checker find no residual drift in
   ("recovered") versus still flagged as changed ("drifted"). This is a
   property of the checker's verdict on reverse pairs specifically, not of
   any of the 9 scoring metrics -- LabeledPair (what the TP/FP/FN/TN table
   above reads from labeled_pairs.pkl) drops Pair.kind entirely, so this
   part reads pairs.pkl directly instead.
"""

import pickle
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from counterdiff.evaluation.confusion import compute_confusion_by_property_and_metric
from counterdiff.pipeline import _load_config
from counterdiff.types import PairKind


def _dump_confusion_counts(config: dict) -> None:
    with open(config["output"]["labeled_pairs_path"], "rb") as f:
        labeled_pairs = pickle.load(f)
    with open(config["output"]["small_region_labeled_pairs_path"], "rb") as f:
        small_region_pairs = pickle.load(f)

    main_confusion = compute_confusion_by_property_and_metric(labeled_pairs)
    small_confusion = compute_confusion_by_property_and_metric(small_region_pairs)

    print(f"Total labeled pairs: {len(labeled_pairs)} (main) / {len(small_region_pairs)} (small-region)\n")
    print(f"{'property':12s} {'metric':24s} {'n':>5s} {'tp':>4s} {'fp':>4s} {'fn':>4s} {'tn':>4s}   small-region n")
    for key in sorted(main_confusion, key=lambda k: (k[0].value, k[1])):
        prop, metric = key
        c = main_confusion[key]
        n = c.true_positive + c.false_positive + c.false_negative + c.true_negative
        small_n = 0
        if key in small_confusion:
            sc = small_confusion[key]
            small_n = sc.true_positive + sc.false_positive + sc.false_negative + sc.true_negative
        print(
            f"{prop.value:12s} {metric:24s} {n:5d} {c.true_positive:4d} {c.false_positive:4d} "
            f"{c.false_negative:4d} {c.true_negative:4d}   {small_n}"
        )


def _dump_reverse_recovery_rate(config: dict) -> None:
    with open(config["output"]["pairs_path"], "rb") as f:
        pairs = pickle.load(f)

    reverse_pairs = [p for p in pairs if p.kind == PairKind.REVERSE]
    print(f"\nReverse pairs: {len(reverse_pairs)} / {len(pairs)} total pairs\n")

    recovered: Counter[str] = Counter()
    drifted: Counter[str] = Counter()
    for pair in reverse_pairs:
        result = pair.checker_results.get(pair.property)
        if result is None:
            continue
        if result.changed:
            drifted[pair.property.value] += 1
        else:
            recovered[pair.property.value] += 1

    print(f"{'property':12s} {'n':>5s} {'recovered':>10s} {'drifted':>8s} {'recovery_rate':>14s}")
    for prop in sorted(set(recovered) | set(drifted)):
        n = recovered[prop] + drifted[prop]
        rate = recovered[prop] / n if n else float("nan")
        print(f"{prop:12s} {n:5d} {recovered[prop]:10d} {drifted[prop]:8d} {rate:14.3f}")


def main() -> None:
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/config.yaml"
    config = _load_config(Path(config_path))

    _dump_confusion_counts(config)
    _dump_reverse_recovery_rate(config)


if __name__ == "__main__":
    main()
