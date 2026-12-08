from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from counterdiff.evaluation.attribution import reconstruct_scores_per_pair
from counterdiff.evaluation.binarize import binarize_score, resolve_threshold
from counterdiff.evaluation.confusion import LabeledPair
from counterdiff.types import ConfusionCounts, PairKind, Property


@dataclass(frozen=True)
class ConfusionReportRow:
    property: Property
    metric_name: str
    counts: ConfusionCounts


def build_confusion_report(
    confusion_by_key: dict[tuple[Property, str], ConfusionCounts]
) -> list[ConfusionReportRow]:
    ordered_keys = sorted(confusion_by_key, key=lambda key: (key[0].value, key[1]))
    return [
        ConfusionReportRow(property=prop, metric_name=metric_name, counts=confusion_by_key[(prop, metric_name)])
        for prop, metric_name in ordered_keys
    ]


@dataclass(frozen=True)
class RecallGap:
    property: Property
    metric_name: str
    main_pool_recall: float
    small_region_recall: float

    @property
    def gap(self) -> float:
        return self.main_pool_recall - self.small_region_recall


def compare_small_region_recall_gap(
    main_pool_confusion: dict[tuple[Property, str], ConfusionCounts],
    small_region_confusion: dict[tuple[Property, str], ConfusionCounts],
) -> list[RecallGap]:
    """Compare recall on small edited regions with recall on the full pool.
    Report the gap for each property and metric.
    This shows whether the metric misses more changes when the edited area is small.
    """
    shared_keys = set(main_pool_confusion) & set(small_region_confusion)
    ordered_keys = sorted(shared_keys, key=lambda key: (key[0].value, key[1]))
    return [
        RecallGap(
            property=prop,
            metric_name=metric_name,
            main_pool_recall=main_pool_confusion[(prop, metric_name)].recall,
            small_region_recall=small_region_confusion[(prop, metric_name)].recall,
        )
        for prop, metric_name in ordered_keys
    ]


def build_reverse_only_labeled_pairs(pairs, scored_pairs, thresholds, higher_score_means_more_similar):
    """Apply thresholds to complete reverse comparisons that have already been checked.
    Return their changed or preserved labels.
    """
    if any(pair.kind != PairKind.REVERSE for pair in pairs):
        raise ValueError("Expected only reverse comparisons from the validated scoring loader")
    reconstruct_scores_per_pair(pairs, scored_pairs, len(higher_score_means_more_similar))

    reverse_labeled_pairs: list[LabeledPair] = []
    skipped_no_threshold = Counter()
    for scored_pair in scored_pairs:
        try:
            threshold = resolve_threshold(scored_pair.metric_name, scored_pair.property.value, thresholds)
        except KeyError:
            skipped_no_threshold[(scored_pair.property, scored_pair.metric_name)] += 1
            continue
        reverse_labeled_pairs.append(
            LabeledPair(
                property=scored_pair.property,
                metric_name=scored_pair.metric_name,
                metric_label=binarize_score(
                    scored_pair.raw_score, threshold, higher_score_means_more_similar[scored_pair.metric_name]
                ),
                ground_truth_label=scored_pair.ground_truth_label,
            )
        )
    return reverse_labeled_pairs, skipped_no_threshold


def write_reverse_only_report(confusion, counts, metrics, thresholds, skipped_no_threshold, out_path: Path) -> None:
    """Write results for complete reverse comparisons.
    Leave rates blank when there is not enough data to calculate them.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "property", "metric", "precision", "recall", "f1", "n_reverse_pairs",
        "n_drift", "n_recovered", "tp", "fp", "fn", "tn", "threshold",
        "available_reverse_pairs", "excluded_reverse_pairs", "retained_reverse_pairs",
        "skipped_no_threshold",
    ]
    print(f"\n{'property':12s} {'metric':25s} {'precision':>9s} {'recall':>9s} {'f1':>9s} {'n':>6s}")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for prop in sorted(Property, key=lambda p: p.value):
            cohort = counts[prop.value]
            if not cohort["available"]:
                continue
            for metric in sorted(metrics):
                c = confusion.get((prop, metric), ConfusionCounts(0, 0, 0, 0))
                n_drift = c.true_positive + c.false_negative
                n_recovered = c.true_negative + c.false_positive
                n_predicted = c.true_positive + c.false_positive
                precision = f"{c.precision:.4f}" if n_predicted else ""
                recall = f"{c.recall:.4f}" if n_drift else ""
                f1 = f"{c.f1:.4f}" if n_drift + n_predicted else ""
                try:
                    threshold = resolve_threshold(metric, prop.value, thresholds)
                except KeyError:
                    threshold = ""
                n = n_drift + n_recovered
                writer.writerow(dict(zip(fields, [
                    prop.value, metric, precision, recall, f1, n,
                    n_drift, n_recovered, c.true_positive, c.false_positive,
                    c.false_negative, c.true_negative, threshold,
                    cohort["available"], cohort["excluded"], cohort["retained"],
                    skipped_no_threshold[(prop, metric)],
                ])))
                print(
                    f"{prop.value:12s} {metric:25s} {precision or '-':>9s} "
                    f"{recall or '-':>9s} {f1 or '-':>9s} {n:6d}"
                )
