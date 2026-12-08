"""Calculate precision, recall, and F1 for each metric.
A miss means real change was not detected.
A false alarm means the metric reported change on a preserved pair.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from counterdiff.types import ConfusionCounts, Property


@dataclass(frozen=True)
class LabeledPair:
    property: Property
    metric_name: str
    metric_label: bool
    ground_truth_label: bool


def compute_confusion(labels: list[tuple[bool, bool]]) -> ConfusionCounts:
    true_positive = true_negative = false_positive = false_negative = 0
    for metric_label, ground_truth_label in labels:
        if ground_truth_label and metric_label:
            true_positive += 1
        elif not ground_truth_label and not metric_label:
            true_negative += 1
        elif not ground_truth_label and metric_label:
            false_positive += 1
        else:
            false_negative += 1
    return ConfusionCounts(
        true_positive=true_positive,
        true_negative=true_negative,
        false_positive=false_positive,
        false_negative=false_negative,
    )


def compute_confusion_by_property_and_metric(
    labeled_pairs: list[LabeledPair],
) -> dict[tuple[Property, str], ConfusionCounts]:
    grouped: dict[tuple[Property, str], list[tuple[bool, bool]]] = defaultdict(list)
    for labeled_pair in labeled_pairs:
        key = (labeled_pair.property, labeled_pair.metric_name)
        grouped[key].append((labeled_pair.metric_label, labeled_pair.ground_truth_label))
    return {key: compute_confusion(labels) for key, labels in grouped.items()}
