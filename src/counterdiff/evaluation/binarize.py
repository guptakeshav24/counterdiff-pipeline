from __future__ import annotations


def resolve_threshold(metric_name: str, property_value: str, thresholds: dict[str, dict[str, float]]) -> float:
    """Find the saved threshold for this metric and property.
    Thresholds are calculated in evaluation/calibration.py.
    """
    if metric_name not in thresholds or property_value not in thresholds[metric_name]:
        raise KeyError(f"no calibrated binarization threshold for metric '{metric_name}' on property '{property_value}'")
    return thresholds[metric_name][property_value]


def binarize_score(raw_score: float, threshold: float, higher_score_means_more_similar: bool) -> bool:
    """Return True if the score falls on the changed side of the threshold.
    Use the score direction directly, without loading the metric's model again.
    """
    if higher_score_means_more_similar:
        return raw_score < threshold
    return raw_score > threshold
