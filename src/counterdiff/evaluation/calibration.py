"""Set each metric's threshold using pairs the checkers marked as preserved.
Choose a percentile of their scores instead of guessing a fixed cutoff.
Use the same approach across all metrics.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from counterdiff.types import Property


@dataclass(frozen=True)
class ScoredPair:
    property: Property
    metric_name: str
    raw_score: float
    ground_truth_label: bool  # True means the checkers found change; False means preserved.
    is_small_region: bool  # Keep region size so later steps can report small-region results.


def calibrate_thresholds(
    scored_pairs: list[ScoredPair],
    higher_score_means_more_similar: dict[str, bool],
    percentile: float = 5.0,
) -> dict[str, dict[str, float]]:
    """Set a threshold that leaves about percentile percent of preserved scores on the changed side.
    Use all preserved pairs, including those with small edited regions.
    Apply the resulting thresholds to both the full pool and the small-region group.
    """
    preserved_scores: dict[tuple[str, str], list[float]] = defaultdict(list)
    for scored_pair in scored_pairs:
        if scored_pair.ground_truth_label:
            continue  # Set thresholds using only pairs the checkers marked as preserved.
        key = (scored_pair.metric_name, scored_pair.property.value)
        preserved_scores[key].append(scored_pair.raw_score)

    thresholds: dict[str, dict[str, float]] = defaultdict(dict)
    for (metric_name, property_value), scores in preserved_scores.items():
        cutoff_percentile = percentile if higher_score_means_more_similar[metric_name] else 100 - percentile
        thresholds[metric_name][property_value] = float(np.percentile(scores, cutoff_percentile))
    return dict(thresholds)
