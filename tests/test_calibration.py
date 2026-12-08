import numpy as np

from counterdiff.evaluation.calibration import ScoredPair, calibrate_thresholds
from counterdiff.types import Property


def _scored(metric_name, raw_score, ground_truth_label, property=Property.LOCATION):
    return ScoredPair(
        property=property,
        metric_name=metric_name,
        raw_score=raw_score,
        ground_truth_label=ground_truth_label,
        is_small_region=False,
    )


def test_calibrate_uses_only_preserved_pairs():
    # Set the threshold using only preserved pairs.
    # Changed pairs must not affect it, even when their scores are extreme.
    preserved = [_scored("clip_similarity", score, False) for score in [0.80, 0.85, 0.90, 0.92, 0.95]]
    changed = [_scored("clip_similarity", 0.01, True)]

    with_changed = calibrate_thresholds(preserved + changed, {"clip_similarity": True}, percentile=5.0)
    without_changed = calibrate_thresholds(preserved, {"clip_similarity": True}, percentile=5.0)

    assert with_changed == without_changed


def test_calibrate_higher_is_more_similar_uses_low_percentile():
    scores = [0.80, 0.85, 0.90, 0.92, 0.95]
    preserved = [_scored("clip_similarity", score, False) for score in scores]

    thresholds = calibrate_thresholds(preserved, {"clip_similarity": True}, percentile=5.0)

    expected = float(np.percentile(scores, 5.0))
    assert thresholds["clip_similarity"][Property.LOCATION.value] == expected


def test_calibrate_lower_is_more_similar_uses_high_percentile():
    # Lower LPIPS scores mean the photos are more similar.
    # Use the high end of preserved scores as the cutoff for change.
    scores = [0.02, 0.05, 0.08, 0.10, 0.30]
    preserved = [_scored("lpips", score, False) for score in scores]

    thresholds = calibrate_thresholds(preserved, {"lpips": False}, percentile=5.0)

    expected = float(np.percentile(scores, 95.0))
    assert thresholds["lpips"][Property.LOCATION.value] == expected


def test_calibrate_is_independent_per_property():
    preserved = [
        _scored("ssim", 0.90, False, property=Property.EXISTENCE),
        _scored("ssim", 0.91, False, property=Property.EXISTENCE),
        _scored("ssim", 0.70, False, property=Property.VIEWPOINT),
        _scored("ssim", 0.72, False, property=Property.VIEWPOINT),
    ]

    thresholds = calibrate_thresholds(preserved, {"ssim": True}, percentile=5.0)

    assert thresholds["ssim"][Property.EXISTENCE.value] != thresholds["ssim"][Property.VIEWPOINT.value]
    assert thresholds["ssim"][Property.EXISTENCE.value] > thresholds["ssim"][Property.VIEWPOINT.value]
