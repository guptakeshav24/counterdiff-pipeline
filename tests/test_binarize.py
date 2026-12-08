import pytest

from counterdiff.evaluation.binarize import binarize_score, resolve_threshold


def test_resolve_threshold_found():
    thresholds = {"clip_similarity": {"location": 0.88}}
    assert resolve_threshold("clip_similarity", "location", thresholds) == 0.88


def test_resolve_threshold_missing_metric_raises():
    with pytest.raises(KeyError):
        resolve_threshold("dino_similarity", "location", {"clip_similarity": {"location": 0.88}})


def test_resolve_threshold_missing_property_raises():
    with pytest.raises(KeyError):
        resolve_threshold("clip_similarity", "viewpoint", {"clip_similarity": {"location": 0.88}})


def test_binarize_higher_is_more_similar_flags_low_score_as_changed():
    assert binarize_score(0.50, threshold=0.88, higher_score_means_more_similar=True) is True
    assert binarize_score(0.95, threshold=0.88, higher_score_means_more_similar=True) is False


def test_binarize_lower_is_more_similar_flags_high_score_as_changed():
    assert binarize_score(0.50, threshold=0.10, higher_score_means_more_similar=False) is True
    assert binarize_score(0.05, threshold=0.10, higher_score_means_more_similar=False) is False
