from pathlib import Path
from unittest.mock import patch

from counterdiff.checkers._detection import Detection
from counterdiff.checkers.replacement_checker import ReplacementChecker


def test_object_newly_present_is_not_flagged_as_a_replacement():
    """An object appearing in an empty spot is an addition, not a replacement.
    Do not compare the full original photo with a small crop of the edited photo.
    That mismatch could wrongly count an addition as a replacement.
    """
    with patch("counterdiff.checkers.replacement_checker.detect_best") as mock_detect:
        mock_detect.side_effect = [None, Detection(label="a gray fish", score=0.9, box=(1, 1, 2, 2))]
        result = ReplacementChecker().check(
            Path("before.png"), Path("after.png"), target_label="a gray fish"
        )
    assert result.changed is False


def test_same_object_present_both_sides_uses_region_similarity():
    box = (1.0, 1.0, 2.0, 2.0)
    with (
        patch("counterdiff.checkers.replacement_checker.detect_best") as mock_detect,
        patch("counterdiff.checkers.replacement_checker.region_similarity", return_value=0.5) as mock_sim,
    ):
        mock_detect.side_effect = [
            Detection(label="lamp", score=0.9, box=box),
            Detection(label="lamp", score=0.9, box=box),
        ]
        result = ReplacementChecker().check(Path("before.png"), Path("after.png"), target_label="lamp")
    mock_sim.assert_called_once()
    assert result.changed is True
