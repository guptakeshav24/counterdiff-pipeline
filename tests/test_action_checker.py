from pathlib import Path
from unittest.mock import patch

import pytest

from counterdiff.checkers.action_checker import ActionChecker


@pytest.mark.parametrize("changed", [True, False])
def test_instruction_check_uses_vlm_verdict(changed):
    before = Path("before.png")
    after = Path("after.png")
    instruction = "make the person wave"

    with patch("counterdiff.checkers.action_checker.vlm_detects_change", return_value=changed) as mock_vlm:
        result = ActionChecker().check(before, after, instruction=instruction)

    mock_vlm.assert_called_once_with(before, after, "the subject's pose or action", instruction)
    assert result.changed is changed


def test_without_instruction_asks_about_any_action_change():
    before = Path("before.png")
    after = Path("after.png")

    with patch("counterdiff.checkers.action_checker.vlm_detects_change", return_value=True) as mock_vlm:
        result = ActionChecker().check(before, after)

    mock_vlm.assert_called_once_with(before, after, "the subject's pose or action", None)
    assert result.changed is True
