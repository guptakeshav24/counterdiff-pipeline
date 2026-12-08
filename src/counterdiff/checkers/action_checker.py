from __future__ import annotations

from pathlib import Path

from counterdiff.checkers._vlm import vlm_detects_change
from counterdiff.checkers.base import Checker
from counterdiff.types import CheckerResult, Property

_ASPECT = "the subject's pose or action"


class ActionChecker(Checker):
    """Ask a vision-language model whether the subject's action or pose changed.
    Use the actual instruction rather than a fixed list of possible actions.
    """

    property = Property.ACTION

    def check(self, before_image: Path, after_image: Path, **kwargs: object) -> CheckerResult:
        instruction = kwargs.get("instruction")
        instruction_str = str(instruction) if instruction else None
        changed = vlm_detects_change(before_image, after_image, _ASPECT, instruction_str)
        detail = (
            f"VLM asked whether {instruction_str!r} happened: {'yes' if changed else 'no'}"
            if instruction_str
            else f"VLM asked generically whether {_ASPECT} changed: {'yes' if changed else 'no'}"
        )
        return CheckerResult(
            property=self.property,
            changed=changed,
            confidence=1.0,  # The model returns yes or no, not a confidence score.
            detail=detail,
        )
