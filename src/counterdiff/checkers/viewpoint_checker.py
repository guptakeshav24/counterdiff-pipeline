from __future__ import annotations

from pathlib import Path

from counterdiff.checkers._vlm import vlm_detects_change
from counterdiff.checkers.base import Checker
from counterdiff.types import CheckerResult, Property

_ASPECT = "the camera framing or viewpoint"


class ViewpointChecker(Checker):
    """Ask a vision-language model whether the camera view or framing changed.
    This can check small shifts that a fixed list of camera angles would miss.
    """

    property = Property.VIEWPOINT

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
