from __future__ import annotations

from pathlib import Path

from counterdiff.checkers._detection import detect_best
from counterdiff.checkers.base import Checker
from counterdiff.types import CheckerResult, Property


class ExistenceChecker(Checker):
    """Look for the object in the before and after photos.
    Check whether it was added or removed.
    """

    property = Property.EXISTENCE

    def check(self, before_image: Path, after_image: Path, **kwargs: object) -> CheckerResult:
        target_label = kwargs.get("target_label")
        if not target_label:
            raise ValueError("ExistenceChecker needs a target_label (what object to look for).")

        before_detection = detect_best(before_image, str(target_label))
        after_detection = detect_best(after_image, str(target_label))

        was_present = before_detection is not None
        is_present = after_detection is not None
        changed = was_present != is_present
        confidence = max(
            before_detection.score if before_detection else 0.0,
            after_detection.score if after_detection else 0.0,
        )
        return CheckerResult(
            property=self.property,
            changed=changed,
            confidence=confidence,
            detail=f"'{target_label}' present before={was_present}, present after={is_present}",
        )
