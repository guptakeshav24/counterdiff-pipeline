from __future__ import annotations

from pathlib import Path

from counterdiff.checkers._detection import detect_best, iou
from counterdiff.checkers.base import Checker
from counterdiff.types import CheckerResult, Property

# Set how much the object's boxes must overlap to count as not moved.
# Check this cutoff against a small set of hand-labeled examples.
_SAME_POSITION_IOU_THRESHOLD = 0.5


class LocationChecker(Checker):
    """Compare the object's position in the before and after photos.
    Check whether it moved.
    """

    property = Property.LOCATION

    def check(self, before_image: Path, after_image: Path, **kwargs: object) -> CheckerResult:
        target_label = kwargs.get("target_label")
        if not target_label:
            raise ValueError("LocationChecker needs a target_label (what object to look for).")

        before_detection = detect_best(before_image, str(target_label))
        after_detection = detect_best(after_image, str(target_label))

        if before_detection is None or after_detection is None:
            return CheckerResult(
                property=self.property,
                changed=False,
                confidence=0.0,
                detail=f"could not find '{target_label}' in one or both photos",
            )

        overlap = iou(before_detection.box, after_detection.box)
        changed = overlap < _SAME_POSITION_IOU_THRESHOLD
        return CheckerResult(
            property=self.property,
            changed=changed,
            confidence=1.0 - overlap,
            detail=f"box overlap (IoU) = {overlap:.3f}",
        )
