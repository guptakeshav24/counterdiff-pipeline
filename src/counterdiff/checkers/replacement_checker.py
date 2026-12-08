from __future__ import annotations

from pathlib import Path

from counterdiff.checkers._detection import detect_best
from counterdiff.checkers._zero_shot import region_similarity
from counterdiff.checkers.base import Checker
from counterdiff.types import CheckerResult, Property

# Scores below this cutoff count as a different object.
# Check the cutoff against a small set of hand-labeled examples.
_SAME_OBJECT_SIMILARITY_THRESHOLD = 0.8


class ReplacementChecker(Checker):
    """Compare separately detected object crops with CLIP to check for replacement.
    If it is not detected afterward, compare its original crop with the whole edited photo.
    """

    property = Property.REPLACEMENT

    def check(self, before_image: Path, after_image: Path, **kwargs: object) -> CheckerResult:
        target_label = kwargs.get("target_label")
        if not target_label:
            raise ValueError("ReplacementChecker needs a target_label (what was at that spot).")

        before_detection = detect_best(before_image, str(target_label))
        after_detection = detect_best(after_image, str(target_label))
        before_box = before_detection.box if before_detection else None
        after_box = after_detection.box if after_detection else None

        if before_box is None:
            # Without a before-image detection, there is no object crop to judge replacement.
            # Do not compare a full photo with a small crop, which can create a false change.
            return CheckerResult(
                property=self.property,
                changed=False,
                confidence=0.0,
                detail=f"'{target_label}' not found in before_image, nothing to judge a replacement against",
            )

        similarity = region_similarity(before_image, before_box, after_image, after_box)
        changed = similarity < _SAME_OBJECT_SIMILARITY_THRESHOLD
        return CheckerResult(
            property=self.property,
            changed=changed,
            confidence=1.0 - similarity,
            detail=f"region similarity = {similarity:.3f}",
        )
