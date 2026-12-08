from __future__ import annotations

from pathlib import Path

from counterdiff.checkers._detection import detect_all, extract_subject, generate_vocabulary, iou, segment_with_box
from counterdiff.metrics.base import Metric

# Set how much boxes must overlap to count as the same object in the same place.
# Check this cutoff against sample images.
_SAME_OBJECT_IOU_THRESHOLD = 0.3

# Use a stricter overlap cutoff for masks than for boxes.
# Masks follow object shapes more closely and show changes that boxes may hide.
_SAME_OBJECT_MASK_IOU_THRESHOLD = 0.5


def _vocabulary_for_image(before_image: Path, instruction: str | None) -> list[str]:
    # Build labels from the original photo rather than a fixed object list.
    # Search for the same labels in both photos so their detections can be matched.
    vocabulary = generate_vocabulary(before_image)
    if instruction:
        subject = extract_subject(instruction)
        if subject not in vocabulary:
            vocabulary.append(subject)
    return vocabulary


class DetectorGroundedMetric(Metric):
    """Find objects in both photos.
    Check whether matching objects are still present in the same place.
    """

    name = "detector_grounded"
    higher_score_means_more_similar = True

    def score(self, before_image: Path, after_image: Path, instruction: str | None = None) -> float:
        vocabulary = _vocabulary_for_image(before_image, instruction)

        before_detections = detect_all(before_image, vocabulary)
        if not before_detections:
            # No detections do not prove that the photo was preserved.
            # Raise an error so the pipeline skips this pair for this metric.
            raise ValueError(f"no objects from {vocabulary} detected in before_image, cannot judge preservation")

        after_detections = detect_all(after_image, vocabulary)

        preserved_count = 0
        for before_detection in before_detections:
            best_overlap = max(
                (
                    iou(before_detection.box, after_detection.box)
                    for after_detection in after_detections
                    if after_detection.label == before_detection.label
                ),
                default=0.0,
            )
            if best_overlap >= _SAME_OBJECT_IOU_THRESHOLD:
                preserved_count += 1

        return preserved_count / len(before_detections)


def mask_iou(mask_a, mask_b) -> float:
    """Measure how much two masks overlap.
    If their sizes differ, resize the second mask to match the first.
    """
    import numpy as np
    from PIL import Image

    if mask_b.shape != mask_a.shape:
        resized = Image.fromarray(mask_b.astype(np.uint8) * 255).resize(
            (mask_a.shape[1], mask_a.shape[0]), Image.NEAREST
        )
        mask_b = np.array(resized) > 127

    intersection = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(intersection) / float(union) if union > 0 else 0.0


class SegmentationConsistencyMetric(Metric):
    """Find objects in both photos and compare their SAM masks.
    Masks show shape changes that object boxes may miss.
    Use their overlap to score how well the objects were preserved.
    """

    name = "segmentation_consistency"
    higher_score_means_more_similar = True

    def score(self, before_image: Path, after_image: Path, instruction: str | None = None) -> float:
        vocabulary = _vocabulary_for_image(before_image, instruction)

        before_detections = detect_all(before_image, vocabulary)
        if not before_detections:
            # Skip pairs with no detections instead of treating them as fully preserved.
            # Use the same rule as DetectorGroundedMetric.
            raise ValueError(f"no objects from {vocabulary} detected in before_image, cannot judge preservation")

        after_detections = detect_all(after_image, vocabulary)
        before_masks = [segment_with_box(before_image, d.box) for d in before_detections]
        after_masks = {
            id(after_detection): segment_with_box(after_image, after_detection.box)
            for after_detection in after_detections
        }

        preserved_count = 0
        for before_detection, before_mask in zip(before_detections, before_masks):
            best_overlap = max(
                (
                    mask_iou(before_mask, after_masks[id(after_detection)])
                    for after_detection in after_detections
                    if after_detection.label == before_detection.label
                ),
                default=0.0,
            )
            if best_overlap >= _SAME_OBJECT_MASK_IOU_THRESHOLD:
                preserved_count += 1

        return preserved_count / len(before_detections)
