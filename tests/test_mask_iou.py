import numpy as np

from counterdiff.metrics.detector import mask_iou


def test_mask_iou_identical_masks_is_one():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:6, 2:6] = True
    assert mask_iou(mask, mask) == 1.0


def test_mask_iou_non_overlapping_masks_is_zero():
    mask_a = np.zeros((10, 10), dtype=bool)
    mask_a[0:3, 0:3] = True
    mask_b = np.zeros((10, 10), dtype=bool)
    mask_b[7:10, 7:10] = True
    assert mask_iou(mask_a, mask_b) == 0.0


def test_mask_iou_partial_overlap():
    mask_a = np.zeros((10, 10), dtype=bool)
    mask_a[0:4, 0:4] = True  # 16 pixels
    mask_b = np.zeros((10, 10), dtype=bool)
    mask_b[2:6, 2:6] = True  # 16 pixels, overlapping [2:4, 2:4] = 4 pixels
    # union = 16 + 16 - 4 = 28
    assert mask_iou(mask_a, mask_b) == 4 / 28


def test_mask_iou_resizes_mismatched_shapes():
    mask_a = np.zeros((10, 10), dtype=bool)
    mask_a[0:5, 0:5] = True
    # Use roughly the same region in a mask with half the width and height.
    # Resizing it should still give a large overlap with the original mask.
    mask_b = np.zeros((5, 5), dtype=bool)
    mask_b[0:3, 0:3] = True
    # Resizing does not line up the edges exactly.
    # Check for a large overlap rather than an exact score.
    assert mask_iou(mask_a, mask_b) > 0.6
