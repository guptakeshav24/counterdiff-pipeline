from counterdiff.checkers._detection import iou


def test_iou_identical_boxes_is_one():
    box = (10.0, 10.0, 50.0, 50.0)
    assert iou(box, box) == 1.0


def test_iou_non_overlapping_boxes_is_zero():
    box_a = (0.0, 0.0, 10.0, 10.0)
    box_b = (20.0, 20.0, 30.0, 30.0)
    assert iou(box_a, box_b) == 0.0


def test_iou_partial_overlap():
    box_a = (0.0, 0.0, 10.0, 10.0)
    box_b = (5.0, 0.0, 15.0, 10.0)
    # overlap area = 5*10 = 50, union = 100 + 100 - 50 = 150
    assert iou(box_a, box_b) == 50 / 150
