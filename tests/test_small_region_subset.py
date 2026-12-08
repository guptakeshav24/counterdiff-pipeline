from pathlib import Path

import numpy as np
from PIL import Image

from counterdiff.pair_construction.small_region_subset import (
    compute_changed_region_area_ratio,
    split_by_region_size,
)
from counterdiff.types import Pair, PairKind, Property


def _dummy_pair(ratio: float) -> Pair:
    return Pair(
        kind=PairKind.SIBLING,
        property=Property.EXISTENCE,
        source_image=Path("source.png"),
        before_image=Path("before.png"),
        after_image=Path("after.png"),
        instruction="irrelevant",
        changed_region_area_ratio=ratio,
    )


def test_compute_changed_region_area_ratio(tmp_path):
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[0:2, 0:5] = 255
    mask_path = tmp_path / "mask.png"
    Image.fromarray(mask).save(mask_path)

    ratio = compute_changed_region_area_ratio(mask_path)

    assert ratio == 10 / 100


def test_split_by_region_size_partitions_correctly():
    pairs = [_dummy_pair(0.01), _dummy_pair(0.5), _dummy_pair(0.049), _dummy_pair(0.05)]

    small, large = split_by_region_size(pairs, small_region_threshold=0.05)

    assert len(small) == 2
    assert len(large) == 2
    assert all(p.changed_region_area_ratio < 0.05 for p in small)
    assert all(p.changed_region_area_ratio >= 0.05 for p in large)


def test_split_by_region_size_excludes_pairs_without_ratio():
    pairs = [_dummy_pair(0.01), _dummy_pair(None)]

    small, large = split_by_region_size(pairs, small_region_threshold=0.05)

    assert len(small) == 1
    assert len(large) == 0
