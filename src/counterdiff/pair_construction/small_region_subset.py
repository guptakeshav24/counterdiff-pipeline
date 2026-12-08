"""Group pairs by how much of the photo was edited.
Use these groups to compare results for small and large edited regions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from counterdiff.types import Pair


def compute_changed_region_area_ratio_from_array(mask: np.ndarray) -> float:
    if mask.size == 0:
        raise ValueError("empty mask array")
    return float(np.count_nonzero(mask)) / float(mask.size)


def compute_changed_region_area_ratio(mask_path: Path) -> float:
    mask = np.array(Image.open(mask_path).convert("L"))
    if mask.size == 0:
        raise ValueError(f"empty mask at {mask_path}")
    return compute_changed_region_area_ratio_from_array(mask)


def split_by_region_size(
    pairs: list[Pair], small_region_threshold: float
) -> tuple[list[Pair], list[Pair]]:
    """Split pairs into small and large edited-region groups using the size threshold.
    Leave out pairs whose edited area is unknown.
    """
    small_region_pairs = []
    large_region_pairs = []
    for pair in pairs:
        if pair.changed_region_area_ratio is None:
            continue
        if pair.changed_region_area_ratio < small_region_threshold:
            small_region_pairs.append(pair)
        else:
            large_region_pairs.append(pair)
    return small_region_pairs, large_region_pairs
