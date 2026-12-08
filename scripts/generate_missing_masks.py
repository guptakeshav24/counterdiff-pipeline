#!/usr/bin/env python3
"""
Fill missing viewpoint masks with full-frame masks.
For location and action, find the subject with OWL-ViT and make its mask with SAM.

Usage:
    python scripts/generate_missing_masks.py --data-dir <path-to-data-directory>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
from PIL import Image

from counterdiff.checkers._detection import detect_subject, segment_with_box

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class MissingMaskGenerator:
    """Fill missing mask entries in a returned DataFrame and save mask PNGs.
    run() leaves the input CSV unchanged; main() saves the updated CSV.
    """

    def __init__(self, csv_path: Path, image_root: Path) -> None:
        self.csv_path = csv_path
        self.image_root = image_root

    def fill_view_tasks_with_fullframe_masks(self, df: pd.DataFrame) -> int:
        needs_mask = (df["mask"].isna() | (df["mask"] == "")) & (df["task"] == "view")
        filled = 0
        for idx, row in df[needs_mask].iterrows():
            image_path = self.image_root / row["input_image"]
            with Image.open(image_path) as img:
                width, height = img.size
            full_mask = Image.fromarray(np.full((height, width), 255, dtype=np.uint8), mode="L")
            mask_filename = row["row_id"] + "__mask_fullframe.png"
            full_mask.save(self.image_root / mask_filename)
            df.at[idx, "mask"] = mask_filename
            filled += 1
        return filled

    def fill_location_and_action_tasks_with_detected_masks(self, df: pd.DataFrame) -> tuple[int, int]:
        needs_mask = (df["mask"].isna() | (df["mask"] == "")) & (df["task"].isin(["location", "action"]))
        found, missing = 0, 0
        for idx, row in df[needs_mask].iterrows():
            image_path = self.image_root / row["input_image"]
            detection = detect_subject(image_path, row["instruction"])
            if detection is None:
                missing += 1
                continue
            mask_array = segment_with_box(image_path, detection.box)
            mask_image = Image.fromarray(mask_array.astype(np.uint8) * 255, mode="L")
            mask_filename = row["row_id"] + "__mask_generated.png"
            mask_image.save(self.image_root / mask_filename)
            df.at[idx, "mask"] = mask_filename
            found += 1
        return found, missing

    def run(self) -> pd.DataFrame:
        """Fills in whatever masks it can and returns the mutated
        DataFrame. Doesn't write anything back to self.csv_path --
        that's the caller's call to make."""
        df = pd.read_csv(self.csv_path)
        needs_mask_count = ((df["mask"].isna()) | (df["mask"] == "")).sum()
        print(f"{needs_mask_count} rows need a mask")
        if needs_mask_count == 0:
            return df

        view_filled = self.fill_view_tasks_with_fullframe_masks(df)
        print(f"view: {view_filled} filled with full-frame masks")

        found, missing = self.fill_location_and_action_tasks_with_detected_masks(df)
        print(f"location/action: {found} filled via OWL-ViT+SAM, {missing} could not be localized")

        return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Where compbench_train.csv and compbench_images/ live (must match whatever "
        "--output-dir download_compbench.py was run with). Defaults to this repo's data/ folder.",
    )
    args = parser.parse_args()
    csv_path = args.data_dir / "compbench_train.csv"
    image_root = args.data_dir / "compbench_images"

    df = MissingMaskGenerator(csv_path=csv_path, image_root=image_root).run()
    df.to_csv(csv_path, index=False)
    print(f"Updated {csv_path}\n")


if __name__ == "__main__":
    main()
