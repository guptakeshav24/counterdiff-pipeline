#!/usr/bin/env python3
"""Downloads CompBench's train split from Hugging Face.

The raw dataset stores images as embedded bytes inside parquet files,
not as file paths, so this script downloads each shard, saves every
input/edited/mask image as its own PNG and writes a CSV pointing at them.

Usage:
    python scripts/download_compbench.py --output-dir <path_to_outout_directory>
"""

import argparse
import csv
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

REPO = "BohanJia/CompBench"
SHARD_COUNT = 7
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def safe_stem(image_path: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", image_path).strip("_")


def download_shard(index: int, raw_dir: Path) -> Path:
    filename = f"train-{index:05d}-of-{SHARD_COUNT:05d}.parquet"
    dest = raw_dir / filename
    if not dest.exists():
        url = f"https://huggingface.co/datasets/{REPO}/resolve/main/data/{filename}"
        print(f"downloading {filename} ...")
        urllib.request.urlretrieve(url, dest)
    return dest


def save_image_bytes(image_dict, dest_path: Path) -> bool:
    if image_dict is None:
        return False
    data = image_dict.get("bytes") if isinstance(image_dict, dict) else None
    if data is None:
        return False
    dest_path.write_bytes(data)
    return True


RELEVANT_TASKS = ["add", "remove", "replace", "location", "view", "action"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Stop once this many raw rows have been pulled, instead of downloading all 7 shards. "
        "The shards are stored in contiguous task blocks, not shuffled, so this alone tends to "
        "just give you more of one task, use --per-task-limit for an actually diverse sample.",
    )
    parser.add_argument(
        "--per-task-limit",
        type=int,
        default=None,
        help="Stop each of the 6 tasks this pipeline uses (add, remove, replace, location, view, "
        "action) once it has this many rows, and skip every other task entirely. Scans shards "
        "until every task hits its cap or the shards run out.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Where to write compbench_train.csv and compbench_images/. Defaults to this repo's "
        "data/ folder; pass an absolute path (e.g. a shared filesystem mount) to write elsewhere.",
    )
    args = parser.parse_args()
    if args.limit is not None and args.per_task_limit is not None:
        parser.error("--limit and --per-task-limit are mutually exclusive")

    data_dir = args.output_dir
    raw_dir = data_dir / "_raw_parquet"
    image_root = data_dir / "compbench_images"
    table_path = data_dir / "compbench_train.csv"

    raw_dir.mkdir(parents=True, exist_ok=True)
    image_root.mkdir(parents=True, exist_ok=True)

    rows_out = []
    seen_stems: set[str] = set()
    total = 0
    per_task_counts: dict[str, int] = {task: 0 for task in RELEVANT_TASKS}

    def per_task_done() -> bool:
        return args.per_task_limit is not None and all(
            count >= args.per_task_limit for count in per_task_counts.values()
        )

    for shard_index in range(SHARD_COUNT):
        if args.limit is not None and total >= args.limit:
            break
        if per_task_done():
            break
        shard_path = download_shard(shard_index, raw_dir)
        df = pd.read_parquet(shard_path)
        print(f"shard {shard_index}: {len(df)} rows")

        for _, row in df.iterrows():
            if args.limit is not None and total >= args.limit:
                break
            if per_task_done():
                break

            task = str(row["task"])
            if args.per_task_limit is not None:
                if task not in per_task_counts:
                    continue  # not one of the 6 tasks we map to a property, skip entirely
                if per_task_counts[task] >= args.per_task_limit:
                    continue  # this task already has enough, keep scanning for the others

            stem = safe_stem(str(row["image_path"]))
            if stem in seen_stems:
                stem = f"{stem}_{total}"
            seen_stems.add(stem)

            input_path = image_root / f"{stem}__input.png"
            edited_path = image_root / f"{stem}__edited.png"
            mask_path = image_root / f"{stem}__mask.png"

            save_image_bytes(row["input_image"], input_path)
            save_image_bytes(row["edited_image"], edited_path)
            has_mask = save_image_bytes(row["mask"], mask_path)

            # Write missing captions as empty fields instead of the text "nan".
            # Pandas reads both as missing by default, but empty fields are clearer.
            caption = row["caption"]
            if pd.isna(caption):
                caption = ""

            rows_out.append(
                {
                    "row_id": stem,
                    "input_image": input_path.name,
                    "edited_image": edited_path.name,
                    "task": task,
                    "instruction": row["instruction"],
                    "caption": caption,
                    "mask": mask_path.name if has_mask else "",
                }
            )
            total += 1
            if task in per_task_counts:
                per_task_counts[task] += 1

        # Free disk space as we go rather than keeping every shard around.
        shard_path.unlink()

    if args.per_task_limit is not None:
        print("Per-task counts:", per_task_counts)

    with open(table_path, "w", newline="") as f:
        fieldnames = ["row_id", "input_image", "edited_image", "task", "instruction", "caption", "mask"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    raw_dir.rmdir()
    print(f"\nWrote {len(rows_out)} rows to {table_path}")
    print(f"Images saved under {image_root}")
    missing_mask = sum(1 for r in rows_out if not r["mask"])
    print(f"Rows with no mask: {missing_mask} / {len(rows_out)}")
    print("\nRun scripts/generate_missing_masks.py next to fill in masks for")
    print("the location/view/action rows CompBench doesn't ship one for.")


if __name__ == "__main__":
    main()
