#!/usr/bin/env python3
"""EDA for CompBench's real train split (the ~2,905-row CSV).
 After the task -> property filtering funnel, fills in
missing masks.

Run:
    python3 scripts/preprocess_and_eda.py --data-dir <path-to-data-directory>

"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from generate_missing_masks import MissingMaskGenerator

OUTPUT_PATH = Path(__file__).parent / "eda_results.md"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Match the pipeline's task-to-property mapping for the report's counts.
# Mask generation below still depends on the pipeline's detection helpers.
TASK_TO_PROPERTY: dict[str, str] = {
    "add": "existence",
    "remove": "existence",
    "replace": "replacement",
    "location": "location",
    "view": "viewpoint",
    "action": "action",
}
EXCLUDED_TASKS: set[str] = {"implicit_reasoning", "multi_object_add", "multi_object_remove"}


def is_missing(value: object) -> bool:
    if pd.isna(value):
        return True
    return str(value).strip().lower() in ("", "nan")


def mask_caption_availability(df, task_pct_df):
    # 2. Mask / caption availability by task.
    print("\n\n## 2. Mask and caption availability by task\n")
    df["mask_missing"] = df["mask"].apply(is_missing)
    df["caption_missing"] = df["caption"].apply(is_missing)

    # Prepare target lists for structured summary instead of in-place df assignment issues
    mask_avail = {}
    cap_avail = {}

    for task, group in df.groupby("task"):
        n = len(group)
        mask_present = int((~group["mask_missing"]).sum())
        cap_present = int((~group["caption_missing"]).sum())
        mask_avail[task] = f"{round(mask_present / n * 100, 2):.2f}%"
        cap_avail[task] = f"{round(cap_present / n * 100, 2):.2f}%"

    task_pct_df["Mask Present"] = pd.Series(mask_avail)
    task_pct_df["Caption Present"] = pd.Series(cap_avail)
    print(task_pct_df.to_markdown())


def property_mapping_and_filtering(df):
    # 3. Task -> property mapping and filtering (task filter only, no mask filter yet).
    # Mirrors compbench_loader.py: a row whose task doesn't map to one of
    # the 5 properties is dropped, whether that's because it's one of the
    # 3 known excluded tasks, an unrecognized task string, or a missing
    # (NaN) task -- `str(NaN)` becomes the literal "nan", which also
    # doesn't map to a property there.
    print("\n\n## 3. Task -> property mapping and filtering funnel\n")
    df["property"] = df["task"].map(TASK_TO_PROPERTY)
    excluded = df[df["task"].isin(EXCLUDED_TASKS)]
    unknown_tasks = sorted({str(t) for t in df["task"]} - set(TASK_TO_PROPERTY) - EXCLUDED_TASKS)
    mapped = df[df["property"].notna()]
    unrecognized_or_missing = len(df) - len(excluded) - len(mapped)

    print(f"Rows on excluded tasks ({', '.join(sorted(EXCLUDED_TASKS))}): {len(excluded)}")
    print(f"Rows with an unrecognized or missing task (dropped): {unrecognized_or_missing}")
    if unknown_tasks:
        print(f"WARNING: task values seen that are neither mapped nor excluded: {unknown_tasks}")
    print(f"Rows after task filter (mapped to one of the 5 properties): {len(mapped)}\n")

    # Summarize property counts in a table
    property_counts = mapped["property"].value_counts().to_frame(name="Count")
    print("Rows per property after task filter\n")
    print(property_counts.to_markdown())

    return mapped


def mask_generation_results(mapped):
    # Report mask availability after main() fills missing masks.
    # There is no need to run generate_missing_masks.py separately.
    print("\n\n## 4. Mask generation results\n")
    print(
        "existence/replacement lose nothing here since they ship with native masks; action/location drop "
        "rows where OWL-ViT could not localize a subject from the instruction text (the loader drops any "
        "row still missing a mask after the backfill step).\n"
    )
    after_mask_filter = mapped[~mapped["mask_missing"]]
    print(f"Rows after mask filter: {len(after_mask_filter)}\n")

    final_counts = after_mask_filter["property"].value_counts().to_frame(name="Count")
    print("Final rows per property, after task filter and mask filter\n")
    print(final_counts.to_markdown())

    failure_rows = []
    for task in ("location", "action"):
        sub = mapped[mapped["task"] == task]
        n = len(sub)
        present = int((~sub["mask_missing"]).sum())
        missing = n - present
        failure_rows.append(
            {
                "task": task,
                "rows": n,
                "mask present (detection succeeded)": present,
                "mask missing (detection failed)": missing,
                "failure rate": f"{missing / n * 100:.1f}%",
            }
        )
    failure_df = pd.DataFrame(failure_rows).set_index("task")
    print("\n\nOWL-ViT+SAM detection failure rate for location/action\n")
    print(failure_df.to_markdown())


def instruction_length_by_task(df):
    # 5. Instruction length (word count).
    print("\n\n## 5. Instruction length (word count)\n")
    instruction_missing = df["instruction"].apply(is_missing)
    if instruction_missing.any():
        print(f"Excluding {int(instruction_missing.sum())} row(s) with a missing `instruction` from this section.\n")
    with_instruction = df[~instruction_missing].copy()
    with_instruction["instruction_words"] = with_instruction["instruction"].str.split().apply(len)

    stats = with_instruction.groupby("task")["instruction_words"].agg(["count", "mean", "median", "min", "max"])
    stats["mean"] = stats["mean"].round(1)
    overall = with_instruction["instruction_words"]
    stats.loc["overall"] = [len(with_instruction), round(overall.mean(), 1), overall.median(), overall.min(), overall.max()]
    print(stats.to_markdown())


def source_image_reuse(df):
    # 6. Source-image reuse (rows sharing the same input_image).
    print("\n\n## 6. Source-image reuse (rows sharing the same input_image)\n")
    per_image_counts = df["input_image"].value_counts()
    print(f"Unique source images: {df['input_image'].nunique()}")
    print(
        f"Rows per source image: mean={per_image_counts.mean():.2f}, "
        f"median={per_image_counts.median():.0f}, max={per_image_counts.max()}\n"
    )
    dist = per_image_counts.value_counts().sort_index().to_frame(name="number of such source images")
    dist.index.name = "rows sharing 1 source image"
    print(dist.to_markdown())


def sanity_checks(df):
    # 7. Sanity checks.
    print("\n\n## 7. Sanity checks\n")
    print(f"- Duplicate `row_id` values: {int(df['row_id'].duplicated().sum())}")
    print(f"- Rows with missing `instruction`: {int(df['instruction'].apply(is_missing).sum())}")
    print(f"- Rows with missing `task`: {int(df['task'].apply(is_missing).sum())}")



class _TeeWriter:
    """Writes to multiple streams at once, e.g. stdout and an in-memory
    buffer, so a single print() call can both echo to the terminal and be
    captured for eda_results.md."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Where compbench_train.csv (and optionally compbench_images/) live. "
        "Defaults to this repo's data/ folder.",
    )
    args = parser.parse_args()
    csv_path = args.data_dir / "compbench_train.csv"
    image_root = args.data_dir / "compbench_images"

    buffer = io.StringIO()
    with contextlib.redirect_stdout(_TeeWriter(sys.stdout, buffer)):
        df = pd.read_csv(csv_path)

        print("# CompBench train split -- EDA")
        print(f"\nSource: `{csv_path}`")
        print(f"Total raw rows: **{len(df)}**\n")

        # 1. Raw task counts, before any filtering.
        print("## 1. Raw row count per task (before any filtering)\n")
        task_counts = df["task"].value_counts()
        total = task_counts.sum()
        task_pct_df = pd.DataFrame(
            {
                "Count": task_counts,
                "Percentage": (task_counts / total * 100).round(2).map("{:.2f}%".format),
            }
        )
        print(task_pct_df.to_markdown())

        mask_caption_availability(df, task_pct_df)
        mapped = property_mapping_and_filtering(df)

        # Doesn't touch compbench_train.csv on disk -- this script's own
        # output is compbench_train_filtered.csv below.
        df = MissingMaskGenerator(csv_path=csv_path, image_root=image_root).run()
        df["mask_missing"] = df["mask"].apply(is_missing)
        df["property"] = df["task"].map(TASK_TO_PROPERTY)
        mapped = df[df["property"].notna()]

        mask_generation_results(mapped)

        # Mirror compbench_loader.py's `if mask is None: continue` -- rows
        # still missing a mask after generation never become a
        # CompBenchRow, so drop them here too before the remaining
        # sections, which should reflect what the pipeline actually sees.
        df = mapped[~mapped["mask_missing"]].copy()

        filtered_csv_path = args.data_dir / "compbench_train_filtered.csv"
        df.drop(columns=["mask_missing", "property"]).to_csv(filtered_csv_path, index=False)
        print(f"\nFinal filtered dataset ({len(df)} rows) to `{filtered_csv_path}`\n")

        instruction_length_by_task(df)
        source_image_reuse(df)
        sanity_checks(df)

    OUTPUT_PATH.write_text(buffer.getvalue())
    print(f"\nUpdated {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
