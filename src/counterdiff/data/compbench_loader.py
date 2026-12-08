"""Load CompBench rows from a CSV or parquet table.
Resolve image and mask paths from image_root.
Leave out rows with no mask or an unsupported task.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from counterdiff.data.property_taxonomy import task_to_property
from counterdiff.types import CompBenchRow


def _resolve_optional_path(value: object, image_root: Path) -> Path | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    return image_root / text


def load_compbench_train_split(
    table_path: Path,
    image_root: Path,
    include_unmapped_tasks: bool = False,
) -> list[CompBenchRow]:
    """Load rows with masks and map each task to a property.
    Skip tasks outside the five supported properties.
    Set include_unmapped_tasks to True to keep those tasks too.
    """
    df = pd.read_csv(table_path) if table_path.suffix == ".csv" else pd.read_parquet(table_path)

    rows: list[CompBenchRow] = []
    for record in df.to_dict(orient="records"):
        mask = _resolve_optional_path(record.get("mask"), image_root)
        if mask is None:
            continue

        task = str(record["task"])
        prop = task_to_property(task)
        if prop is None and not include_unmapped_tasks:
            continue

        # Treat missing captions and the text "nan" as None.
        # Otherwise, checkers search for an object called nan instead of using the instruction.
        # CSV files can store missing values as text, so check both forms.
        caption_value = record.get("caption")
        if pd.isna(caption_value) or str(caption_value).strip().lower() == "nan":
            caption = None
        else:
            caption = str(caption_value)

        rows.append(
            CompBenchRow(
                row_id=str(record["row_id"]),
                input_image=image_root / str(record["input_image"]),
                edited_image=image_root / str(record["edited_image"]),
                task=task,
                instruction=str(record["instruction"]),
                caption=caption,
                mask=mask,
                property=prop,
            )
        )
    return rows


def rows_by_property(rows: list[CompBenchRow]) -> dict[str, list[CompBenchRow]]:
    grouped: dict[str, list[CompBenchRow]] = {}
    for row in rows:
        key = row.property.value if row.property is not None else "excluded"
        grouped.setdefault(key, []).append(row)
    return grouped
