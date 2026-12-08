"""Apply an edit, then apply an instruction that tries to undo it.
Use the same editing model for both steps.
Compare the final photo with the original to check for changes left behind.
"""

from __future__ import annotations

from dataclasses import dataclass

from counterdiff.checkers._detection import extract_subject
from counterdiff.checkers.base import Checker
from counterdiff.editing_model.editor import EditingModel
from counterdiff.llm.instruction_writer import write_reverse_instruction
from counterdiff.pair_construction.small_region_subset import compute_changed_region_area_ratio
from counterdiff.types import CompBenchRow, Pair, PairKind

REVERSIBLE_TASKS: set[str] = {"add", "remove", "replace", "location", "view", "action"}


@dataclass(frozen=True)
class ReversePairResult:
    pair: Pair
    recovered: bool


def is_reversible(row: CompBenchRow) -> bool:
    return row.task in REVERSIBLE_TASKS and row.property is not None


def build_reverse_pair(
    row: CompBenchRow,
    editing_model: EditingModel,
    checkers: dict[str, Checker],
) -> ReversePairResult:
    """Apply the row's edit and then try to undo it.
    Check the final photo against the original.
    """
    if not is_reversible(row):
        raise ValueError(f"row {row.row_id} (task={row.task}) has no supported semantic inverse")

    forward_edited_image = editing_model.edit(row.input_image, row.instruction)
    reverse_instruction = write_reverse_instruction(row, row.input_image)
    round_tripped_image = editing_model.edit(forward_edited_image, reverse_instruction)

    # Some rows have no caption to name the object.
    # Use the instruction to find a likely subject instead.
    target_label = row.caption or extract_subject(row.instruction)
    checker = checkers[row.property.value]
    drift_result = checker.check(row.input_image, round_tripped_image, target_label=target_label)

    # Use the row's existing mask for the round trip.
    # The edit and its undo are intended to affect the same object.
    area_ratio = compute_changed_region_area_ratio(row.mask) if row.mask is not None else None

    pair = Pair(
        kind=PairKind.REVERSE,
        property=row.property,
        source_image=row.input_image,
        before_image=row.input_image,
        after_image=round_tripped_image,
        instruction=reverse_instruction,
        checker_results={row.property: drift_result},
        source_row_id=row.row_id,
        changed_region_area_ratio=area_ratio,
    )
    recovered = not drift_result.changed
    return ReversePairResult(pair=pair, recovered=recovered)
