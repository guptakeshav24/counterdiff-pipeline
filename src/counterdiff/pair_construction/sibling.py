"""Make two edits from the same original photo, each targeting a different property.
Use the same editing model and run every checker on both edits.
Keep edits that pass the target check and the allowed side-effect rules.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from counterdiff.checkers._detection import estimate_mask_for_instruction, extract_subject
from counterdiff.checkers.base import Checker
from counterdiff.checkers.registry import run_all_checkers
from counterdiff.editing_model.editor import EditingModel
from counterdiff.llm.instruction_writer import write_sibling_instruction
from counterdiff.pair_construction.small_region_subset import (
    compute_changed_region_area_ratio,
    compute_changed_region_area_ratio_from_array,
)
from counterdiff.types import CheckerResult, CompBenchRow, Pair, PairKind, Property


@dataclass
class SiblingConstructionResult:
    verified_pairs: list[Pair]
    discard_reasons: Counter[str]


def group_rows_by_source_image(rows: list[CompBenchRow]) -> dict[Path, list[CompBenchRow]]:
    grouped: dict[Path, list[CompBenchRow]] = defaultdict(list)
    for row in rows:
        grouped[row.input_image].append(row)
    return grouped


# Allow existence and replacement checks to overlap because they use the same object label.
# Also allow viewpoint edits to trigger replacement or location checks: camera shifts affect both.
# Do not allow the reverse: replacement and location edits must still pass the viewpoint check.
_ENTANGLED_WITH: dict[Property, frozenset[Property]] = {
    Property.EXISTENCE: frozenset({Property.REPLACEMENT}),
    Property.REPLACEMENT: frozenset({Property.EXISTENCE}),
    Property.VIEWPOINT: frozenset({Property.REPLACEMENT, Property.LOCATION}),
}


def _is_clean(results: dict[Property, CheckerResult], targeted_property: Property) -> tuple[bool, str]:
    if not results[targeted_property].changed:
        return False, f"no_change_detected:{targeted_property.value}"
    exempt = _ENTANGLED_WITH.get(targeted_property, frozenset())
    for prop, result in results.items():
        if prop is targeted_property or prop in exempt:
            continue
        if result.changed:
            return False, f"side_effect:{prop.value}"
    return True, ""


def build_sibling_pair(
    row: CompBenchRow,
    target_property: Property,
    editing_model: EditingModel,
    checkers: dict[Property, Checker],
) -> SiblingConstructionResult:
    """Use the row's instruction for edit A.
    Write edit B for target_property and build both edits from the same photo.
    """
    if row.property is None:
        raise ValueError(f"row {row.row_id} has no mapped property, cannot anchor a sibling pair")
    if target_property is row.property:
        raise ValueError("target_property for edit B must differ from row.property (edit A)")

    discard_reasons: Counter[str] = Counter()

    instruction_b, target_label_b = write_sibling_instruction(row, target_property)

    # Generate both edits with the same model.
    # Using CompBench's saved edit for one side would mix two editing methods.
    edited_image_a = editing_model.edit(row.input_image, row.instruction)
    edited_image_b = editing_model.edit(row.input_image, instruction_b)

    # Use the caption for edit A, or find its subject from the instruction if needed.
    # For edit B, use the object label supplied by the instruction writer.
    target_label_a = row.caption or extract_subject(row.instruction)
    results_a = run_all_checkers(
        checkers, row.input_image, edited_image_a, target_label=target_label_a, instruction=row.instruction
    )
    results_b = run_all_checkers(
        checkers, row.input_image, edited_image_b, target_label=target_label_b, instruction=instruction_b
    )

    clean_a, reason_a = _is_clean(results_a, row.property)
    clean_b, reason_b = _is_clean(results_b, target_property)

    if not clean_a:
        discard_reasons[f"edit_a:{reason_a}"] += 1
    if not clean_b:
        discard_reasons[f"edit_b:{reason_b}"] += 1

    if not (clean_a and clean_b):
        return SiblingConstructionResult(verified_pairs=[], discard_reasons=discard_reasons)

    # Edit A already has a mask from the dataset.
    # For edit B, find its subject and estimate a new mask.
    area_ratio_a = compute_changed_region_area_ratio(row.mask) if row.mask is not None else None
    mask_b = estimate_mask_for_instruction(row.input_image, instruction_b)
    area_ratio_b = compute_changed_region_area_ratio_from_array(mask_b) if mask_b is not None else None

    pair_a = Pair(
        kind=PairKind.SIBLING,
        property=row.property,
        source_image=row.input_image,
        before_image=row.input_image,
        after_image=edited_image_a,
        instruction=row.instruction,
        checker_results=results_a,
        source_row_id=row.row_id,
        changed_region_area_ratio=area_ratio_a,
    )
    pair_b = Pair(
        kind=PairKind.SIBLING,
        property=target_property,
        source_image=row.input_image,
        before_image=row.input_image,
        after_image=edited_image_b,
        instruction=instruction_b,
        checker_results=results_b,
        source_row_id=row.row_id,
        changed_region_area_ratio=area_ratio_b,
    )
    return SiblingConstructionResult(verified_pairs=[pair_a, pair_b], discard_reasons=discard_reasons)
