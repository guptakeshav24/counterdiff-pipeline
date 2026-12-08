#!/usr/bin/env python3
"""Repeat the edit and checker steps for one row and print their results.
Use the real helpers, but do not call build_sibling_pair or build its masks and saved pairs.
Keep these steps in sync with the builder when it changes.

Usage:
    python scripts/debug_sibling_row.py --config configs/default.yaml --row-id 001ca3cb_0_00003_png --target-property replacement
"""

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from counterdiff.checkers._detection import extract_subject
from counterdiff.checkers.registry import run_all_checkers
from counterdiff.llm.instruction_writer import write_sibling_instruction
from counterdiff.pair_construction.sibling import _is_clean
from counterdiff.pipeline import _build_checkers, _build_editing_model, _load_config
from counterdiff.types import Property


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--row-id", required=True)
    parser.add_argument("--target-property", required=True, choices=[p.value for p in Property])
    args = parser.parse_args()

    config = _load_config(Path(args.config))
    with open(config["output"]["filtered_rows_path"], "rb") as f:
        rows = pickle.load(f)
    row = next((r for r in rows if r.row_id == args.row_id), None)
    if row is None:
        raise SystemExit(f"row_id {args.row_id!r} not found in {config['output']['filtered_rows_path']}")
    target_property = Property(args.target_property)

    print(f"row.property={row.property}, row.instruction={row.instruction!r}, row.caption={row.caption!r}")

    instruction_b, target_label_b = write_sibling_instruction(row, target_property)
    print(f"instruction_b={instruction_b!r}")

    target_label_a = row.caption or extract_subject(row.instruction)
    print(f"target_label_a={target_label_a!r}")
    print(f"target_label_b={target_label_b!r}")

    checkers = _build_checkers()
    editing_model = _build_editing_model(config)

    print("Generating edit_a and edit_b (calls the real editing model, same as a real run)...")
    edited_image_a = editing_model.edit(row.input_image, row.instruction)
    edited_image_b = editing_model.edit(row.input_image, instruction_b)
    print(f"edited_image_a={edited_image_a}")
    print(f"edited_image_b={edited_image_b}")

    # The SAME two calls build_sibling_pair makes -- every checker runs on
    # every edit, using whichever checker classes (and whatever fixes) are
    # actually installed right now, not a hand-copied version of their logic.
    results_a = run_all_checkers(
        checkers, row.input_image, edited_image_a, target_label=target_label_a, instruction=row.instruction
    )
    results_b = run_all_checkers(
        checkers, row.input_image, edited_image_b, target_label=target_label_b, instruction=instruction_b
    )

    print("\n--- edit A: every checker's verdict (row.property is the one that should say changed=True) ---")
    for prop, result in results_a.items():
        print(f"  {prop.value}: changed={result.changed}  {result.detail}")

    print("\n--- edit B: every checker's verdict (target_property is the one that should say changed=True) ---")
    for prop, result in results_b.items():
        print(f"  {prop.value}: changed={result.changed}  {result.detail}")

    clean_a, reason_a = _is_clean(results_a, row.property)
    clean_b, reason_b = _is_clean(results_b, target_property)
    print(f"\n=> edit A clean (verified)? {clean_a} {f'({reason_a})' if reason_a else ''}")
    print(f"=> edit B clean (verified)? {clean_b} {f'({reason_b})' if reason_b else ''}")
    print(f"=> pair verified? {clean_a and clean_b}")
    print(
        "\nOpen edited_image_a and edited_image_b above (scp them down, or open directly on "
        "this box) and compare against row.input_image by eye -- that's the fastest way to "
        "tell whether the editing model actually performed these edits at all."
    )


if __name__ == "__main__":
    main()
