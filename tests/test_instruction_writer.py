from pathlib import Path
from unittest.mock import patch

from counterdiff.llm.instruction_writer import write_sibling_instruction
from counterdiff.types import CompBenchRow, Property


def _row() -> CompBenchRow:
    return CompBenchRow(
        row_id="row-1",
        input_image=Path("input.png"),
        edited_image=Path("edited.png"),
        task="add",
        instruction="add a gray fish on the leftmost",
        caption="a gray fish",
        mask=None,
        property=Property.EXISTENCE,
    )


def test_parses_instruction_and_label_from_two_lines():
    with (
        patch("counterdiff.llm.instruction_writer.image_block", return_value={}),
        patch(
            "counterdiff.llm.instruction_writer.ask",
            return_value="Replace the lamp with a potted plant.\nthe lamp",
        ),
    ):
        instruction, target_label = write_sibling_instruction(_row(), Property.REPLACEMENT)
    assert instruction == "Replace the lamp with a potted plant."
    assert target_label == "the lamp"


def test_falls_back_to_extract_subject_when_model_ignores_the_format():
    with (
        patch("counterdiff.llm.instruction_writer.image_block", return_value={}),
        patch(
            "counterdiff.llm.instruction_writer.ask",
            return_value="Replace the lamp with a potted plant.",
        ),
    ):
        instruction, target_label = write_sibling_instruction(_row(), Property.REPLACEMENT)
    assert instruction == "Replace the lamp with a potted plant."
    assert target_label  # Check that a label was found; test_extract_subject.py checks its wording.
