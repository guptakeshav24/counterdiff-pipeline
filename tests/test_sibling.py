from pathlib import Path
from unittest.mock import patch

from counterdiff.pair_construction.sibling import build_sibling_pair
from counterdiff.types import CheckerResult, CompBenchRow, Property


def _row(caption: str | None, instruction: str = "add a dog to the photo") -> CompBenchRow:
    return CompBenchRow(
        row_id="row-1",
        input_image=Path("input.png"),
        edited_image=Path("edited.png"),
        task="add",
        instruction=instruction,
        caption=caption,
        mask=None,
        property=Property.EXISTENCE,
    )


class _FakeEditingModel:
    def edit(self, input_image: Path, instruction: str) -> Path:
        return Path(f"edited_{hash(instruction) % 1000}.png")


def test_edit_b_gets_its_own_target_label_not_edit_as():
    """Edit B may target a different object from edit A.
    Give each edit's checkers its own object label.
    Reusing edit A's label could make the checkers miss edit B's change.
    """
    row = _row(caption="a dog")
    seen_target_labels = []

    def fake_run_all_checkers(checkers, before_image, after_image, **kwargs):
        seen_target_labels.append(kwargs.get("target_label"))
        return {prop: CheckerResult(property=prop, changed=True, confidence=1.0) for prop in checkers}

    with (
        patch(
            "counterdiff.pair_construction.sibling.write_sibling_instruction",
            return_value=("swap the lamp for a potted plant", "the lamp"),
        ),
        patch("counterdiff.pair_construction.sibling.run_all_checkers", side_effect=fake_run_all_checkers),
        patch("counterdiff.pair_construction.sibling.estimate_mask_for_instruction", return_value=None),
    ):
        build_sibling_pair(
            row,
            Property.REPLACEMENT,
            _FakeEditingModel(),
            checkers={Property.EXISTENCE: object(), Property.REPLACEMENT: object()},
        )

    target_label_a, target_label_b = seen_target_labels
    assert target_label_a == "a dog"
    assert target_label_b == "the lamp"
