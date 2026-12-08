from __future__ import annotations

from pathlib import Path

from counterdiff.checkers._detection import extract_subject
from counterdiff.llm._openai_client import ask, image_block
from counterdiff.types import CompBenchRow, Property

# Explain each property in plain language.
# The model needs more than a property name to write a useful instruction.
_PROPERTY_DESCRIPTIONS: dict[Property, str] = {
    Property.EXISTENCE: "add a new object to the photo, or remove an object that's already there",
    Property.REPLACEMENT: "swap one object for a different kind of object in the same spot",
    Property.LOCATION: "move an existing object to a different position in the photo",
    Property.VIEWPOINT: "change the camera angle the photo was taken from",
    Property.ACTION: "change what a person or animal in the photo is doing (their pose or action)",
}


def write_sibling_instruction(row: CompBenchRow, target_property: Property) -> tuple[str, str]:
    """Write another edit instruction for the same photo, targeting a different property.
    Also ask the model to name the object it wants to edit.
    This gives the checkers a clearer label than guessing from the instruction.
    """
    description = _PROPERTY_DESCRIPTIONS[target_property]
    prompt = (
        "Here is a photo. Someone already gave this instruction for it: "
        f"{row.instruction!r} (which mainly affects: {row.caption!r}).\n\n"
        f"Write ONE new, different edit instruction for the SAME photo that would "
        f"{description}. It must be a genuinely different edit from the one above, "
        "and it should only do this one thing, nothing else. Name a specific, "
        "concrete object that's actually visible in the photo, not a vague "
        "description like \"the object\" or \"something\".\n\n"
        "Reply with exactly two lines, nothing else:\n"
        "Line 1: the instruction itself, one sentence.\n"
        "Line 2: just the short name of the object involved (2-3 words, e.g. "
        "\"the red lamp\"), with no other text."
    )
    reply = ask([image_block(row.input_image), {"type": "text", "text": prompt}], max_tokens=60)
    lines = [line.strip() for line in reply.splitlines() if line.strip()]
    instruction = lines[0] if lines else reply.strip()
    # Use the second nonempty line as the label, or find the subject if it is missing.
    # Extra lines and other formatting problems are not checked here.
    target_label = lines[1] if len(lines) > 1 else extract_subject(instruction)
    return instruction, target_label


def write_reverse_instruction(row: CompBenchRow, source_image: Path) -> str:
    """Write an instruction to undo the original edit.
    Use the original photo to describe what should be restored.
    """
    prompt = (
        f"Here is a photo. This instruction was applied to it: {row.instruction!r}.\n\n"
        "Write the instruction that would undo this edit and restore the photo to "
        "how it looked before. Be specific and concrete, using what you can actually "
        "see in the photo (e.g. the real original color or position), not a vague "
        "instruction like \"undo the last edit\". "
        "Reply with only the instruction itself, one sentence, nothing else."
    )
    return ask([image_block(source_image), {"type": "text", "text": prompt}], max_tokens=60)
