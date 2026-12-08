"""Ask a vision-language model whether one property changed between two photos.
Use the edit instruction to check sibling edits.
For reverse edits, ask whether that property changed at all.
"""

from __future__ import annotations

from pathlib import Path

from counterdiff.llm._openai_client import ask, image_block

_SPECIFIC_PROMPT = (
    "You will see two photos: BEFORE and AFTER an edit was applied to the "
    "first one, following this instruction: {instruction!r}. "
    "Specifically, did {aspect} change between BEFORE and AFTER, in the "
    "way that instruction describes? Reply with only 'yes' or 'no', "
    "nothing else."
)

_GENERIC_PROMPT = (
    "You will see two photos, BEFORE and AFTER. Ignoring any other "
    "differences, did {aspect} change at all between them? "
    "Reply with only 'yes' or 'no', nothing else."
)


def vlm_detects_change(before_image: Path, after_image: Path, aspect: str, instruction: str | None = None) -> bool:
    """Return True if the model says the named property changed.
    Use the instruction when checking a specific edit; otherwise ask about any change.
    Always ask about this property, not whether some other part of the edit worked.
    """
    prompt = (
        _SPECIFIC_PROMPT.format(instruction=instruction, aspect=aspect)
        if instruction
        else _GENERIC_PROMPT.format(aspect=aspect)
    )
    reply = ask(
        [
            {"type": "text", "text": prompt},
            {"type": "text", "text": "BEFORE:"},
            image_block(before_image),
            {"type": "text", "text": "AFTER:"},
            image_block(after_image),
        ],
        max_tokens=5,
    )
    answer = reply.strip().lower()
    if answer.startswith("yes"):
        return True
    if answer.startswith("no"):
        return False
    raise ValueError(f"vlm_detects_change expected 'yes' or 'no', got: {reply!r}")
