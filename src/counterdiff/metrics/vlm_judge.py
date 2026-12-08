from __future__ import annotations

from pathlib import Path

from counterdiff.llm._openai_client import ask, image_block
from counterdiff.metrics.base import Metric

_PROMPT = (
    "You will see two photos: BEFORE and AFTER an edit was applied to the "
    "first one. Rate how well everything OUTSIDE the edited area was "
    "preserved, on a scale from 0.0 (completely different) to 1.0 "
    "(perfectly preserved). Reply with only the number, nothing else."
)


class VLMJudgeMetric(Metric):
    """Ask a vision-language model how much changed outside the edited area.
    Use its rating as the preservation score.
    """

    name = "vlm_judge"
    higher_score_means_more_similar = True

    def score(self, before_image: Path, after_image: Path, instruction: str | None = None) -> float:
        reply = ask(
            [
                {"type": "text", "text": _PROMPT},
                {"type": "text", "text": "BEFORE:"},
                image_block(before_image),
                {"type": "text", "text": "AFTER:"},
                image_block(after_image),
            ],
            max_tokens=10,
        )
        try:
            value = float(reply)
        except ValueError as exc:
            raise ValueError(f"VLMJudgeMetric expected a plain number, got: {reply!r}") from exc
        return max(0.0, min(1.0, value))


# Ask a separate yes/no question for each preservation aspect.
# This checks specific details instead of asking for one overall rating.
_ASPECTS = [
    "the identity and presence of people or objects the instruction did not mention",
    "their position, pose, and shape",
    "the background and overall scene layout",
    "colors, lighting, and textures",
]

_QA_PROMPT_TEMPLATE = (
    "You will see two photos: BEFORE and AFTER an edit was applied to the "
    "first one, following this instruction: {instruction!r}. "
    "Ignoring whatever the instruction asked to change, look only at this "
    "one aspect: {aspect}. "
    "Did that aspect stay the same between BEFORE and AFTER? "
    "Reply with only 'yes' or 'no', nothing else."
)


class VLMQAJudgeMetric(Metric):
    """Ask one yes/no question for each preservation aspect.
    The score is the fraction answered yes, meaning preserved.
    This needs one model call per aspect rather than one overall rating.
    """

    name = "vlm_qa_judge"
    higher_score_means_more_similar = True

    def score(self, before_image: Path, after_image: Path, instruction: str | None = None) -> float:
        instruction_text = instruction or "an edit"
        preserved_count = 0
        for aspect in _ASPECTS:
            prompt = _QA_PROMPT_TEMPLATE.format(instruction=instruction_text, aspect=aspect)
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
                preserved_count += 1
            elif not answer.startswith("no"):
                raise ValueError(f"VLMQAJudgeMetric expected 'yes' or 'no', got: {reply!r}")
        return preserved_count / len(_ASPECTS)
