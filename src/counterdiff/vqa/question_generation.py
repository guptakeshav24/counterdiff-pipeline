"""Write a question to check whether each edit worked.
Build the answer choices from the instruction, caption, and other captions.
Check that the question can be answered from the edited photo.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

from counterdiff.llm._openai_client import ask, image_block
from counterdiff.types import CompBenchRow


@dataclass(frozen=True)
class VerificationQuestion:
    question: str
    expected_answer: str
    distractor_answers: list[str]


def generate_verification_question(row: CompBenchRow, vocabulary: list[str]) -> VerificationQuestion:
    """Write a question that checks whether this edit happened.
    Include the expected answer and a few wrong choices.
    """
    distractor_pool = [word for word in vocabulary if word != row.caption]
    sample_size = min(3, len(distractor_pool))
    borrowed_distractors = random.sample(distractor_pool, sample_size) if sample_size else []

    prompt = (
        f"An image editing instruction was applied: {row.instruction!r}. "
        f"The thing it changed is: {row.caption!r}.\n\n"
        "Write a short question whose answer would be different before this edit "
        "versus after it, along with the correct answer, so someone could look at "
        "the edited photo and check the edit actually happened. "
        f"Here are some other real answers from similar photos you can borrow as "
        f"wrong-answer options if they fit: {borrowed_distractors}.\n\n"
        'Reply with only JSON in exactly this shape, nothing else: '
        '{"question": "...", "expected_answer": "...", "distractor_answers": ["...", "...", "..."]}'
    )
    reply = ask([{"type": "text", "text": prompt}], max_tokens=300)
    try:
        parsed = json.loads(reply)
        return VerificationQuestion(
            question=parsed["question"],
            expected_answer=parsed["expected_answer"],
            distractor_answers=list(parsed["distractor_answers"]),
        )
    except (json.JSONDecodeError, KeyError) as exc:
        raise ValueError(f"generate_verification_question got a reply it couldn't parse: {reply!r}") from exc


def validate_with_second_model(question: VerificationQuestion, edited_image_path: str) -> bool:
    """Ask a model to answer the question using the edited photo.
    Reject questions that appear wrong or cannot be answered.
    This is a separate request to the same OpenAI model, not an independent model.
    """
    options = [question.expected_answer, *question.distractor_answers]
    random.shuffle(options)
    options_text = "\n".join(f"{i + 1}. {option}" for i, option in enumerate(options))

    prompt = (
        f"Look at this photo and answer the question by picking one option.\n\n"
        f"Question: {question.question}\n{options_text}\n\n"
        "Reply with only the number of your chosen option, nothing else."
    )
    reply = ask([image_block(edited_image_path), {"type": "text", "text": prompt}], max_tokens=10)

    try:
        chosen_index = int(reply.strip()) - 1
        chosen_answer = options[chosen_index]
    except (ValueError, IndexError) as exc:
        raise ValueError(f"validate_with_second_model expected a choice number, got: {reply!r}") from exc

    return chosen_answer == question.expected_answer
