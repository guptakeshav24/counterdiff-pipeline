"""Share the OpenAI client and helpers for text and image requests.
Keep API setup in one place for the project's model calls.
"""

from __future__ import annotations

import base64
from pathlib import Path

DEFAULT_MODEL = "gpt-4o"

_client = None


def get_client():
    """Create the OpenAI client once and reuse it.
    Read the API key from the OPENAI_API_KEY environment variable.
    """
    global _client
    if _client is None:
        import openai

        _client = openai.OpenAI()
    return _client


def image_block(path: Path) -> dict:
    """Read a photo from disk.
    Package it in the image format expected by the OpenAI API.
    """
    data = base64.standard_b64encode(Path(path).read_bytes()).decode("utf-8")
    suffix = Path(path).suffix.lower()
    media_type = "image/png" if suffix == ".png" else "image/jpeg"
    return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}}


def ask(content_blocks: list[dict], model: str = DEFAULT_MODEL, max_tokens: int = 300) -> str:
    """Send text and optional images to OpenAI.
    Return the model's plain-text reply.
    """
    client = get_client()
    response = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": content_blocks}],
    )
    return response.choices[0].message.content.strip()
