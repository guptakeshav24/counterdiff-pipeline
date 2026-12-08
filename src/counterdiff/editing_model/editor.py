from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class EditingModel(ABC):
    """Take a photo and an instruction, then return the edited photo's path.
    Each editing model follows this same interface.
    """

    @abstractmethod
    def edit(self, image: Path, instruction: str) -> Path:
        ...
