from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from counterdiff.types import CheckerResult, Property


class Checker(ABC):
    """Check whether one property really changed.
    Use this result as the reference when judging the metrics.
    """

    property: Property

    @abstractmethod
    def check(self, before_image: Path, after_image: Path, **kwargs: object) -> CheckerResult:
        ...
