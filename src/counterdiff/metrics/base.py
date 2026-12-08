from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from counterdiff.types import MetricResult


class Metric(ABC):
    """Score how well an edit preserved the photo.
    All metric types follow this same interface.
    """

    name: str
    higher_score_means_more_similar: bool

    @abstractmethod
    def score(self, before_image: Path, after_image: Path, instruction: str | None = None) -> float:
        """Score the before and after photos.
        The edit instruction is optional input, not a reference answer.
        Metrics may use it to decide what to inspect.
        """
        ...

    def binarize(self, raw_score: float, threshold: float) -> bool:
        """Compare the score with the threshold.
        Return True if the metric reports an unwanted change.
        """
        if self.higher_score_means_more_similar:
            return raw_score < threshold
        return raw_score > threshold

    def evaluate(
        self, before_image: Path, after_image: Path, threshold: float, instruction: str | None = None
    ) -> MetricResult:
        raw_score = self.score(before_image, after_image, instruction=instruction)
        return MetricResult(
            metric_name=self.name,
            raw_score=raw_score,
            changed=self.binarize(raw_score, threshold),
        )
