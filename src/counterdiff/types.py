from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class Property(str, Enum):
    EXISTENCE = "existence"
    REPLACEMENT = "replacement"
    LOCATION = "location"
    VIEWPOINT = "viewpoint"
    ACTION = "action"


class PairKind(str, Enum):
    SIBLING = "sibling"
    REVERSE = "reverse"


@dataclass(frozen=True)
class CompBenchRow:
    row_id: str
    input_image: Path
    edited_image: Path
    task: str
    instruction: str
    caption: str | None
    mask: Path | None
    property: Property | None


@dataclass(frozen=True)
class CheckerResult:
    property: Property
    changed: bool
    confidence: float
    detail: str = ""


@dataclass(frozen=True)
class MetricResult:
    metric_name: str
    raw_score: float
    changed: bool


@dataclass(frozen=True)
class Pair:
    kind: PairKind
    property: Property
    source_image: Path
    before_image: Path
    after_image: Path
    instruction: str
    checker_results: dict[Property, CheckerResult] = field(default_factory=dict)
    source_row_id: str | None = None
    changed_region_area_ratio: float | None = None


@dataclass(frozen=True)
class ConfusionCounts:
    true_positive: int
    true_negative: int
    false_positive: int
    false_negative: int

    @property
    def precision(self) -> float:
        denom = self.true_positive + self.false_positive
        return self.true_positive / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.true_positive + self.false_negative
        return self.true_positive / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0
