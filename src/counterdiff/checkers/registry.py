from __future__ import annotations

from pathlib import Path

from counterdiff.checkers.base import Checker
from counterdiff.types import CheckerResult, Property


def run_all_checkers(
    checkers: dict[Property, Checker], before_image: Path, after_image: Path, **kwargs: object
) -> dict[Property, CheckerResult]:
    """Run every property checker to catch changes beyond the intended edit.
    Pass extra details, such as the object label, to each checker.
    Checkers ignore details they do not need.
    """
    return {
        prop: checker.check(before_image, after_image, **kwargs)
        for prop, checker in checkers.items()
    }
