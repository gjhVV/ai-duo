"""Shared result objects and input normalization for screener stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


def number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if result == result and abs(result) != float("inf") else default


def get_metric(stock: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in stock:
            return stock[key]
    return default


@dataclass(frozen=True, slots=True)
class StageResult:
    score: float
    maximum: float
    evidence: tuple[str, ...] = ()
    risks: tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.maximum < 0 or not 0 <= self.score <= self.maximum:
            raise ValueError("stage score must be between zero and its maximum")


@dataclass(frozen=True, slots=True)
class GateResult:
    passed: bool
    checks: Mapping[str, bool]
    failed_reasons: tuple[str, ...]


def grade_for_score(score: float) -> str:
    """Return contract grade: S >=80, A >=68, B otherwise."""
    if score >= 80:
        return "S"
    if score >= 68:
        return "A"
    return "B"
