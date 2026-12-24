"""Pydantic v2 contract for the Phase 14 high-breakout pullback radar."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import Field, HttpUrl, field_validator, model_validator

from .models import (
    ContractModel,
    DisclosureItem,
    FlowSummary,
    Fundamentals,
    PricePoint,
    QuarterlyFinancialPoint,
    normalize_ticker_code,
)


class PullbackStageScores(ContractModel):
    trend_pullback: float = Field(ge=0, le=35)
    flow_dryup: float = Field(ge=0, le=35)
    catalyst_rebound: float = Field(ge=0, le=30)


class PullbackCandidate(ContractModel):
    rank: int = Field(ge=1)
    ticker: str = Field(pattern=r"^[0-9A-Z]{6}$")
    name: str
    market: Literal["KOSPI", "KOSDAQ"]
    sector: str
    current_price: int = Field(gt=0)
    change_1d_pct: float
    market_cap_eok: int = Field(ge=0)
    avg_value_20d_eok: float = Field(ge=0)
    dist_from_52w_high_pct: float
    dist_from_52w_low_pct: float
    ma20: float = Field(ge=0)
    ma60: float = Field(ge=0)
    volume_ratio_20d: float = Field(ge=0)
    vol_dryup_10_60_ratio: float | None = Field(default=None, ge=0)
    relative_strength_20d_pct: float | None = None
    total_score: float = Field(ge=0, le=100)
    grade: Literal["S", "A", "B"]
    pullback_tier: Literal["A_DOUBLE_PASS", "B_TREND_READY", "C_WATCH"]
    scores: PullbackStageScores
    flow_20d: FlowSummary
    smart_money_5d_eok: float = 0.0
    fundamentals: Fundamentals
    rebound_confirmed: bool = False
    rebound_signals: list[str] = Field(default_factory=list)
    price_series: list[PricePoint] = Field(min_length=10)
    evidence_reasons: list[str]
    risk_notes: list[str]
    quarterly_trend: list[QuarterlyFinancialPoint] = Field(default_factory=list, max_length=4)
    recent_disclosures: list[DisclosureItem] = Field(default_factory=list, max_length=5)
    naver_url: HttpUrl

    @field_validator("ticker", mode="before")
    @classmethod
    def normalize_ticker(cls, value: object) -> object:
        return normalize_ticker_code(value)

    @model_validator(mode="after")
    def score_and_grade_match(self) -> PullbackCandidate:
        score_sum = (
            self.scores.trend_pullback
            + self.scores.flow_dryup
            + self.scores.catalyst_rebound
        )
        if abs(self.total_score - score_sum) > 0.2:
            raise ValueError("total_score must match the pullback stage score sum within 0.2")
        expected = "S" if self.total_score >= 80 else "A" if self.total_score >= 68 else "B"
        if self.grade != expected:
            raise ValueError("grade must match the total_score thresholds")
        return self


class PullbackSnapshotMeta(ContractModel):
    generated_at: datetime
    market_date: date
    data_mode: Literal["live", "sample"]
    market_regime: Literal["BULL", "NEUTRAL", "BEAR"] | None = None
    universe_count: int = Field(ge=0)
    stage1_passed_count: int = Field(ge=0)
    pullback_qualified_count: int = Field(ge=0)
    final_candidate_count: int = Field(ge=0)
    data_sources: list[str]

    @model_validator(mode="after")
    def counts_are_ordered(self) -> PullbackSnapshotMeta:
        if self.stage1_passed_count > self.universe_count:
            raise ValueError("stage1_passed_count cannot exceed universe_count")
        if self.final_candidate_count > self.pullback_qualified_count:
            raise ValueError("final_candidate_count cannot exceed pullback_qualified_count")
        return self


class PullbackSnapshot(ContractModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    meta: PullbackSnapshotMeta
    candidates: list[PullbackCandidate]

    @model_validator(mode="after")
    def candidate_order_and_counts(self) -> PullbackSnapshot:
        if self.meta.final_candidate_count != len(self.candidates):
            raise ValueError("meta.final_candidate_count must match candidates length")
        if [item.rank for item in self.candidates] != list(range(1, len(self.candidates) + 1)):
            raise ValueError("candidate ranks must be consecutive from 1")
        scores = [item.total_score for item in self.candidates]
        if scores != sorted(scores, reverse=True):
            raise ValueError("candidates must be sorted by total_score descending")
        return self
