"""Pydantic v2 contracts for T0 pattern analysis and walk-forward picks."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import Field, HttpUrl, field_validator, model_validator

from .models import ContractModel, PricePoint, normalize_ticker_code


class T0PhaseMetric(ContractModel):
    id: str
    phase: Literal["pre_t0", "launch"]
    label: str
    unit: str
    winner_median: float
    control_median: float
    diff: float
    direction: Literal["higher", "lower", "neutral"]
    insight: str

    @model_validator(mode="after")
    def metric_invariants(self) -> T0PhaseMetric:
        expected_diff = round(self.winner_median - self.control_median, 3)
        if abs(self.diff - expected_diff) > 0.001:
            raise ValueError("diff must equal rounded winner_median minus control_median")
        expected_direction = "higher" if expected_diff > 0 else "lower" if expected_diff < 0 else "neutral"
        if self.direction != expected_direction:
            raise ValueError("direction must match the median difference")
        return self


class T0WinnerCase(ContractModel):
    ticker: str = Field(pattern=r"^[0-9A-Z]{6}$")
    name: str
    market: Literal["KOSPI", "KOSDAQ"]
    sector: str
    t0_date: date
    t0_price: int = Field(gt=0)
    current_price: int = Field(gt=0)
    gain_from_t0_pct: float
    return_60d_from_t0_pct: float | None = None
    days_to_ma20: int | None = Field(default=None, ge=0)
    launch_smart_flow_mcap_pct: float = 0.0
    launch_signals: list[str] = Field(default_factory=list)
    naver_url: HttpUrl

    @field_validator("ticker", mode="before")
    @classmethod
    def normalize_ticker(cls, value: object) -> object:
        return normalize_ticker_code(value)

    @model_validator(mode="after")
    def gain_matches_prices(self) -> T0WinnerCase:
        expected = (self.current_price / self.t0_price - 1) * 100
        if abs(self.gain_from_t0_pct - expected) > 0.05:
            raise ValueError("gain_from_t0_pct must match t0/current prices")
        return self


class T0BacktestPeriod(ContractModel):
    anchor_date: date
    pick_count: int = Field(ge=0)
    hit_rate_20d_pct: float = Field(ge=0, le=100)
    hit_rate_60d_pct: float = Field(ge=0, le=100)
    avg_return_20d_pct: float
    avg_return_60d_pct: float
    kospi_return_60d_pct: float
    alpha_60d_pct: float
    best_pick_name: str | None = None
    best_pick_return_60d_pct: float | None = None

    @model_validator(mode="after")
    def alpha_matches_returns(self) -> T0BacktestPeriod:
        if abs(self.alpha_60d_pct - round(self.avg_return_60d_pct - self.kospi_return_60d_pct, 2)) > 0.001:
            raise ValueError("alpha_60d_pct must equal rounded average return minus KOSPI return")
        if self.pick_count == 0 and (self.best_pick_name is not None or self.best_pick_return_60d_pct is not None):
            raise ValueError("empty periods cannot have a best pick")
        return self


class T0BacktestReport(ContractModel):
    lookback_label: str
    total_periods: int = Field(ge=0)
    total_picks: int = Field(ge=0)
    hit_rate_20d_pct: float = Field(ge=0, le=100)
    hit_rate_60d_pct: float = Field(ge=0, le=100)
    avg_return_20d_pct: float
    avg_return_60d_pct: float
    kospi_benchmark_60d_pct: float
    alpha_60d_pct: float
    max_drawdown_pct: float = Field(le=0)
    periods: list[T0BacktestPeriod]

    @model_validator(mode="after")
    def report_counts_and_alpha(self) -> T0BacktestReport:
        if self.total_periods != len(self.periods):
            raise ValueError("total_periods must match periods length")
        if self.total_picks != sum(period.pick_count for period in self.periods):
            raise ValueError("total_picks must match period pick counts")
        expected_alpha = round(self.avg_return_60d_pct - self.kospi_benchmark_60d_pct, 2)
        if abs(self.alpha_60d_pct - expected_alpha) > 0.001:
            raise ValueError("report alpha must equal average 60D return minus KOSPI benchmark")
        return self


class T0LowCandidate(ContractModel):
    rank: int = Field(ge=1)
    ticker: str = Field(pattern=r"^[0-9A-Z]{6}$")
    name: str
    market: Literal["KOSPI", "KOSDAQ"]
    sector: str
    current_price: int = Field(gt=0)
    change_1d_pct: float
    market_cap_eok: int = Field(ge=0)
    dist_from_52w_low_pct: float
    dist_from_52w_high_pct: float
    t0_match_score: float = Field(ge=0, le=100)
    grade: Literal["S", "A", "B"]
    rebound_confirmed: bool = False
    matched_signals: list[str] = Field(default_factory=list)
    similar_winners: list[str] = Field(default_factory=list, max_length=3)
    flow_20d_mcap_pct: float = 0.0
    vol_dryup_10_60_ratio: float | None = Field(default=None, ge=0)
    relative_strength_20d_pct: float | None = None
    price_series: list[PricePoint] = Field(min_length=10)
    evidence_reasons: list[str]
    naver_url: HttpUrl

    @field_validator("ticker", mode="before")
    @classmethod
    def normalize_ticker(cls, value: object) -> object:
        return normalize_ticker_code(value)

    @model_validator(mode="after")
    def grade_matches_score(self) -> T0LowCandidate:
        expected = "S" if self.t0_match_score >= 80 else "A" if self.t0_match_score >= 68 else "B"
        if self.grade != expected:
            raise ValueError("grade must match t0_match_score thresholds")
        return self


class T0PatternSnapshotMeta(ContractModel):
    generated_at: datetime
    market_date: date
    data_mode: Literal["live", "sample"]
    market_regime: Literal["BULL", "NEUTRAL", "BEAR"] | None = None
    winner_count: int = Field(ge=0)
    control_count: int = Field(ge=0)
    low_zone_scanned_count: int = Field(ge=0)
    matched_candidate_count: int = Field(ge=0)
    data_sources: list[str]


class T0PatternSnapshot(ContractModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    meta: T0PatternSnapshotMeta
    phase_metrics: list[T0PhaseMetric]
    winner_cases: list[T0WinnerCase] = Field(max_length=10)
    backtest: T0BacktestReport
    matched_low_candidates: list[T0LowCandidate] = Field(max_length=20)

    @model_validator(mode="after")
    def snapshot_invariants(self) -> T0PatternSnapshot:
        if self.meta.matched_candidate_count != len(self.matched_low_candidates):
            raise ValueError("matched_candidate_count must match matched_low_candidates length")
        ranks = [candidate.rank for candidate in self.matched_low_candidates]
        if ranks != list(range(1, len(self.matched_low_candidates) + 1)):
            raise ValueError("matched candidate ranks must be consecutive from 1")
        scores = [candidate.t0_match_score for candidate in self.matched_low_candidates]
        if scores != sorted(scores, reverse=True):
            raise ValueError("matched candidates must be sorted by t0_match_score descending")
        if self.backtest.total_periods != len(self.backtest.periods):
            raise ValueError("backtest total_periods must match periods length")
        return self
