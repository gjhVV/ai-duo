"""Pydantic v2 contracts for the Phase 16 peak exit laboratory."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import Field, HttpUrl, field_validator, model_validator

from .models import ContractModel, PricePoint, normalize_ticker_code


PeakPhase = Literal["pre_peak", "post_peak"]
PeakDirection = Literal["higher", "lower", "neutral"]
ExitStrategyId = Literal[
    "artistic_split_exit",
    "atr_trailing_exit",
    "ma20_break_exit",
    "fixed_tp_sl",
    "buy_and_hold_60d",
]
SellStage = Literal["HOLD_TREND", "SPLIT_SELL_1", "SPLIT_SELL_2", "EXIT_TOP_ALERT"]


class PeakPhaseMetric(ContractModel):
    id: str
    phase: PeakPhase
    label: str
    unit: str
    peaked_median: float
    continued_median: float
    diff: float
    direction: PeakDirection
    insight: str

    @model_validator(mode="after")
    def metric_invariants(self) -> PeakPhaseMetric:
        expected = round(self.peaked_median - self.continued_median, 3)
        if abs(self.diff - expected) > 0.001:
            raise ValueError("diff must equal rounded peaked_median minus continued_median")
        direction = "higher" if expected > 0 else "lower" if expected < 0 else "neutral"
        if self.direction != direction:
            raise ValueError("direction must match the metric difference")
        return self


class ExitStrategyBacktestRow(ContractModel):
    strategy_id: ExitStrategyId
    label: str
    is_recommended: bool = False
    trade_count: int = Field(ge=0)
    win_rate_pct: float = Field(ge=0, le=100)
    avg_net_return_pct: float
    avg_peak_capture_pct: float = Field(ge=0)
    avg_holding_days: float = Field(ge=0)
    max_drawdown_pct: float = Field(le=0)
    avoided_crash_pct: float
    verdict: str


class PeakCaseStudy(ContractModel):
    ticker: str = Field(pattern=r"^[0-9A-Z]{6}$")
    name: str
    market: Literal["KOSPI", "KOSDAQ"]
    sector: str
    peak_date: date
    peak_price: int = Field(gt=0)
    days_to_ma20_break: int | None = Field(default=None, ge=0)
    drawdown_20d_pct: float | None = None
    drawdown_60d_pct: float | None = None
    ma20_gap_at_peak_pct: float
    artistic_exit_capture_pct: float | None = Field(default=None, ge=0)
    top_signals: list[str]
    naver_url: HttpUrl

    @field_validator("ticker", mode="before")
    @classmethod
    def normalize_ticker(cls, value: object) -> object:
        return normalize_ticker_code(value)


class PeakRadarItem(ContractModel):
    rank: int = Field(ge=1)
    ticker: str = Field(pattern=r"^[0-9A-Z]{6}$")
    name: str
    market: Literal["KOSPI", "KOSDAQ"]
    sector: str
    current_price: int = Field(gt=0)
    change_1d_pct: float
    dist_from_52w_high_pct: float
    ma20_gap_pct: float
    flow_5d_eok: float
    volume_ratio_20d: float = Field(ge=0)
    peak_risk_score: float = Field(ge=0, le=100)
    sell_stage: SellStage
    recommended_action: str
    triggered_signals: list[str]
    price_series: list[PricePoint] = Field(min_length=10)
    naver_url: HttpUrl

    @field_validator("ticker", mode="before")
    @classmethod
    def normalize_ticker(cls, value: object) -> object:
        return normalize_ticker_code(value)


class PeakExitSnapshotMeta(ContractModel):
    generated_at: datetime
    market_date: date
    data_mode: Literal["live", "sample"]
    market_regime: Literal["BULL", "NEUTRAL", "BEAR"] | None = None
    peaked_sample_count: int = Field(ge=0)
    continued_sample_count: int = Field(ge=0)
    backtest_trade_count: int = Field(ge=0)
    radar_item_count: int = Field(ge=0)
    recommended_strategy_id: ExitStrategyId
    data_sources: list[str]
    execution_fee_bps_round_trip: float = Field(default=35.0, ge=0)
    execution_slippage_bps_per_side: float = Field(default=0.0, ge=0, lt=10_000)


class PeakExitSnapshot(ContractModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    meta: PeakExitSnapshotMeta
    peak_metrics: list[PeakPhaseMetric]
    strategy_backtests: list[ExitStrategyBacktestRow]
    peak_cases: list[PeakCaseStudy] = Field(max_length=10)
    peak_radar_items: list[PeakRadarItem] = Field(max_length=20)

    @model_validator(mode="after")
    def snapshot_invariants(self) -> PeakExitSnapshot:
        strategy_ids = [row.strategy_id for row in self.strategy_backtests]
        expected_ids = [
            "artistic_split_exit", "atr_trailing_exit", "ma20_break_exit",
            "fixed_tp_sl", "buy_and_hold_60d",
        ]
        if strategy_ids != expected_ids:
            raise ValueError("strategy_backtests must contain the five strategies in contract order")
        if any(row.trade_count != self.meta.backtest_trade_count for row in self.strategy_backtests):
            raise ValueError("all strategy rows must use the same backtest trade sample")
        recommended = [row.strategy_id for row in self.strategy_backtests if row.is_recommended]
        if recommended != [self.meta.recommended_strategy_id]:
            raise ValueError("exactly the metadata recommended strategy must be marked recommended")
        if self.meta.radar_item_count != len(self.peak_radar_items):
            raise ValueError("radar_item_count must match peak_radar_items length")
        ranks = [item.rank for item in self.peak_radar_items]
        if ranks != list(range(1, len(self.peak_radar_items) + 1)):
            raise ValueError("peak radar ranks must be consecutive from 1")
        scores = [item.peak_risk_score for item in self.peak_radar_items]
        if scores != sorted(scores, reverse=True):
            raise ValueError("peak radar items must be sorted by peak_risk_score descending")
        return self
