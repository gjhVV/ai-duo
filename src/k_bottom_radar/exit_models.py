"""Pydantic v2 models for the Exit Monitor v1.0.0 JSON contract."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator

from .models import normalize_ticker_code


SchemaVersion = Literal["1.0.0"]
ExitStatus = Literal["HOLD", "TAKE_PROFIT", "EXIT_ALERT"]

EXIT_ALERT_SIGNALS = (
    "stop_loss_hit",
    "trailing_stop_hit",
    "below_ma20",
    "flow_reversal",
    "climax_volume",
    "overhang_alert",
    "time_stop_hit",
    "zombie_stagnant",
)
TAKE_PROFIT_SIGNALS = ("take_profit_1_hit", "take_profit_2_hit", "overheated_ma20")
EXIT_URGENCY = {"EXIT_ALERT": 0, "TAKE_PROFIT": 1, "HOLD": 2}


class ExitContractModel(BaseModel):
    """Base model that rejects unknown Exit Monitor contract fields."""

    model_config = ConfigDict(extra="forbid")


class WatchlistPosition(ExitContractModel):
    ticker: str = Field(pattern=r"^[0-9A-Z]{6}$")
    name: str = ""
    avg_buy_price: int = Field(gt=0)
    buy_date: date
    shares: int = Field(default=0, ge=0)
    stop_loss_pct: float = Field(default=-8.0, le=0)
    take_profit_1_pct: float = Field(default=18.0, ge=0)
    take_profit_2_pct: float = Field(default=40.0, ge=0)
    trailing_stop_pct: float = Field(default=-11.0, le=0)
    use_atr_trailing: bool = False
    notes: str = ""

    @field_validator("ticker", mode="before")
    @classmethod
    def normalize_ticker(cls, value: object) -> object:
        return normalize_ticker_code(value)


class Watchlist(ExitContractModel):
    schema_version: SchemaVersion
    positions: list[WatchlistPosition]


class ExitSignals(ExitContractModel):
    stop_loss_hit: bool = False
    trailing_stop_hit: bool = False
    below_ma20: bool = False
    flow_reversal: bool = False
    climax_volume: bool = False
    overhang_alert: bool = False
    time_stop_hit: bool = False
    zombie_stagnant: bool = False
    take_profit_1_hit: bool = False
    take_profit_2_hit: bool = False
    overheated_ma20: bool = False


class ExitPricePoint(ExitContractModel):
    date: str = Field(pattern=r"^\d{2}-\d{2}$")
    close: int = Field(gt=0)
    ma20: float = Field(ge=0)


class ExitPosition(ExitContractModel):
    ticker: str = Field(pattern=r"^[0-9A-Z]{6}$")
    name: str
    market: Literal["KOSPI", "KOSDAQ"]
    sector: str
    avg_buy_price: int = Field(gt=0)
    buy_date: date
    shares: int = Field(ge=0)
    holding_trading_days: int = Field(ge=0)
    current_price: int = Field(gt=0)
    change_1d_pct: float
    return_pct: float
    net_return_pct: float | None = None
    atr_20d_pct: float | None = Field(default=None, ge=0)
    dynamic_trailing_stop_pct: float | None = Field(default=None, le=0)
    peak_price_since_buy: int = Field(gt=0)
    drawdown_from_peak_pct: float = Field(le=0)
    dist_from_52w_high_pct: float
    ma20: float = Field(ge=0)
    volume_ratio_20d: float = Field(ge=0)
    flow_5d_eok: float
    flow_20d_eok: float
    suggested_stop_price: int = Field(gt=0)
    status: ExitStatus
    action_label: str
    signals: ExitSignals
    reasons: list[str] = Field(min_length=1, max_length=4)
    notes: str = ""
    naver_url: HttpUrl
    price_series: list[ExitPricePoint] = Field(min_length=1, max_length=20)

    @field_validator("ticker", mode="before")
    @classmethod
    def normalize_ticker(cls, value: object) -> object:
        return normalize_ticker_code(value)

    @model_validator(mode="after")
    def state_matches_signals(self) -> ExitPosition:
        alert = any(getattr(self.signals, name) for name in EXIT_ALERT_SIGNALS)
        take_profit = any(getattr(self.signals, name) for name in TAKE_PROFIT_SIGNALS)
        if self.status == "EXIT_ALERT" and not alert:
            raise ValueError("EXIT_ALERT requires at least one alert signal")
        if self.status == "TAKE_PROFIT" and (alert or not take_profit):
            raise ValueError("TAKE_PROFIT requires a profit signal and no alert signals")
        if self.status == "HOLD" and (alert or take_profit):
            raise ValueError("HOLD requires all alert and take-profit signals to be false")
        return self


class ExitSnapshotMeta(ExitContractModel):
    generated_at: datetime
    market_date: date
    data_mode: Literal["live", "sample"]
    total_positions: int = Field(ge=0)
    hold_count: int = Field(ge=0)
    take_profit_count: int = Field(ge=0)
    exit_alert_count: int = Field(ge=0)
    data_sources: list[str]
    market_regime: Literal["BULL", "NEUTRAL", "BEAR"] | None = None

    @model_validator(mode="after")
    def status_counts_sum(self) -> ExitSnapshotMeta:
        if self.hold_count + self.take_profit_count + self.exit_alert_count != self.total_positions:
            raise ValueError("status counts must sum to total_positions")
        return self


class ExitSnapshot(ExitContractModel):
    schema_version: SchemaVersion
    meta: ExitSnapshotMeta
    positions: list[ExitPosition]

    @model_validator(mode="after")
    def snapshot_invariants(self) -> ExitSnapshot:
        if self.meta.total_positions != len(self.positions):
            raise ValueError("meta.total_positions must match positions length")
        actual_counts = {
            "HOLD": sum(position.status == "HOLD" for position in self.positions),
            "TAKE_PROFIT": sum(position.status == "TAKE_PROFIT" for position in self.positions),
            "EXIT_ALERT": sum(position.status == "EXIT_ALERT" for position in self.positions),
        }
        if (
            self.meta.hold_count != actual_counts["HOLD"]
            or self.meta.take_profit_count != actual_counts["TAKE_PROFIT"]
            or self.meta.exit_alert_count != actual_counts["EXIT_ALERT"]
        ):
            raise ValueError("meta status counts must match the positions")
        ordering = [
            (EXIT_URGENCY[position.status], -position.return_pct)
            for position in self.positions
        ]
        if ordering != sorted(ordering):
            raise ValueError("positions must be urgency-sorted and return-descending within status")
        return self
