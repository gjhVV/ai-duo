"""Public stock lookup JSON contract, version 1.0.0."""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Literal

from pydantic import Field, HttpUrl, field_validator, model_validator

from .models import (
    ContractModel,
    DisclosureItem,
    Fundamentals,
    QuarterlyFinancialPoint,
    StageScores,
    normalize_ticker_code,
)


SelectionStatus = Literal[
    "TOP_CANDIDATE", "STAGE1_FAILED", "CUTOFF_LOW_HIGH", "CUTOFF_RS", "CUTOFF_FLOW",
    "CUTOFF_SCORE", "SECTOR_CAPPED", "RANK_OUTSIDE_TOP20",
]


class StockLookupMeta(ContractModel):
    generated_at: datetime
    market_date: date
    data_mode: Literal["live", "sample"]
    market_regime: Literal["BULL", "NEUTRAL", "BEAR"]
    effective_min_score: float = Field(ge=0, allow_inf_nan=False)
    total_stocks: int = Field(ge=0)


class LookupFlowSummary(ContractModel):
    foreign_eok: float
    inst_eok: float
    smart_money_mcap_pct: float
    twin_buy_days: int = Field(ge=0)
    divergence_detected: bool


class LookupSectorContext(ContractModel):
    leader_name: str
    leader_dist_52w_high_pct: float
    catchup_gap_pct: float


class StockLookupItem(ContractModel):
    ticker: str = Field(pattern=r"^[0-9A-Z]{6}$")
    name: str
    market: Literal["KOSPI", "KOSDAQ"]
    sector: str
    current_price: int = Field(gt=0)
    change_1d_pct: float
    market_cap_eok: int = Field(ge=0)
    avg_value_20d_eok: float = Field(ge=0)
    dist_from_52w_low_pct: float
    dist_from_52w_high_pct: float
    volume_ratio_20d: float = Field(ge=0)
    relative_strength_20d_pct: float | None
    ma20: float = Field(ge=0)
    stage1_passed: bool
    stage1_failed_reasons: list[str]
    selection_status: SelectionStatus
    selection_summary: str = Field(min_length=1, pattern=r"^[^\r\n]+$")
    rank: int | None = Field(ge=1, strict=True)
    total_score: float = Field(ge=0, le=100)
    grade: Literal["S", "A", "B"]
    scores: StageScores
    flow_20d: LookupFlowSummary
    smart_money_5d_eok: float
    sector_context: LookupSectorContext
    fundamentals: Fundamentals
    evidence_reasons: list[str]
    risk_notes: list[str]
    naver_url: HttpUrl
    recent_closes: list[Annotated[int, Field(gt=0, strict=True)]] = Field(max_length=20)
    rebound_confirmed: bool | None = None
    rebound_signals: list[str] = Field(default_factory=list)
    quarterly_trend: list[QuarterlyFinancialPoint] = Field(default_factory=list, max_length=4)
    recent_disclosures: list[DisclosureItem] = Field(default_factory=list, max_length=5)

    @field_validator("ticker", mode="before")
    @classmethod
    def normalize_ticker(cls, value: object) -> object:
        return normalize_ticker_code(value)

    @model_validator(mode="after")
    def selection_rank_matches_status(self) -> StockLookupItem:
        if (self.selection_status == "TOP_CANDIDATE") != (self.rank is not None):
            raise ValueError("only TOP_CANDIDATE must have a positive rank")
        return self


class StockLookupSnapshot(ContractModel):
    schema_version: Literal["1.0.0"]
    meta: StockLookupMeta
    stocks: list[StockLookupItem]

    @model_validator(mode="after")
    def stock_count_and_order(self) -> StockLookupSnapshot:
        if self.meta.total_stocks != len(self.stocks):
            raise ValueError("meta.total_stocks must match stocks length")
        keys = [(-stock.market_cap_eok, stock.ticker) for stock in self.stocks]
        if keys != sorted(keys):
            raise ValueError("stocks must be sorted by market_cap_eok descending, ticker ascending")
        return self
