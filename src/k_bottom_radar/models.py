"""Pydantic v2 models for the public radar snapshot JSON contract."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator


class ContractModel(BaseModel):
    """Base model that rejects misspelled contract fields."""

    model_config = ConfigDict(extra="forbid")


def normalize_ticker_code(value: object) -> object:
    """Normalize exchange ticker codes before applying the public contract."""
    if value is None:
        return None
    text = str(value).strip().upper()
    return text.zfill(6) if text else text


class SnapshotMeta(ContractModel):
    generated_at: datetime
    market_date: date
    data_mode: Literal["live", "sample"]
    universe_count: int = Field(ge=0)
    passed_stage1_count: int = Field(ge=0)
    final_candidate_count: int = Field(ge=0)
    data_sources: list[str]
    market_regime: Literal["BULL", "NEUTRAL", "BEAR"] | None = None
    effective_min_score: float | None = None


class FunnelStat(ContractModel):
    stage: Literal["universe", "stage1", "stage2", "stage3", "stage4"]
    label: str
    count: int = Field(ge=0)
    note: str


class CalibratedWeights(ContractModel):
    stage2_price: float = Field(ge=0)
    stage3_flow: float = Field(ge=0)
    stage4_catalyst: float = Field(ge=0)

    @model_validator(mode="after")
    def weights_total_100(self) -> CalibratedWeights:
        if abs(self.stage2_price + self.stage3_flow + self.stage4_catalyst - 100) > 0.2:
            raise ValueError("calibrated weights must sum to 100")
        return self


class RetrospectiveSignal(ContractModel):
    id: str
    name: str
    stage: Literal["stage2", "stage3", "stage4"]
    winner_rate_pct: float = Field(ge=0, le=100)
    control_rate_pct: float = Field(ge=0, le=100)
    lift: float = Field(ge=0)
    weight_delta: float
    insight: str


class RetrospectiveSummary(ContractModel):
    period_label: str
    window_label: str
    winner_count: int = Field(ge=0)
    control_count: int = Field(ge=0)
    calibrated_weights: CalibratedWeights
    signals: list[RetrospectiveSignal]


class BacktestSummary(ContractModel):
    lookback_label: str
    sample_picks: int = Field(ge=0)
    hit_rate_20d_pct: float = Field(ge=0, le=100)
    hit_rate_60d_pct: float = Field(ge=0, le=100)
    avg_return_60d_pct: float
    kospi_benchmark_60d_pct: float
    max_drawdown_pct: float = Field(le=0)


class StageScores(ContractModel):
    # Retrospective calibration may move each stage's budget by up to 20%.
    stage2_price: float = Field(ge=0, le=100)
    stage3_flow: float = Field(ge=0, le=100)
    stage4_catalyst: float = Field(ge=0, le=100)


class Stage1Checks(ContractModel):
    normal_listing: bool
    liquidity_ok: bool
    financial_safe: bool
    debt_ok: bool
    overhang_safe: bool


class FlowSummary(ContractModel):
    foreign_eok: float
    inst_eok: float
    retail_eok: float
    smart_money_mcap_pct: float
    twin_buy_days: int = Field(ge=0)
    divergence_detected: bool


class SectorContext(ContractModel):
    leader_name: str
    leader_ticker: str = Field(pattern=r"^[0-9A-Z]{6}$")
    leader_dist_52w_high_pct: float
    catchup_gap_pct: float
    sector_high_count: int = Field(ge=0)

    @field_validator("leader_ticker", mode="before")
    @classmethod
    def normalize_leader_ticker(cls, value: object) -> object:
        return normalize_ticker_code(value)


class Fundamentals(ContractModel):
    per: float | None
    pbr: float | None
    roe_pct: float | None
    debt_ratio_pct: float | None
    op_margin_pct: float | None
    turnaround_label: str


class QuarterlyFinancialPoint(ContractModel):
    period: str
    revenue_eok: float | None = None
    op_profit_eok: float | None = None
    op_margin_pct: float | None = None
    is_consensus: bool = False


class DisclosureItem(ContractModel):
    date: str
    title: str
    category: Literal["catalyst", "overhang", "general"] = "general"
    url: HttpUrl | None = None


class CandidateAIBrief(ContractModel):
    bull_points: list[str]
    bear_points: list[str]
    news_summary: list[str]
    action_plan: str
    model_name: str = "gemini-2.5-flash"


class PricePoint(ContractModel):
    date: str = Field(pattern=r"^\d{2}-\d{2}$")
    close: int = Field(gt=0)
    cum_smart_flow_eok: float


class CandidateStock(ContractModel):
    rank: int = Field(ge=1)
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
    total_score: float = Field(ge=0, le=100)
    relative_strength_20d_pct: float | None = None
    avg_range_20d_pct: float | None = None
    vol_dryup_10_60_ratio: float | None = None
    ma20_gap_pct: float | None = None
    ma20_slope_pct: float | None = None
    vol_breakout_10d: float | None = None
    t0_match_score: float | None = None
    grade: Literal["S", "A", "B"]
    scores: StageScores
    stage1_checks: Stage1Checks
    flow_20d: FlowSummary
    sector_context: SectorContext
    fundamentals: Fundamentals
    price_series: list[PricePoint] = Field(min_length=10)
    evidence_reasons: list[str]
    risk_notes: list[str]
    naver_url: HttpUrl
    rebound_confirmed: bool | None = None
    rebound_signals: list[str] = Field(default_factory=list)
    quarterly_trend: list[QuarterlyFinancialPoint] = Field(default_factory=list, max_length=4)
    recent_disclosures: list[DisclosureItem] = Field(default_factory=list, max_length=5)
    ai_brief: CandidateAIBrief | None = None

    @field_validator("ticker", mode="before")
    @classmethod
    def normalize_ticker(cls, value: object) -> object:
        return normalize_ticker_code(value)

    @model_validator(mode="after")
    def contract_rules(self) -> CandidateStock:
        checks = self.stage1_checks
        if not all((checks.normal_listing, checks.liquidity_ok, checks.financial_safe, checks.debt_ok)):
            raise ValueError("candidate must pass the required stage1 checks")
        score_sum = self.scores.stage2_price + self.scores.stage3_flow + self.scores.stage4_catalyst
        if abs(self.total_score - score_sum) > 0.2:
            raise ValueError("total_score must match the sum of stage scores within 0.2")
        expected_grade = "S" if self.total_score >= 80 else "A" if self.total_score >= 68 else "B"
        if self.grade != expected_grade:
            raise ValueError("grade must match the total_score thresholds")
        return self


class RadarSnapshot(ContractModel):
    schema_version: Literal["1.0.0"]
    meta: SnapshotMeta
    funnel_stats: list[FunnelStat] = Field(min_length=5, max_length=5)
    retrospective: RetrospectiveSummary
    backtest: BacktestSummary
    candidates: list[CandidateStock]

    @model_validator(mode="after")
    def candidate_order_and_counts(self) -> RadarSnapshot:
        funnel_stages = [item.stage for item in self.funnel_stats]
        if funnel_stages != ["universe", "stage1", "stage2", "stage3", "stage4"]:
            raise ValueError("funnel_stats must contain all five stages in order")
        expected_ranks = list(range(1, len(self.candidates) + 1))
        ranks = [candidate.rank for candidate in self.candidates]
        if ranks != expected_ranks:
            raise ValueError("candidate ranks must be consecutive from 1")
        scores = [candidate.total_score for candidate in self.candidates]
        if scores != sorted(scores, reverse=True):
            raise ValueError("candidates must be sorted by total_score descending")
        weights = self.retrospective.calibrated_weights
        max_scores = {
            "stage2_price": weights.stage2_price,
            "stage3_flow": weights.stage3_flow,
            "stage4_catalyst": weights.stage4_catalyst,
        }
        for candidate in self.candidates:
            for stage, maximum in max_scores.items():
                if getattr(candidate.scores, stage) > maximum + 0.2:
                    raise ValueError(
                        f"candidate {stage} score exceeds its calibrated weight"
                    )
        if self.meta.final_candidate_count != len(self.candidates):
            raise ValueError("meta.final_candidate_count must match candidates length")
        return self
