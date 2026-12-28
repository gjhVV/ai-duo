"""Pydantic v2 contracts for the self-learning ML pipeline."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .models import normalize_ticker_code


FEATURE_NAMES = (
    "dist_from_52w_low_pct",
    "dist_from_52w_high_pct",
    "volume_ratio_20d",
    "smart_money_mcap_pct",
    "twin_buy_days",
    "divergence_detected",
    "catchup_gap_pct",
    "leader_dist_52w_high_pct",
    "pbr",
    "roe_pct",
    "debt_ratio_pct",
    "op_margin_pct",
    "relative_strength_20d_pct",
    "market_regime_score",
    "avg_range_20d_pct",
    "vol_dryup_10_60_ratio",
    "ma20_gap_pct",
    "ma20_slope_pct",
    "vol_breakout_10d",
    "t0_match_score",
)

FEATURE_LABELS = {
    "dist_from_52w_low_pct": "52주 저점 이격",
    "dist_from_52w_high_pct": "52주 고점 할인",
    "volume_ratio_20d": "20일 평균 대비 거래량",
    "smart_money_mcap_pct": "20D 외인·기관 시총비 수급",
    "twin_buy_days": "20D 외인·기관 쌍끌이 일수",
    "divergence_detected": "주가·수급 다이버전스",
    "catchup_gap_pct": "업종 대장주 키맞추기 갭",
    "leader_dist_52w_high_pct": "업종 대장주 52주 고점 이격",
    "pbr": "PBR",
    "roe_pct": "ROE",
    "debt_ratio_pct": "부채비율",
    "op_margin_pct": "영업이익률",
    "relative_strength_20d_pct": "20D 지수 대비 상대강도",
    "market_regime_score": "시장 국면 점수",
    "avg_range_20d_pct": "20D 평균 일중 변동폭(%)",
    "vol_dryup_10_60_ratio": "10D/60D 거래량 응축비",
    "ma20_gap_pct": "20일선 이격도(%)",
    "ma20_slope_pct": "20일선 기울기(%)",
    "vol_breakout_10d": "최근 10일 기준봉 출현",
    "t0_match_score": "T0 이륙 패턴 점수",
}


class MLContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MLFeatureVector(MLContractModel):
    dist_from_52w_low_pct: float
    dist_from_52w_high_pct: float
    volume_ratio_20d: float = Field(ge=0)
    smart_money_mcap_pct: float | None
    twin_buy_days: float | None
    divergence_detected: float | None = Field(ge=0, le=1)
    catchup_gap_pct: float
    leader_dist_52w_high_pct: float
    pbr: float | None = None
    roe_pct: float | None = None
    debt_ratio_pct: float | None = None
    op_margin_pct: float | None = None
    relative_strength_20d_pct: float | None = None
    market_regime_score: float | None = None
    avg_range_20d_pct: float | None = None
    vol_dryup_10_60_ratio: float | None = None
    ma20_gap_pct: float | None = None
    ma20_slope_pct: float | None = None
    vol_breakout_10d: float | None = None
    t0_match_score: float | None = None


class LedgerEntry(MLContractModel):
    market_date: date
    ticker: str = Field(pattern=r"^[0-9A-Z]{6}$")
    name: str
    data_mode: Literal["live", "sample"] = "live"
    entry_price: float = Field(gt=0)
    rule_score: float = Field(ge=0, le=100)
    grade: Literal["S", "A", "B"]
    features: MLFeatureVector
    return_20d_pct: float | None = None
    return_60d_pct: float | None = None
    benchmark_return_60d_pct: float | None = None
    max_return_60d_pct: float | None = None
    min_return_60d_pct: float | None = None
    hit_tp1_60d: bool | None = None
    evaluated_20d_at: date | None = None
    evaluated_60d_at: date | None = None

    @field_validator("ticker", mode="before")
    @classmethod
    def normalize_ticker(cls, value: object) -> object:
        return normalize_ticker_code(value)


class FeatureImportance(MLContractModel):
    feature: str
    label: str
    weight: float
    direction: Literal["positive", "negative", "neutral"]


class CandidatePrediction(MLContractModel):
    ticker: str = Field(pattern=r"^[0-9A-Z]{6}$")
    name: str
    win_prob_60d_pct: float = Field(ge=0, le=100)
    confidence: Literal["LOW", "MEDIUM", "HIGH"]
    top_drivers: list[str] = Field(max_length=2)

    @field_validator("ticker", mode="before")
    @classmethod
    def normalize_ticker(cls, value: object) -> object:
        return normalize_ticker_code(value)


class LedgerStats(MLContractModel):
    total_logged_picks: int = Field(ge=0)
    evaluated_20d_count: int = Field(ge=0)
    evaluated_60d_count: int = Field(ge=0)
    live_hit_rate_20d_pct: float | None = Field(default=None, ge=0, le=100)
    live_avg_return_20d_pct: float | None = None
    live_hit_rate_60d_pct: float | None = Field(default=None, ge=0, le=100)
    live_avg_return_60d_pct: float | None = None
    first_logged_date: date | None = None
    latest_logged_date: date | None = None


class OOSPerformance(MLContractModel):
    samples: int = Field(ge=0)
    selected: int = Field(ge=0)
    selected_dates: int = Field(default=0, ge=0)
    benchmark_pairs: int = Field(ge=0)
    avg_net_return_pct: float | None = None
    avg_net_alpha_pct: float | None = None
    brier_score: float = Field(ge=0, le=1)


Regime = Literal["BULL", "NEUTRAL", "BEAR"]


class RegimeValidation(MLContractModel):
    train_samples: int = Field(ge=0)
    train_dates: int = Field(ge=0)
    oos_samples: int = Field(ge=0)
    oos_dates: int = Field(ge=0)
    verdict: Literal["INSUFFICIENT_DATA", "SHADOW", "ACTIVE"]
    reason: str
    global_performance: OOSPerformance | None = None
    performance: OOSPerformance | None = None


class MLValidationSummary(MLContractModel):
    specialists: dict[Regime, RegimeValidation] = Field(default_factory=dict)
    validation_start: date | None = None
    inner_train_samples: int = Field(default=0, ge=0)
    inner_validation_samples: int = Field(default=0, ge=0)
    purged_samples: int = Field(default=0, ge=0)
    round_trip_cost_pct: float | None = Field(default=None, ge=0)
    oos_performance: OOSPerformance | None = None
    by_regime: dict[str, OOSPerformance] = Field(default_factory=dict)
    train_samples: int = Field(ge=0)
    oos_samples: int = Field(ge=0)
    ml_oos_hit_rate_60d_pct: float = Field(ge=0, le=100)
    rule_oos_hit_rate_60d_pct: float = Field(ge=0, le=100)
    ml_oos_avg_return_60d_pct: float
    rule_oos_avg_return_60d_pct: float
    brier_score: float = Field(ge=0, le=1)
    oos_auc: float | None = Field(default=None, ge=0, le=1)
    ensemble_blend_weight: float | None = Field(default=None, ge=0, le=1)


class DecisionStump(MLContractModel):
    feature_index: int = Field(ge=0)
    threshold: float
    left_value: float
    right_value: float
    weight: float


class MLSnapshotMeta(MLContractModel):
    prediction_scope: Literal["GLOBAL", "BULL", "NEUTRAL", "BEAR"] = "GLOBAL"
    generated_at: datetime
    market_date: date
    data_mode: Literal["live", "sample"]
    model_status: Literal["ACTIVE", "SHADOW"]
    model_version: str
    last_trained_at: datetime | None = None
    last_training_outcome: date | None = None
    promotion_verdict: Literal[
        "PROMOTED", "KEPT_CHAMPION", "REJECTED_GUARDRAIL", "INSUFFICIENT_DATA"
    ]
    promotion_reason: str


class MLSnapshot(MLContractModel):
    schema_version: Literal["1.0.0"]
    meta: MLSnapshotMeta
    ledger_stats: LedgerStats
    validation: MLValidationSummary
    feature_importances: list[FeatureImportance]
    predictions: list[CandidatePrediction]

    @model_validator(mode="after")
    def feature_importances_descending(self) -> MLSnapshot:
        magnitudes = [abs(item.weight) for item in self.feature_importances]
        if magnitudes != sorted(magnitudes, reverse=True):
            raise ValueError("feature_importances must be sorted by abs(weight) descending")
        return self


class MLModelArtifact(MLContractModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    model_version: str
    model_status: Literal["ACTIVE", "SHADOW"]
    feature_names: list[str] = Field(min_length=1)
    imputation_medians: list[float]
    feature_means: list[float]
    feature_scales: list[float]
    weights: list[float]
    intercept: float
    l2_reg: float = Field(gt=0)
    trained_at: datetime
    last_training_outcome: date | None = None
    train_samples: int = Field(ge=0)
    oos_samples: int = Field(ge=0)
    oos_hit_rate_60d_pct: float = Field(ge=0, le=100)
    oos_avg_return_60d_pct: float
    brier_score: float = Field(ge=0, le=1)
    decision_threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    calibration_slope: float = Field(default=1.0, gt=0)
    calibration_intercept: float = 0.0
    oos_auc: float | None = Field(default=None, ge=0, le=1)
    ensemble_blend_weight: float = Field(default=0.0, ge=0, le=1)
    stumps: list[DecisionStump] = Field(default_factory=list)
    # Optional JSON tree payload keeps legacy linear artifacts readable while
    # allowing an HGB champion to survive a process restart without pickle.
    hgb_model: dict[str, Any] | None = None
    specialists: dict[Regime, MLModelArtifact] = Field(default_factory=dict)

    @model_validator(mode="after")
    def vector_lengths_match(self) -> MLModelArtifact:
        for model in self.specialists.values():
            if (
                model.specialists
                or model.model_status != "ACTIVE"
                or self.model_status != "ACTIVE"
                or model.feature_names != self.feature_names
                or model.last_training_outcome is None
                or self.last_training_outcome is None
                or model.last_training_outcome > self.last_training_outcome
            ):
                raise ValueError("specialists must be compatible, verified children of an active model")
        length = len(self.feature_names)
        if any(
            len(vector) != length
            for vector in (
                self.imputation_medians,
                self.feature_means,
                self.feature_scales,
                self.weights,
            )
        ):
            raise ValueError("artifact preprocessing and weight vectors must match feature_names")
        if any(scale <= 0 for scale in self.feature_scales):
            raise ValueError("feature_scales must be positive")
        if any(stump.feature_index >= length for stump in self.stumps):
            raise ValueError("stump feature_index must match feature_names")
        return self
