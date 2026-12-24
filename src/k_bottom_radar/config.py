"""Configuration defaults and environment-variable overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return default if value is None else float(value)


def _env_optional_float(name: str, default: float | None) -> float | None:
    value = os.getenv(name)
    if value is None:
        return default
    if value.strip().lower() in {"", "none", "null", "off", "disabled"}:
        return None
    return float(value)


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return default if value is None else int(value)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value")


@dataclass(frozen=True, slots=True)
class RadarConfig:
    """Thresholds and weights used by the four-stage radar pipeline.

    Each setting can be overridden with its ``RADAR_``-prefixed environment
    variable. Environment variables are read when ``from_env`` is called.
    """

    min_market_cap_eok: int = 800
    min_price_won: int = 0
    min_avg_value_20d_eok: float = 5.0
    max_debt_ratio_pct: float = 300.0
    max_consecutive_loss_years: int = 3
    stage2_low_distance_min_pct: float = 5.0
    stage2_low_distance_max_pct: float = 25.0
    stage2_high_distance_max_pct: float = -30.0
    stage2_volume_ratio_min: float = 2.0
    stage2_weight: float = 30.0
    stage3_smart_money_mcap_min_pct: float = 0.3
    stage3_smart_money_mcap_full_pct: float = 1.5
    stage3_twin_buy_days_min: int = 4
    stage3_weight: float = 35.0
    stage4_leader_high_distance_max_pct: float = -5.0
    stage4_earnings_yoy_growth_min_pct: float = 20.0
    stage4_weight: float = 35.0
    min_candidate_score: float = 50.0
    min_candidate_rs_20d_pct: float | None = -15.0
    max_candidate_low_distance_pct: float = 35.0
    max_candidate_high_distance_pct: float = -15.0
    max_candidates_per_sector: int = 3
    bear_regime_min_score_delta: float = 5.0
    require_positive_smart_flow: bool = True
    cache_dir: Path = Path("data/cache")
    opendart_api_key: str | None = None
    overhang_lookback_days: int = 365
    overhang_max_events: int = 1
    catalyst_lookback_days: int = 90

    @classmethod
    def from_env(cls) -> RadarConfig:
        """Build config from defaults, overridden by supported environment vars."""
        return cls(
            min_market_cap_eok=_env_int("RADAR_MIN_MARKET_CAP_EOK", 800),
            min_price_won=_env_int("RADAR_MIN_PRICE_WON", 0),
            min_avg_value_20d_eok=_env_float("RADAR_MIN_AVG_VALUE_20D_EOK", 5.0),
            max_debt_ratio_pct=_env_float("RADAR_MAX_DEBT_RATIO_PCT", 300.0),
            max_consecutive_loss_years=_env_int("RADAR_MAX_CONSECUTIVE_LOSS_YEARS", 3),
            stage2_low_distance_min_pct=_env_float("RADAR_STAGE2_LOW_DISTANCE_MIN_PCT", 5.0),
            stage2_low_distance_max_pct=_env_float("RADAR_STAGE2_LOW_DISTANCE_MAX_PCT", 25.0),
            stage2_high_distance_max_pct=_env_float("RADAR_STAGE2_HIGH_DISTANCE_MAX_PCT", -30.0),
            stage2_volume_ratio_min=_env_float("RADAR_STAGE2_VOLUME_RATIO_MIN", 2.0),
            stage2_weight=_env_float("RADAR_STAGE2_WEIGHT", 30.0),
            stage3_smart_money_mcap_min_pct=_env_float("RADAR_STAGE3_SMART_MONEY_MCAP_MIN_PCT", 0.3),
            stage3_smart_money_mcap_full_pct=_env_float("RADAR_STAGE3_SMART_MONEY_MCAP_FULL_PCT", 1.5),
            stage3_twin_buy_days_min=_env_int("RADAR_STAGE3_TWIN_BUY_DAYS_MIN", 4),
            stage3_weight=_env_float("RADAR_STAGE3_WEIGHT", 35.0),
            stage4_leader_high_distance_max_pct=_env_float(
                "RADAR_STAGE4_LEADER_HIGH_DISTANCE_MAX_PCT", -5.0
            ),
            stage4_earnings_yoy_growth_min_pct=_env_float(
                "RADAR_STAGE4_EARNINGS_YOY_GROWTH_MIN_PCT", 20.0
            ),
            stage4_weight=_env_float("RADAR_STAGE4_WEIGHT", 35.0),
            min_candidate_score=_env_float("RADAR_MIN_CANDIDATE_SCORE", 50.0),
            min_candidate_rs_20d_pct=_env_optional_float(
                "RADAR_MIN_CANDIDATE_RS_20D_PCT", -15.0
            ),
            max_candidate_low_distance_pct=_env_float(
                "RADAR_MAX_CANDIDATE_LOW_DISTANCE_PCT", 35.0
            ),
            max_candidate_high_distance_pct=_env_float(
                "RADAR_MAX_CANDIDATE_HIGH_DISTANCE_PCT", -15.0
            ),
            max_candidates_per_sector=_env_int("RADAR_MAX_CANDIDATES_PER_SECTOR", 3),
            bear_regime_min_score_delta=_env_float(
                "RADAR_BEAR_REGIME_MIN_SCORE_DELTA", 5.0
            ),
            require_positive_smart_flow=_env_bool("RADAR_REQUIRE_POSITIVE_SMART_FLOW", True),
            cache_dir=Path(os.getenv("RADAR_CACHE_DIR", "data/cache")),
            opendart_api_key=os.getenv("OPENDART_API_KEY") or None,
            overhang_lookback_days=_env_int("RADAR_OVERHANG_LOOKBACK_DAYS", 365),
            overhang_max_events=_env_int("RADAR_OVERHANG_MAX_EVENTS", 1),
            catalyst_lookback_days=_env_int("RADAR_CATALYST_LOOKBACK_DAYS", 90),
        )


DEFAULT_CONFIG = RadarConfig.from_env()
