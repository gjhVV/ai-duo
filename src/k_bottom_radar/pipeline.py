"""Live KRX/Naver collection and normalized screener feature construction."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
import json
import logging
import math
import os
from pathlib import Path
import re
from statistics import pstdev
from tempfile import NamedTemporaryFile
from typing import Any, Iterable, Mapping, Sequence

from .market_guard import SEOUL, is_krx_trading_day
from .analysis.retrospective import classify_reference_groups
from .collectors.cache import JsonCache
from .collectors.krx import KRXCollector
from .collectors.naver import NaverCollector, WICS_UPJONG_NAMES
from .config import RadarConfig
from .models import RadarSnapshot, StageScores, normalize_ticker_code
from .pullback_models import PullbackSnapshot
from .lookup_models import (
    LookupFlowSummary, LookupSectorContext, SelectionStatus, StockLookupItem, StockLookupSnapshot,
)
from .screener import (
    GateResult, generate_evidence_reasons, grade_for_score, score_candidate,
    score_stage2, score_stage3, score_stage4,
)
from .screener.stage3_flow import flow_price_divergence_detected
from .screener.stage1_filter import evaluate_stage1, filter_stage1
from .screener.pullback import score_pullback
from .t0_models import T0PatternSnapshot
from .analysis.t0_pattern import build_t0_pattern_snapshot
from .peak_models import PeakExitSnapshot
from .analysis.peak_exit import build_peak_exit_snapshot as analyze_peak_exit_snapshot


WON_PER_EOK = 100_000_000
HISTORY_CALENDAR_DAYS = 430
BACKTEST_TRADING_DAY_OFFSETS = (70, 95, 120, 145, 170)
FULL_TREND_MAX_PAGES = 10
REFERENCE_SAMPLE_PER_GROUP = 20
LOGGER = logging.getLogger(__name__)


def _as_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if len(text) == 8 and text.isdigit():
        return date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    return date.fromisoformat(text)


def _row_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if value is None:
        return None
    text = str(value).strip()
    try:
        return _as_date(text[:10] if len(text) >= 10 and "-" in text else text)
    except (TypeError, ValueError):
        return None


def _finite(value: Any, default: float | None = None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _daily_rows(values: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in values:
        day = _row_date(raw.get("date"))
        close = _finite(raw.get("close", raw.get("종가")))
        if day is None or close is None or close <= 0:
            continue
        volume = max(0.0, _finite(raw.get("volume", raw.get("거래량")), 0.0) or 0.0)
        opening = _finite(raw.get("open", raw.get("시가")), close) or close
        low = _finite(raw.get("low", raw.get("저가")), close) or close
        high = _finite(raw.get("high", raw.get("고가")), close) or close
        trading_value = _finite(raw.get("trading_value", raw.get("거래대금")))
        if trading_value is None or trading_value <= 0:
            trading_value = close * volume
        rows.append(
            {
                "date": day,
                "open": max(1.0, opening),
                "high": max(close, high),
                "low": min(close, low),
                "close": close,
                "volume": volume,
                "trading_value": max(0.0, trading_value),
                "market_cap": _finite(raw.get("market_cap", raw.get("시가총액"))),
            }
        )
    rows.sort(key=lambda row: row["date"])
    # Duplicate dates occasionally occur in upstream frames; preserve the last row.
    return list({row["date"]: row for row in rows}.values())


def _flow_rows(values: Iterable[Mapping[str, Any]]) -> dict[date, dict[str, float]]:
    result: dict[date, dict[str, float]] = {}
    for raw in values:
        day = _row_date(raw.get("date"))
        if day is None:
            continue
        result[day] = {
            "foreign": (_finite(raw.get("foreign"), 0.0) or 0.0) / WON_PER_EOK,
            "institutional": (_finite(raw.get("institutional"), 0.0) or 0.0) / WON_PER_EOK,
            "individual": (_finite(raw.get("individual"), 0.0) or 0.0) / WON_PER_EOK,
        }
    return result


def _is_common_stock(name: str, profile: Mapping[str, Any]) -> bool:
    explicit = profile.get("is_common_stock")
    if explicit is not None:
        return bool(explicit)
    security_type = str(profile.get("security_type", profile.get("stock_type", "")) or "")
    combined = f"{name} {security_type}".upper()
    excluded = (
        "SPAC", "ETF", "ETN", "REIT", "리츠", "스팩", "기업인수목적", "우선주", "PREFERRED",
        "KODEX", "TIGER", "ACE ", "RISE ", "SOL ", "HANARO", "KOSEF", "ARIRANG", "PLUS ",
        "TIMEFOLIO", "WOORI ", "KIWOOM ", "1Q ",
    )
    if any(term.upper() in combined for term in excluded):
        return False
    # Korean preferred-share names commonly end in 우, 우B/C, or 2우B.
    if re.search(r"(?:\d+)?우(?:[A-Z])?$", name.strip(), re.IGNORECASE):
        return False
    return True


def _market_cap_eok(daily: Sequence[Mapping[str, Any]], naver_row: Mapping[str, Any]) -> float:
    for row in reversed(daily):
        value = _finite(row.get("market_cap"))
        if value is not None and value > 0:
            return value / WON_PER_EOK
    explicit_eok = _finite(naver_row.get("market_cap_eok"))
    if explicit_eok is not None:
        return max(0.0, explicit_eok)
    fallback = _finite(naver_row.get("market_cap"))
    if fallback is None or fallback <= 0:
        return 0.0
    # Naver's list API returns market value in 억 on some endpoints and won on
    # others. Large won values are unambiguous; smaller values are already 억.
    return fallback / WON_PER_EOK if fallback >= WON_PER_EOK else fallback


def _lookup_only_payload(
    master_row: Mapping[str, Any],
    naver_row: Mapping[str, Any],
    reasons: Sequence[str],
    *,
    daily: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Build a no-extra-request lookup row from already collected listing data."""
    listing = {**master_row, **naver_row}
    ticker = normalize_ticker_code(listing.get("ticker"))
    name = str(listing.get("name") or ticker)
    market = str(listing.get("market") or "KOSPI").upper()
    sector = str(listing.get("sector") or "업종 미분류").strip() or "업종 미분류"
    bars = list(daily or [])
    current_price = (
        _finite(bars[-1].get("close"), 0.0)
        if bars else _finite(listing.get("current_price"), 0.0)
    ) or 0.0
    if current_price <= 0:
        return None
    market_cap_eok = max(0.0, _market_cap_eok(bars, listing))
    avg_value_20d_eok = 0.0
    volume_ratio_20d = 0.0
    ma20 = 0.0
    low_distance = 0.0
    high_distance = 0.0
    recent_closes: list[int] = []
    change_1d_pct = _finite(listing.get("change_1d_pct"), 0.0) or 0.0
    if bars:
        trailing = bars[-20:]
        avg_value_20d_eok = max(
            0.0,
            sum(max(0.0, _finite(row.get("trading_value"), 0.0) or 0.0) for row in trailing)
            / len(trailing) / WON_PER_EOK,
        )
        volume_ratio_20d = max(0.0, _rolling_volume_ratio(bars, len(bars) - 1))
        ma20 = sum(max(0.0, _finite(row.get("close"), 0.0) or 0.0) for row in trailing) / len(trailing)
        recent = bars[-252:]
        low = min(max(0.0, _finite(row.get("low"), 0.0) or 0.0) for row in recent)
        high = max(max(0.0, _finite(row.get("high"), 0.0) or 0.0) for row in recent)
        if low > 0:
            low_distance = (current_price / low - 1) * 100
        if high > 0:
            high_distance = (current_price / high - 1) * 100
        if len(bars) > 1:
            previous_close = _finite(bars[-2].get("close"), 0.0) or 0.0
            if previous_close > 0:
                change_1d_pct = (current_price / previous_close - 1) * 100
        recent_closes = [
            int(round(_finite(row.get("close"), 0.0) or 0.0))
            for row in bars[-20:]
            if (_finite(row.get("close"), 0.0) or 0.0) > 0
        ]
    payload: dict[str, Any] = {
        "ticker": str(ticker),
        "name": name,
        "market": market,
        "sector": sector,
        "current_price": max(1, int(round(current_price))),
        "change_1d_pct": change_1d_pct,
        "market_cap_eok": int(round(market_cap_eok)),
        "avg_value_20d_eok": avg_value_20d_eok,
        "dist_from_52w_low_pct": low_distance,
        "dist_from_52w_high_pct": high_distance,
        "volume_ratio_20d": volume_ratio_20d,
        "ma20": ma20,
        "relative_strength_20d_pct": None,
        "stage1_failed_reasons": [str(reason) for reason in reasons if str(reason).strip()],
        "recent_closes": recent_closes,
    }
    if bars:
        payload["_daily_for_rs"] = bars
    return payload


def _rolling_volume_ratio(rows: Sequence[Mapping[str, Any]], index: int) -> float:
    previous = [float(row["volume"]) for row in rows[max(0, index - 20):index]]
    average = sum(previous) / len(previous) if previous else 0.0
    return float(rows[index]["volume"]) / average if average > 0 else 0.0


def _index_close_map(rows: Any) -> dict[date, float]:
    """Normalize index rows or a date-to-close mapping without reordering time."""
    result: dict[date, float] = {}
    if isinstance(rows, Mapping):
        iterator = rows.items()
        for raw_day, raw_close in iterator:
            day = _row_date(raw_day)
            close = _finite(raw_close)
            if day is not None and close is not None and close > 0:
                result[day] = close
    elif isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            day = _row_date(row.get("date"))
            close = _finite(row.get("close"))
            if day is not None and close is not None and close > 0:
                result[day] = close
    return result


def classify_market_regime(index_rows: Any) -> str:
    """Classify one market index from its last 60 available closes."""
    closes = _index_close_map(index_rows)
    ordered = [closes[day] for day in sorted(closes)]
    if len(ordered) < 60:
        return "NEUTRAL"
    latest = ordered[-1]
    ma20 = sum(ordered[-20:]) / 20
    ma60 = sum(ordered[-60:]) / 60
    if latest >= ma20 and ma20 >= ma60:
        return "BULL"
    if latest < ma60 and latest < ma20:
        return "BEAR"
    return "NEUTRAL"


def market_regime_score(regime: str | None) -> float | None:
    return {"BULL": 1.0, "NEUTRAL": 0.0, "BEAR": -1.0}.get(regime)


def _combined_market_regime(index_histories: Mapping[str, Any]) -> str:
    classified = {
        market: classify_market_regime(rows)
        for market, rows in index_histories.items()
        if len(_index_close_map(rows)) >= 60
    }
    if not classified:
        return "NEUTRAL"
    # Treat a bear signal from either broad market as a defensive regime;
    # call BULL only when every available benchmark confirms the uptrend.
    if "BEAR" in classified.values():
        return "BEAR"
    if all(value == "BULL" for value in classified.values()):
        return "BULL"
    return "NEUTRAL"


def relative_strength_20d_pct(
    daily: Sequence[Mapping[str, Any]],
    index_histories: Mapping[str, Any] | None,
    market: str,
    *,
    end_index: int | None = None,
) -> float | None:
    """Compute stock minus benchmark 20-session return using the same dates."""
    bars = list(daily[:end_index + 1] if end_index is not None else daily)
    if len(bars) < 21 or not index_histories:
        return None
    window = bars[-21:]
    start_day = _row_date(window[0].get("date"))
    end_day = _row_date(window[-1].get("date"))
    start_close = _finite(window[0].get("close"))
    end_close = _finite(window[-1].get("close"))
    if start_day is None or end_day is None or not start_close or not end_close:
        return None
    normalized = {
        str(key).upper(): _index_close_map(value)
        for key, value in index_histories.items()
    }
    market_key = str(market).upper()
    benchmark = normalized.get(market_key) or normalized.get("KOSPI")
    if benchmark is None:
        benchmark = normalized.get("KOSDAQ")
    if not benchmark or start_day not in benchmark or end_day not in benchmark:
        return None
    benchmark_start = benchmark[start_day]
    benchmark_end = benchmark[end_day]
    if benchmark_start <= 0 or start_close <= 0:
        return None
    stock_return = (end_close / start_close - 1) * 100
    market_return = (benchmark_end / benchmark_start - 1) * 100
    return round(stock_return - market_return, 4)


def _build_stock_features(
    master: Mapping[str, Any],
    daily: Sequence[Mapping[str, Any]],
    flow_by_day: Mapping[date, Mapping[str, float]],
    profile: Mapping[str, Any],
    naver_row: Mapping[str, Any],
    *,
    end_index: int | None = None,
    index_histories: Mapping[str, Any] | None = None,
    regime_score: float | None = None,
) -> dict[str, Any] | None:
    """Build screener inputs using no price/flow rows after ``end_index``."""
    bars = list(daily[:end_index + 1] if end_index is not None else daily)
    if len(bars) < 10:
        return None
    recent_252 = bars[-252:]
    closes = [float(row["close"]) for row in bars]
    volumes = [float(row["volume"]) for row in bars]
    current = bars[-1]
    daily_change = (
        (float(current["close"]) / float(bars[-2]["close"]) - 1) * 100
        if len(bars) > 1 and float(bars[-2]["close"]) > 0 else 0.0
    )
    price = closes[-1]
    market_cap_eok = _market_cap_eok(bars, naver_row)
    low_price = min(float(row["low"]) for row in recent_252)
    high_price = max(float(row["high"]) for row in recent_252)
    # Naver reports only its current 52-week bounds. Historical cutoffs must
    # derive bounds from bars available at that cutoff to avoid price lookahead.
    if end_index is None:
        profile_low = _finite(profile.get("week52_low"))
        profile_high = _finite(profile.get("week52_high"))
        if profile_low is not None and profile_low > 0:
            low_price = profile_low
        if profile_high is not None and profile_high > 0:
            high_price = profile_high
    low_distance = (price / low_price - 1) * 100 if low_price > 0 else 0.0
    high_distance = (price / high_price - 1) * 100 if high_price > 0 else 0.0

    trailing20 = bars[-20:]
    trailing60 = bars[-60:]
    trailing10 = bars[-10:]
    avg_value_20d = sum(float(row["trading_value"]) for row in trailing20) / len(trailing20) / WON_PER_EOK
    avg_volume20 = sum(float(row["volume"]) for row in trailing20) / len(trailing20)
    avg_volume60 = sum(float(row["volume"]) for row in trailing60) / len(trailing60)
    avg_volume10 = sum(float(row["volume"]) for row in trailing10) / len(trailing10)
    avg_range20 = sum(
        (float(row["high"]) - float(row["low"])) / float(row["close"]) * 100
        for row in trailing20 if float(row["close"]) > 0
    ) / max(1, sum(float(row["close"]) > 0 for row in trailing20))
    ratio = _rolling_volume_ratio(bars, len(bars) - 1)
    std20 = pstdev([float(row["volume"]) for row in trailing20]) if len(trailing20) > 1 else 0.0
    std60 = pstdev([float(row["volume"]) for row in trailing60]) if len(trailing60) > 1 else 0.0
    ma20 = sum(closes[-20:]) / 20 if len(closes) >= 20 else 0.0
    ma60 = sum(closes[-60:]) / 60 if len(closes) >= 60 else 0.0
    previous_ma20 = sum(closes[-40:-20]) / 20 if len(closes) >= 40 else None
    ma20_slope_positive = previous_ma20 is not None and ma20 > previous_ma20
    ma20_gap_pct = (price / ma20 - 1) * 100 if ma20 > 0 else None
    ma20_slope_pct = (
        (ma20 / previous_ma20 - 1) * 100
        if ma20 > 0 and previous_ma20 is not None and previous_ma20 > 0 else None
    )
    vol_breakout_10d = 0.0
    for bar_index in range(max(0, len(bars) - 10), len(bars)):
        prior = bars[max(0, bar_index - 20):bar_index]
        if len(prior) < 20:
            continue
        prior_avg_volume = sum(float(row["volume"]) for row in prior) / 20
        bar = bars[bar_index]
        if (
            float(bar["open"]) > 0
            and float(bar["close"]) >= float(bar["open"]) * 1.03
            and prior_avg_volume > 0
            and float(bar["volume"]) >= prior_avg_volume * 1.8
        ):
            vol_breakout_10d = 1.0
            break

    recent_days = [row["date"] for row in trailing20]
    flow20_rows = [flow_by_day.get(day, {}) for day in recent_days]
    flow5_rows = [flow_by_day.get(day, {}) for day in recent_days[-5:]]
    prior_rows = [flow_by_day.get(row["date"], {}) for row in bars[-40:-20]]
    foreign20 = sum(float(row.get("foreign", 0.0)) for row in flow20_rows)
    inst20 = sum(float(row.get("institutional", 0.0)) for row in flow20_rows)
    smart_money_5d = sum(
        float(row.get("foreign", 0.0)) + float(row.get("institutional", 0.0))
        for row in flow5_rows
    )
    retail20 = sum(float(row.get("individual", 0.0)) for row in flow20_rows)
    prior_smart = sum(
        float(row.get("foreign", 0.0)) + float(row.get("institutional", 0.0))
        for row in prior_rows
    )
    smart_pct = (foreign20 + inst20) / market_cap_eok * 100 if market_cap_eok > 0 else 0.0
    twin_days = sum(
        float(row.get("foreign", 0.0)) > 0 and float(row.get("institutional", 0.0)) > 0
        for row in flow20_rows
    )
    flow_turnaround = prior_smart < 0 < foreign20 + inst20
    cumulative = 0.0
    price_series: list[dict[str, Any]] = []
    for row in trailing20:
        flow = flow_by_day.get(row["date"], {})
        cumulative += float(flow.get("foreign", 0.0)) + float(flow.get("institutional", 0.0))
        price_series.append(
            {
                "date": row["date"].strftime("%m-%d"),
                "close": int(round(float(row["close"]))),
                "cum_smart_flow_eok": round(cumulative, 4),
            }
        )
    recent_bars: list[dict[str, Any]] = []
    first_recent = max(0, len(bars) - 10)
    for index in range(first_recent, len(bars)):
        row = bars[index]
        recent_bars.append(
            {
                "date": row["date"].isoformat(),
                "open": int(round(float(row["open"]))),
                "close": int(round(float(row["close"]))),
                "volume": int(round(float(row["volume"]))),
                "volume_ratio_20d": round(_rolling_volume_ratio(bars, index), 4),
            }
        )

    name = str(master.get("name") or profile.get("name") or naver_row.get("name") or master.get("ticker"))
    sector = str(profile.get("sector") or naver_row.get("sector") or "업종 미분류").strip()
    sector = sector or "업종 미분류"
    status = str(profile.get("listing_status", profile.get("status", "NORMAL")) or "NORMAL")
    normal_listing = bool(profile.get("normal_listing", True)) and not bool(profile.get("trading_halted", False))
    normal_listing = normal_listing and not any(term in status.upper() for term in ("HALT", "SUSPEND", "관리", "거래정지"))
    if float(current["volume"]) <= 0:
        normal_listing = False
    debt = _finite(profile.get("debt_ratio_pct"))
    profile_values = {
        "per": _finite(profile.get("per")),
        "pbr": _finite(profile.get("pbr")),
        "roe_pct": _finite(profile.get("roe_pct")),
        "debt_ratio_pct": debt,
        "op_margin_pct": _finite(profile.get("op_margin_pct")),
        "turnaround_label": str(profile.get("turnaround_label") or "자료 부족"),
    }
    # A current-window low or a sharp five-day drop is an explicit stage-2 risk.
    prior_lows = [float(row["low"]) for row in recent_252[:-1]]
    new_52w_low = bool(prior_lows and float(current["low"]) <= min(prior_lows))
    five_day_change = (price / closes[-6] - 1) * 100 if len(closes) >= 6 and closes[-6] > 0 else 0.0

    stock: dict[str, Any] = {
        "ticker": str(master.get("ticker", "")).zfill(6),
        "name": name,
        "market": str(master.get("market", "KOSPI")).upper(),
        "sector": sector,
        "current_price": int(round(price)),
        "change_1d_pct": (
            round(daily_change, 4)
            if end_index is not None
            else (_finite(naver_row.get("change_1d_pct"), daily_change) or 0.0)
        ),
        "market_cap_eok": int(round(market_cap_eok)),
        "avg_value_20d_eok": round(avg_value_20d, 4),
        "dist_from_52w_low_pct": round(low_distance, 4),
        "dist_from_52w_high_pct": round(high_distance, 4),
        "volume_ratio_20d": round(ratio, 4),
        "avg_range_20d_pct": round(avg_range20, 4),
        "vol_dryup_10_60_ratio": (
            round(avg_volume10 / avg_volume60, 6) if avg_volume60 > 0 else None
        ),
        "relative_strength_20d_pct": relative_strength_20d_pct(
            bars, index_histories, str(master.get("market", "KOSPI"))
        ),
        "market_regime_score": regime_score,
        "recent_bars": recent_bars,
        "volume_std_20d": round(std20, 4),
        "volume_std_60d": round(std60, 4),
        "ma20": round(ma20, 4),
        "ma60": round(ma60, 4),
        "ma20_gap_pct": round(ma20_gap_pct, 6) if ma20_gap_pct is not None else None,
        "ma20_slope_pct": round(ma20_slope_pct, 6) if ma20_slope_pct is not None else None,
        "vol_breakout_10d": vol_breakout_10d,
        "ma20_slope_positive": ma20_slope_positive,
        "above_ma60": bool(ma60 > 0 and price >= ma60),
        "new_52w_low": new_52w_low,
        "sharp_fall_after_low": five_day_change <= -10,
        "flow_20d": {
            "foreign_eok": round(foreign20, 4),
            "inst_eok": round(inst20, 4),
            "retail_eok": round(retail20, 4),
            "smart_money_mcap_pct": round(smart_pct, 4),
            "twin_buy_days": int(twin_days),
            "divergence_detected": False,
        },
        "flow_available": any(day in flow_by_day for day in recent_days),
        "smart_money_5d_eok": round(smart_money_5d, 4),
        "prior_foreign_20d_eok": round(sum(float(row.get("foreign", 0.0)) for row in prior_rows), 4),
        "prior_inst_20d_eok": round(sum(float(row.get("institutional", 0.0)) for row in prior_rows), 4),
        "flow_turnaround": flow_turnaround,
        "price_series": price_series,
        "sector_context": {
            "leader_name": name,
            "leader_ticker": str(master.get("ticker", "")).zfill(6),
            "leader_dist_52w_high_pct": round(high_distance, 4),
            "catchup_gap_pct": 0.0,
            "sector_high_count": 0,
        },
        "fundamentals": profile_values,
        "normal_listing": normal_listing,
        "listing_status": status,
        "is_common_stock": _is_common_stock(name, profile),
        "security_type": str(profile.get("security_type", "common")),
        "consecutive_operating_loss_years": int(
            _finite(profile.get("consecutive_operating_loss_years"), 0.0) or 0
        ),
        "capital_impaired": bool(profile.get("capital_impaired", False)),
        "overhang_safe": bool(profile.get("overhang_safe", True)),
        "debt_ratio_pct": debt,
        "earnings_turnaround": bool(profile.get("earnings_turnaround", False)),
        "yoy_op_profit_growth_pct": _finite(profile.get("yoy_op_profit_growth_pct")),
        "op_margin_change_qoq_pct": _finite(profile.get("op_margin_change_qoq_pct")),
        "shareholder_event": bool(profile.get("shareholder_event", False)),
        "naver_url": f"https://stock.naver.com/domestic/stock/{str(master.get('ticker', '')).zfill(6)}/price",
    }
    stock["flow_20d"]["divergence_detected"] = flow_price_divergence_detected(stock)
    from .analysis.t0_pattern import score_t0_launch_match
    stock["t0_match_score"] = score_t0_launch_match(
        stock, flow_available=bool(stock.get("flow_available"))
    )
    return stock


def _assign_sector_context(entries: Sequence[dict[str, Any]]) -> None:
    sectors: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unclassified: list[dict[str, Any]] = []
    for entry in entries:
        sector = str(entry["stock"].get("sector") or "업종 미분류").strip()
        if not sector or sector == "업종 미분류":
            unclassified.append(entry)
        else:
            sectors[sector].append(entry)
    for entry in unclassified:
        stock = entry["stock"]
        stock["sector_context"] = {
            "leader_name": "업종 미분류",
            "leader_ticker": str(stock["ticker"]).zfill(6),
            "leader_dist_52w_high_pct": -100.0,
            "catchup_gap_pct": 0.0,
            "sector_high_count": 0,
        }
    for sector_entries in sectors.values():
        def market_cap_eok(item: Mapping[str, Any]) -> float:
            stock = item["stock"]
            return _finite(stock.get("market_cap_eok"), 0.0) or 0.0

        ranked_by_cap = sorted(
            sector_entries,
            key=market_cap_eok,
            reverse=True,
        )
        top_count = max(1, math.ceil(len(ranked_by_cap) * 0.30))
        qualified_ids = {id(item) for item in ranked_by_cap[:top_count]}
        qualified_pool = [
            item for item in sector_entries
            if id(item) in qualified_ids
            or market_cap_eok(item) >= 5000
        ]
        strong_near_high = [
            item for item in qualified_pool
            if float(item["stock"].get("dist_from_52w_high_pct", -100)) >= -15.0
        ]
        leader_pool = strong_near_high or sector_entries
        leader = max(
            leader_pool,
            key=lambda item: (
                market_cap_eok(item),
                float(item["stock"].get("dist_from_52w_high_pct", -100)),
            ),
        )
        leader_stock = leader["stock"]
        high_count = sum(
            float(item["stock"].get("dist_from_52w_high_pct", -100)) >= -5
            for item in sector_entries
        )
        leader_high = float(leader_stock.get("dist_from_52w_high_pct", -100))
        leader_pos = _relative_52w_position(leader_stock)
        for entry in sector_entries:
            stock = entry["stock"]
            own_pos = _relative_52w_position(stock)
            stock["sector_context"] = {
                "leader_name": str(leader_stock["name"]),
                "leader_ticker": str(leader_stock["ticker"]).zfill(6),
                "leader_dist_52w_high_pct": round(leader_high, 4),
                "catchup_gap_pct": round(min(100.0, max(0.0, leader_pos - own_pos)), 2),
                "sector_high_count": high_count,
            }
    from .analysis.t0_pattern import score_t0_launch_match
    for entry in entries:
        stock = entry.get("stock")
        if isinstance(stock, dict):
            stock["t0_match_score"] = score_t0_launch_match(
                stock, flow_available=bool(stock.get("flow_available"))
            )


def _relative_52w_position(stock: Mapping[str, Any]) -> float:
    """Return the current price's clamped position within its 52-week range."""
    price = _finite(stock.get("current_price"), 1.0) or 1.0
    low = _finite(stock.get("week52_low"))
    high = _finite(stock.get("week52_high"))
    if low is None or low <= 0:
        distance = _finite(stock.get("dist_from_52w_low_pct"))
        ratio = 1.0 + (distance or 0.0) / 100.0
        low = price / ratio if ratio > 0 else None
    if high is None or high <= 0:
        distance = _finite(stock.get("dist_from_52w_high_pct"))
        ratio = 1.0 + (distance or 0.0) / 100.0
        high = price / ratio if ratio > 0 else None
    if low is None or high is None or high <= low:
        return 0.0
    return min(100.0, max(0.0, (price - low) / (high - low) * 100.0))


def _passes_low_high_cutoffs(stock: Mapping[str, Any], config: RadarConfig) -> bool:
    low_distance = _finite(stock.get("dist_from_52w_low_pct"))
    high_distance = _finite(stock.get("dist_from_52w_high_pct"))
    return bool(
        low_distance is not None
        and 0 <= low_distance <= config.max_candidate_low_distance_pct
        and high_distance is not None
        and high_distance <= config.max_candidate_high_distance_pct
    )


def _passes_rs_cutoff(stock: Mapping[str, Any], config: RadarConfig) -> bool:
    floor = config.min_candidate_rs_20d_pct
    relative_strength = _finite(stock.get("relative_strength_20d_pct"))
    return floor is None or relative_strength is None or relative_strength >= floor


def _passes_candidate_cutoffs(
    stock: Mapping[str, Any],
    total_score: float,
    config: RadarConfig,
    *,
    min_score: float | None = None,
) -> bool:
    """Apply the configured low-rebound and score limits to a scored stock."""
    score_floor = config.min_candidate_score if min_score is None else min_score
    if not math.isfinite(total_score) or (score_floor > 0 and total_score < score_floor):
        return False
    return _passes_low_high_cutoffs(stock, config) and _passes_rs_cutoff(stock, config)


def _smart_money_flow_totals(stock: Mapping[str, Any]) -> tuple[float, float]:
    """Return 20D and 5D foreign-plus-institutional flow in eok."""
    flow20 = stock.get("flow_20d")
    flow20 = flow20 if isinstance(flow20, Mapping) else {}
    foreign = _finite(flow20.get("foreign_eok"))
    institutional = _finite(flow20.get("inst_eok"))
    if foreign is not None or institutional is not None:
        twenty_day = (foreign or 0.0) + (institutional or 0.0)
    else:
        # Some prepared bundles only have the normalized market-cap percentage.
        twenty_day = _finite(flow20.get("smart_money_mcap_pct"), 0.0) or 0.0

    five_day = _finite(stock.get("smart_money_5d_eok"))
    if five_day is None:
        series = stock.get("price_series")
        if isinstance(series, Sequence) and not isinstance(series, (str, bytes)):
            recent = list(series[-6:])
            if len(recent) >= 6 and all(isinstance(row, Mapping) for row in recent):
                before = _finite(recent[0].get("cum_smart_flow_eok"))
                after = _finite(recent[-1].get("cum_smart_flow_eok"))
                if before is not None and after is not None:
                    five_day = after - before
            elif recent and all(isinstance(row, Mapping) for row in recent):
                daily_values = [
                    _finite(row.get("foreign_eok"), 0.0) + _finite(row.get("inst_eok"), 0.0)
                    for row in recent[-5:]
                ]
                if any("foreign_eok" in row or "inst_eok" in row for row in recent):
                    five_day = sum(value or 0.0 for value in daily_values)
    return twenty_day, five_day if five_day is not None else 0.0


def passes_smart_flow_cutoff(stock: Mapping[str, Any], config: RadarConfig | None = None) -> bool:
    """Require positive 20D or 5D foreign-plus-institutional net buying."""
    active_config = config or RadarConfig.from_env()
    if not active_config.require_positive_smart_flow:
        return True
    twenty_day, five_day = _smart_money_flow_totals(stock)
    return twenty_day > 0 or five_day > 0


def _reference_observation(entry: Mapping[str, Any]) -> dict[str, Any] | None:
    daily = entry["daily"]
    flow_by_day = entry["flows"]
    if len(daily) < 61:
        return None
    window_start = max(0, len(daily) - 252)
    low_index = min(range(window_start, len(daily)), key=lambda index: float(daily[index]["low"]))
    current_stock = entry["stock"]
    low_row = daily[low_index]
    future_index = low_index + 60
    return60 = None
    if future_index < len(daily):
        low_close = float(low_row["close"])
        if low_close > 0:
            return60 = round((float(daily[future_index]["close"]) / low_close - 1) * 100, 4)
    window: list[dict[str, Any]] = []
    cumulative = 0.0
    for index in range(max(0, low_index - 30), min(len(daily), low_index + 31)):
        row = daily[index]
        flow = flow_by_day.get(row["date"], {})
        cumulative += float(flow.get("foreign", 0.0)) + float(flow.get("institutional", 0.0))
        prior = daily[max(0, index - 20):index]
        avg_volume = sum(float(item["volume"]) for item in prior) / len(prior) if prior else 0.0
        closes = [float(item["close"]) for item in daily[max(0, index - 59):index + 1]]
        ma20 = sum(closes[-20:]) / 20 if len(closes) >= 20 else 0.0
        previous_ma20 = sum(closes[-40:-20]) / 20 if len(closes) >= 40 else None
        window.append(
            {
                "relative_day": index - low_index,
                "date": row["date"].isoformat(),
                "open": int(round(float(row["open"]))),
                "close": int(round(float(row["close"]))),
                "volume_ratio_20d": float(row["volume"]) / avg_volume if avg_volume else 0.0,
                "close_above_ma20": bool(ma20 > 0 and float(row["close"]) >= ma20),
                "ma20_slope_positive": previous_ma20 is not None and ma20 > previous_ma20,
                "foreign_eok": round(float(flow.get("foreign", 0.0)), 4),
                "inst_eok": round(float(flow.get("institutional", 0.0)), 4),
                "retail_eok": round(float(flow.get("individual", 0.0)), 4),
                "cum_smart_flow_eok": round(cumulative, 4),
                "market_cap_eok": int(round(_market_cap_eok(daily[:index + 1], entry["naver_row"]))),
            }
        )
    t0_features = _build_stock_features(
        entry["master"], daily, flow_by_day, entry["profile"], entry["naver_row"], end_index=low_index
    )
    stage1_passed = bool(t0_features and evaluate_stage1(t0_features).passed)
    return {
        "ticker": current_stock["ticker"],
        "name": current_stock["name"],
        "stage1_passed": stage1_passed,
        "dist_from_52w_high_pct": current_stock["dist_from_52w_high_pct"],
        "dist_from_52w_low_pct": current_stock["dist_from_52w_low_pct"],
        "hit_52w_low": True,
        "return_60d_pct": return60,
        "market_cap_eok": int(round(_market_cap_eok(daily[:low_index + 1], entry["naver_row"]))),
        "window": window,
    }


def _benchmark_history(
    krx: KRXCollector, start_day: date, end_day: date, logger: logging.Logger
) -> dict[date, float]:
    method = getattr(krx, "get_index_daily_market_data", None)
    if method is None:
        return {}
    try:
        values = method("KOSPI", start_day, end_day)
    except Exception as exc:  # index data is supplementary; stock collection can still run.
        logger.warning("KOSPI benchmark collection failed: %s", exc)
        return {}
    result: dict[date, float] = {}
    for row in values:
        if not isinstance(row, Mapping):
            continue
        day = _row_date(row.get("date"))
        close = _finite(row.get("close"))
        if day and close is not None and close > 0:
            result[day] = close
    return result


def _collect_market_index_histories(
    collector: Any,
    start_day: date,
    end_day: date,
    logger: logging.Logger,
) -> dict[str, dict[date, float]]:
    """Fetch KOSPI and KOSDAQ index series where the configured collector supports them."""
    method = getattr(collector, "get_index_daily_market_data", None)
    if not callable(method):
        return {}
    result: dict[str, dict[date, float]] = {}
    for market in ("KOSPI", "KOSDAQ"):
        try:
            rows = method(market, start_day, end_day)
        except Exception as exc:
            if market == "KOSPI":
                logger.warning("%s benchmark collection failed: %s", market, exc)
            else:
                logger.debug("Optional %s benchmark unavailable: %s", market, exc)
            continue
        close_map = _index_close_map(rows)
        if close_map:
            result[market] = close_map
    return result


def _indexes_as_of(
    index_histories: Mapping[str, Mapping[date, float]], cutoff: date
) -> dict[str, dict[date, float]]:
    return {
        market: {day: close for day, close in values.items() if day <= cutoff}
        for market, values in index_histories.items()
    }


def _make_backtest_periods(
    entries: Sequence[dict[str, Any]],
    benchmark: Mapping[date, float],
    *,
    config: RadarConfig | None = None,
    min_score: float | None = None,
    index_histories: Mapping[str, Mapping[date, float]] | None = None,
) -> list[dict[str, Any]]:
    active_config = config or RadarConfig.from_env()
    if active_config.max_candidates_per_sector < 0:
        raise ValueError("max_candidates_per_sector must be zero or a positive integer")
    score_floor = active_config.min_candidate_score if min_score is None else min_score
    periods: list[dict[str, Any]] = []
    if not entries:
        return periods
    for offset in BACKTEST_TRADING_DAY_OFFSETS:
        historical: list[dict[str, Any]] = []
        for entry in entries:
            daily = entry["daily"]
            anchor_index = len(daily) - offset - 1
            if anchor_index < 60 or anchor_index + 60 >= len(daily):
                continue
            anchor_day = _row_date(daily[anchor_index].get("date"))
            as_of_indexes = _indexes_as_of(index_histories or {}, anchor_day) if anchor_day else {}
            regime = _combined_market_regime(as_of_indexes)
            feature_options: dict[str, Any] = {"end_index": anchor_index}
            if index_histories is not None:
                feature_options.update(
                    index_histories=index_histories,
                    regime_score=market_regime_score(regime),
                )
            stock = _build_stock_features(
                entry["master"], daily, entry["flows"], entry["profile"], entry["naver_row"],
                **feature_options,
            )
            if stock is not None:
                historical.append({"entry": entry, "stock": stock, "anchor_index": anchor_index})
        _assign_sector_context(historical)
        picks: list[dict[str, Any]] = []
        for item in historical:
            entry = item["entry"]
            bars = entry["daily"]
            anchor = item["anchor_index"]
            analysis = score_candidate(item["stock"], active_config)
            if not analysis["passed"]:
                continue
            entry_flows = entry.get("flows", {})
            anchor_days = {
                day
                for bar in bars[max(0, anchor - 19):anchor + 1]
                if (day := _row_date(bar.get("date"))) is not None
            }
            flow_days: set[date] = set()
            if isinstance(entry_flows, Mapping):
                flow_days = {
                    day
                    for raw_day in entry_flows
                    if (day := _row_date(raw_day)) is not None
                }
            has_anchor_flow = bool(anchor_days.intersection(flow_days))
            item_score_floor = score_floor
            if (
                item["stock"].get("market_regime_score") == -1.0
                and score_floor > 0
                and min_score != 0
            ):
                item_score_floor += active_config.bear_regime_min_score_delta
            if not has_anchor_flow:
                item_score_floor = round(item_score_floor * 0.65, 2)
            if not _passes_candidate_cutoffs(
                item["stock"],
                float(analysis["total_score"]),
                active_config,
                min_score=item_score_floor,
            ):
                continue
            if has_anchor_flow and not passes_smart_flow_cutoff(
                item["stock"], active_config
            ):
                continue
            start_close = float(bars[anchor]["close"])
            if start_close <= 0:
                continue
            return20 = (float(bars[anchor + 20]["close"]) / start_close - 1) * 100
            return60 = (float(bars[anchor + 60]["close"]) / start_close - 1) * 100
            picks.append(
                {
                    "ticker": item["stock"]["ticker"],
                    "score": round(float(analysis["total_score"]), 1),
                    "return_20d_pct": round(return20, 4),
                    "return_60d_pct": round(return60, 4),
                }
            )
        picks.sort(key=lambda row: row["score"], reverse=True)
        if active_config.max_candidates_per_sector > 0:
            sectors_by_ticker = {
                item["stock"]["ticker"]: (
                    str(item["stock"].get("sector") or "업종 미분류").strip()
                    or "업종 미분류"
                )
                for item in historical
            }
            capped: list[dict[str, Any]] = []
            sector_counts: dict[str, int] = defaultdict(int)
            for pick in picks:
                sector = sectors_by_ticker.get(pick["ticker"], "업종 미분류")
                if sector_counts[sector] >= active_config.max_candidates_per_sector:
                    continue
                sector_counts[sector] += 1
                capped.append(pick)
            picks = capped
        picks = picks[:20]
        anchor_days = [
            item["entry"]["daily"][item["anchor_index"]]["date"]
            for item in historical
        ]
        period_day = max(anchor_days).isoformat() if anchor_days else ""
        benchmark_return = 0.0
        if period_day:
            anchor_day = _as_date(period_day)
            benchmark_days = sorted(day for day in benchmark if day >= anchor_day)
            if benchmark_days:
                first_day = benchmark_days[0]
                later_days = [day for day in benchmark_days if day > first_day]
                if first_day in benchmark and len(later_days) >= 60:
                    end_day = later_days[59]
                    first_close = benchmark[first_day]
                    if first_close > 0:
                        benchmark_return = (benchmark[end_day] / first_close - 1) * 100
        if picks:
            periods.append(
                {
                    "period": period_day,
                    "picks": picks,
                    "kospi_return_60d_pct": round(benchmark_return, 4),
                }
            )
    return periods


def _selected_markets(markets: str | Iterable[str]) -> tuple[str, ...]:
    values = markets.split(",") if isinstance(markets, str) else list(markets)
    selected = tuple(dict.fromkeys(str(value).strip().upper() for value in values if str(value).strip()))
    if not selected or any(value not in {"KOSPI", "KOSDAQ"} for value in selected):
        raise ValueError("markets must be a comma-separated subset of KOSPI,KOSDAQ")
    return selected


def _market_allocations(
    markets: Sequence[str], max_stocks: int | None
) -> dict[str, int] | None:
    if max_stocks is None:
        return None
    if len(markets) <= 1:
        return {market: max_stocks for market in markets}
    base, remainder = divmod(max_stocks, len(markets))
    return {
        market: base + (1 if index < remainder else 0)
        for index, market in enumerate(markets)
    }


def _sample_market_master(
    master: Sequence[dict[str, Any]], markets: Sequence[str], max_stocks: int | None
) -> list[dict[str, Any]]:
    allocations = _market_allocations(markets, max_stocks)
    if allocations is None:
        return list(master)
    sampled: list[dict[str, Any]] = []
    for market in markets:
        limit = allocations[market]
        if limit <= 0:
            continue
        rows = [row for row in master if str(row.get("market", "")).upper() == market]
        sampled.extend(rows[:limit])
    return sampled


def _latest_market_master(krx: KRXCollector, requested: date | None) -> tuple[date, list[dict[str, Any]]]:
    if requested is not None:
        master = krx.get_market_master(requested)
        if not master:
            raise ValueError(f"no KRX listings found for {requested.isoformat()}")
        return requested, master
    for days_back in range(0, 16):
        day = date.today() - timedelta(days=days_back)
        try:
            master = krx.get_market_master(day)
        except Exception:
            if days_back == 15:
                raise
            continue
        if master:
            return day, master
    raise RuntimeError("no recent KRX trading-day listing master found in the last 15 days")


def build_live_bundle(
    *,
    krx_collector: KRXCollector | Any | None = None,
    naver_collector: NaverCollector | Any | None = None,
    dart_collector: Any | None = None,
    market_date: date | datetime | str | None = None,
    markets: str | Iterable[str] = ("KOSPI", "KOSDAQ"),
    max_stocks: int | None = None,
    workers: int = 4,
    full_history: bool = False,
    min_score: float | None = None,
    cache_dir: str | None = None,
    source: str = "auto",
    disable_dart: bool = False,
    include_undersized_common: bool = False,
    config: RadarConfig | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Collect a live universe and return a bundle understood by ``_build_snapshot``.

    Collector dependencies are injectable for deterministic, network-free tests.
    Individual ticker errors are logged and omitted so one bad upstream response
    cannot prevent a usable daily snapshot.
    """
    log = logger or LOGGER
    if max_stocks is not None and max_stocks < 1:
        raise ValueError("max_stocks must be positive")
    if workers < 1:
        raise ValueError("workers must be positive")
    if min_score is not None and (not math.isfinite(min_score) or min_score < 0):
        raise ValueError("min_score must be a finite number greater than or equal to zero")
    if source not in {"auto", "naver", "krx"}:
        raise ValueError("source must be auto, naver, or krx")
    active_config = config or RadarConfig.from_env()
    if active_config.max_candidates_per_sector < 0:
        raise ValueError("max_candidates_per_sector must be zero or a positive integer")
    if (
        not math.isfinite(active_config.bear_regime_min_score_delta)
        or active_config.bear_regime_min_score_delta < 0
    ):
        raise ValueError("bear_regime_min_score_delta must be finite and non-negative")
    if (
        active_config.min_candidate_rs_20d_pct is not None
        and not math.isfinite(active_config.min_candidate_rs_20d_pct)
    ):
        raise ValueError("min_candidate_rs_20d_pct must be finite or None")
    if source == "auto":
        has_krx_credentials = bool(
            (os.getenv("KRX_ID") or "").strip() and (os.getenv("KRX_PW") or "").strip()
        )
        if has_krx_credentials:
            try:
                return build_live_bundle(
                    krx_collector=krx_collector,
                    naver_collector=naver_collector,
                    dart_collector=dart_collector,
                    market_date=market_date,
                    markets=markets,
                    max_stocks=max_stocks,
                    workers=workers,
                    full_history=full_history,
                    min_score=min_score,
                    cache_dir=cache_dir,
                    source="krx",
                    disable_dart=disable_dart,
                    include_undersized_common=include_undersized_common,
                    config=active_config,
                    logger=log,
                )
            except Exception as exc:
                log.warning("KRX collection failed; falling back to Naver only: %s", exc)
        return build_live_bundle(
            krx_collector=krx_collector,
            naver_collector=naver_collector,
            dart_collector=dart_collector,
            market_date=market_date,
            markets=markets,
            max_stocks=max_stocks,
            workers=workers,
            full_history=full_history,
            min_score=min_score,
            cache_dir=cache_dir,
            source="naver",
            disable_dart=disable_dart,
            include_undersized_common=include_undersized_common,
            config=active_config,
            logger=log,
        )
    cache = JsonCache(cache_dir or str(active_config.cache_dir))
    naver = naver_collector or NaverCollector(cache=cache)
    krx = None
    if source == "krx":
        krx = krx_collector or KRXCollector(cache=cache)
    dart = None
    if not disable_dart:
        if dart_collector is not None:
            dart = dart_collector
        elif active_config.opendart_api_key:
            from .collectors.dart import DartCollector

            dart = DartCollector(active_config.opendart_api_key, cache=cache)
    selected_markets = _selected_markets(markets)
    requested_day = _as_date(market_date) if market_date is not None else None
    if source == "krx":
        assert krx is not None
        end_day, all_master = _latest_market_master(krx, requested_day)
        selected_master = [
            dict(row)
            for row in all_master
            if str(row.get("market", "")).upper() in selected_markets
        ]
        master = _sample_market_master(selected_master, selected_markets, max_stocks)
    else:
        end_day = requested_day or datetime.now(SEOUL).date()
        while requested_day is None and not is_krx_trading_day(end_day):
            end_day -= timedelta(days=1)
        allocations = _market_allocations(selected_markets, max_stocks)
        if allocations is not None and len(selected_markets) > 1:
            master = []
            for market in selected_markets:
                per_market_limit = allocations[market]
                if per_market_limit <= 0:
                    continue
                listing_options = {"max_pages": max(1, math.ceil(per_market_limit / 100))}
                rows = naver.get_market_master(end_day, (market,), **listing_options)
                market_rows = [
                    dict(row) for row in rows
                    if str(row.get("market", "")).upper() == market
                ]
                master.extend(market_rows[:per_market_limit])
        else:
            listing_options: dict[str, Any] = {}
            if max_stocks is not None:
                listing_options["max_pages"] = max(1, math.ceil(max_stocks / 100))
            all_master = [
                dict(row)
                for row in naver.get_market_master(end_day, selected_markets, **listing_options)
                if str(row.get("market", "")).upper() in selected_markets
            ]
            master = _sample_market_master(all_master, selected_markets, max_stocks)
    if not master:
        raise ValueError(f"the selected markets contain no {source.upper()} listings")

    if source == "naver":
        naver_by_ticker = {
            str(row["ticker"]).strip().upper().zfill(6): row for row in master
        }
    else:
        naver_by_ticker: dict[str, dict[str, Any]] = {}
        allocations = _market_allocations(selected_markets, max_stocks)
        for market in selected_markets:
            per_market_limit = allocations[market] if allocations is not None else None
            if per_market_limit is not None and per_market_limit <= 0:
                continue
            try:
                listing_options: dict[str, Any] = {"cache_date": end_day}
                if per_market_limit is not None:
                    listing_options["max_pages"] = max(1, math.ceil(per_market_limit / 100))
                for row in naver.get_market_stocks(market, **listing_options):
                    if isinstance(row, Mapping) and row.get("ticker"):
                        naver_by_ticker[str(row["ticker"]).strip().upper().zfill(6)] = dict(row)
            except Exception as exc:
                log.warning("Naver %s market listing collection failed: %s", market, exc)
    primary = krx if source == "krx" else naver

    start_day = end_day - timedelta(days=HISTORY_CALENDAR_DAYS)
    exclusion_keys = (
        "normal_listing", "common_stock", "market_cap_ok", "price_ok", "liquidity_ok",
        "financial_safe", "debt_ok", "overhang_safe",
    )
    exclusions = {key: 0 for key in exclusion_keys}
    preselected_master: list[dict[str, Any]] = []
    lookup_only_stocks: list[dict[str, Any]] = []
    for master_row in master:
        ticker = str(master_row.get("ticker", "")).strip().upper().zfill(6)
        naver_row = naver_by_ticker.get(ticker, {})
        listing = {**master_row, **naver_row}
        name = str(master_row.get("name") or naver_row.get("name") or ticker)
        common_stock = _is_common_stock(name, {})
        if not common_stock:
            exclusions["common_stock"] += 1
        has_market_cap = any(
            listing.get(key) is not None for key in ("market_cap_eok", "market_cap")
        )
        market_cap = _market_cap_eok([], listing)
        undersized = has_market_cap and market_cap < active_config.min_market_cap_eok
        collect_undersized_common = include_undersized_common and common_stock and undersized
        if undersized and not collect_undersized_common:
            exclusions["market_cap_ok"] += 1
        failed_reasons: list[str] = []
        if not common_stock:
            failed_reasons.append("보통주 외 종목(우선주·ETF·스팩·리츠 등)")
        if undersized and not collect_undersized_common:
            failed_reasons.append(
                f"시가총액 {market_cap:.0f}억 원으로 최소 기준({active_config.min_market_cap_eok}억 원) 미만"
            )
        if failed_reasons:
            lookup_only = _lookup_only_payload(master_row, naver_row, failed_reasons)
            if lookup_only is not None:
                lookup_only_stocks.append(lookup_only)
            continue
        preselected_master.append(master_row)

    industry_map: dict[str, str] = {}
    get_industry_map = getattr(naver, "get_industry_map", None)
    if preselected_master and callable(get_industry_map):
        try:
            candidate_map = get_industry_map(end_day)
            if isinstance(candidate_map, Mapping):
                industry_map = {str(code).strip(): str(name).strip() for code, name in candidate_map.items()}
        except Exception as exc:
            log.warning("Naver industry list collection failed: %s", exc)

    def collect_one(
        master_row: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, tuple[str, ...], str | None, int]:
        ticker = str(master_row.get("ticker", "")).strip().upper().zfill(6)
        naver_row = naver_by_ticker.get(ticker, {})
        try:
            daily = _daily_rows(primary.get_daily_market_data(ticker, start_day, end_day))
            if len(daily) < 10:
                raise ValueError(f"only {len(daily)} valid daily bars")
            trailing = daily[-20:]
            average_value_eok = (
                sum(float(row["trading_value"]) for row in trailing)
                / len(trailing)
                / WON_PER_EOK
            )
            early_rejections: list[str] = []
            if average_value_eok < active_config.min_avg_value_20d_eok:
                early_rejections.append("liquidity_ok")
            if float(daily[-1]["volume"]) <= 0:
                early_rejections.append("normal_listing")
            if early_rejections:
                reasons: list[str] = []
                if "liquidity_ok" in early_rejections:
                    reasons.append(
                        f"20일 평균 거래대금 {average_value_eok:.1f}억 원으로 최소 유동성({active_config.min_avg_value_20d_eok:g}억 원) 미달"
                    )
                if "normal_listing" in early_rejections:
                    reasons.append("최근 거래량 0(거래정지 가능)")
                lookup_only = _lookup_only_payload(
                    master_row, naver_row, reasons, daily=daily
                )
                return None, lookup_only, tuple(early_rejections), None, 0

            if source == "naver":
                trend_pages = FULL_TREND_MAX_PAGES if full_history else 1
                raw_flows = primary.get_investor_trading_value(
                    ticker, start_day, end_day, max_pages=trend_pages
                )
            else:
                raw_flows = primary.get_investor_trading_value(ticker, start_day, end_day)
            flows = _flow_rows(raw_flows)
            profile = naver.get_stock_profile(ticker, cache_date=end_day)
            if not isinstance(profile, Mapping):
                raise ValueError("Naver profile response is not an object")
            profile = dict(profile)
            industry_code = str(profile.get("industry_code") or "").strip()
            if (not profile.get("sector") or profile.get("sector") == "업종 미분류") and industry_code:
                normalized_code = industry_code
                padded_code = industry_code
                if industry_code.isdigit():
                    normalized_code = industry_code.lstrip("0") or "0"
                    padded_code = industry_code.zfill(4)
                profile["sector"] = (
                    industry_map.get(industry_code)
                    or industry_map.get(normalized_code)
                    or industry_map.get(padded_code)
                    or WICS_UPJONG_NAMES.get(industry_code)
                    or WICS_UPJONG_NAMES.get(normalized_code)
                    or WICS_UPJONG_NAMES.get(padded_code)
                    or f"업종#{industry_code}"
                )
            feature_naver_row = dict(naver_row)
            if (
                feature_naver_row.get("market_cap") is None
                and feature_naver_row.get("market_cap_eok") is None
                and profile.get("market_cap") is not None
            ):
                feature_naver_row["market_cap"] = profile["market_cap"]
            stock = _build_stock_features(master_row, daily, flows, profile, feature_naver_row)
            if stock is None:
                raise ValueError("insufficient price history to build a candidate")
            dart_failures = 0
            if dart is not None and stock.get("is_common_stock", True) and stock.get("normal_listing", True):
                try:
                    result = dart.get_company_events(
                        ticker,
                        as_of_date=end_day,
                        overhang_lookback_days=active_config.overhang_lookback_days,
                        overhang_max_events=active_config.overhang_max_events,
                        catalyst_lookback_days=active_config.catalyst_lookback_days,
                    )
                    if not isinstance(result, Mapping):
                        raise ValueError("OpenDART event response is not an object")
                    if result.get("available") is False:
                        raise ValueError("OpenDART did not return usable disclosure data")
                    stock["overhang_safe"] = bool(stock.get("overhang_safe", True)) and bool(
                        result.get("overhang_safe", True)
                    )
                    stock["shareholder_event"] = bool(stock.get("shareholder_event", False)) or bool(
                        result.get("shareholder_event", False)
                    )
                    stock["shareholder_event_summary"] = str(
                        result.get("shareholder_event_summary", "") or ""
                    )
                    recent_disclosures = result.get("recent_disclosures", [])
                    stock["recent_disclosures"] = (
                        list(recent_disclosures[:5])
                        if isinstance(recent_disclosures, list) else []
                    )
                except Exception as exc:
                    dart_failures = 1
                    stock["overhang_safe"] = False
                    stock["shareholder_event_summary"] = ""
                    log.warning("OpenDART collection failed for %s: %s", ticker, exc)
            return (
                {
                    "master": master_row,
                    "daily": daily,
                    "flows": flows,
                    "profile": profile,
                    "naver_row": feature_naver_row,
                    "stock": stock,
                },
                None,
                (),
                None,
                dart_failures,
            )
        except Exception as exc:
            return None, None, (), str(exc), 0

    if workers == 1:
        results = [collect_one(master_row) for master_row in preselected_master]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="radar-stock") as pool:
            results = list(pool.map(collect_one, preselected_master))
    entries: list[dict[str, Any]] = []
    collection_failures = 0
    dart_failures = 0
    for master_row, (entry, lookup_only, early_rejections, failure, dart_error_count) in zip(preselected_master, results):
        ticker = str(master_row.get("ticker", "")).strip().upper().zfill(6)
        dart_failures += dart_error_count
        if lookup_only is not None:
            lookup_only_stocks.append(lookup_only)
        for key in early_rejections:
            exclusions[key] += 1
        if failure:
            collection_failures += 1
            log.warning("Skipping %s (%s): %s", ticker, master_row.get("name", "unknown"), failure)
            fallback = _lookup_only_payload(
                master_row,
                naver_by_ticker.get(ticker, {}),
                [f"시세·피처 수집 실패: {failure}"],
            )
            if fallback is not None:
                lookup_only_stocks.append(fallback)
        elif entry is not None:
            entries.append(entry)

    _, observed_exclusions = filter_stage1(
        (entry["stock"] for entry in entries), active_config
    )
    for key, count in observed_exclusions.items():
        exclusions[key] += count
    _assign_sector_context(entries)

    # Quarterly financials only help the Stage 4 score. Fetch them for stocks
    # that already pass Stage 1 and can plausibly reach the configured final
    # score after the maximum 12-point earnings uplift.
    quarter_method = getattr(naver, "get_quarterly_financial_metrics", None)
    if callable(quarter_method):
        score_floor = active_config.min_candidate_score if min_score is None else min_score
        pre_quarter_floor = max(0.0, score_floor - 15.0)
        for entry in entries:
            stock = entry["stock"]
            analysis = score_candidate(stock, active_config)
            if not analysis["passed"]:
                continue
            if not _passes_candidate_cutoffs(
                stock, float(analysis["total_score"]), active_config, min_score=pre_quarter_floor
            ):
                continue
            if not passes_smart_flow_cutoff(stock, active_config):
                continue
            try:
                quarterly = quarter_method(stock["ticker"], cache_date=end_day)
            except Exception:
                # The quarterly endpoint is enrichment only; annual profile
                # values and the existing candidate remain usable on failure.
                continue
            if not isinstance(quarterly, Mapping):
                continue
            trend = quarterly.get("quarterly_trend", [])
            stock["quarterly_trend"] = (
                list(trend[-4:]) if isinstance(trend, list) else []
            )
            margin_change = _finite(quarterly.get("op_margin_change_qoq_pct"))
            if margin_change is not None:
                stock["op_margin_change_qoq_pct"] = margin_change
                entry["profile"]["op_margin_change_qoq_pct"] = margin_change
            quarterly_turnaround = bool(quarterly.get("quarterly_turnaround"))
            stock["quarterly_turnaround"] = quarterly_turnaround
            stock["earnings_turnaround"] = bool(
                stock.get("earnings_turnaround") or quarterly_turnaround
            )
            entry["profile"]["quarterly_turnaround"] = quarterly_turnaround
            entry["profile"]["earnings_turnaround"] = stock["earnings_turnaround"]

    reference_observations = [
        observation for entry in entries
        if (observation := _reference_observation(entry)) is not None
    ]
    winners, controls = classify_reference_groups(reference_observations)
    if source == "naver" and not full_history:
        selected_references = [
            *winners[:REFERENCE_SAMPLE_PER_GROUP],
            *controls[:REFERENCE_SAMPLE_PER_GROUP],
        ]
        selected_tickers = {str(row.get("ticker", "")).zfill(6) for row in selected_references}
        history_entries = [entry for entry in entries if entry["stock"]["ticker"] in selected_tickers]

        def collect_full_trend(entry: dict[str, Any]) -> tuple[dict[str, Any], dict[date, dict[str, float]] | None]:
            try:
                rows = naver.get_investor_trading_value(
                    entry["stock"]["ticker"], start_day, end_day, max_pages=FULL_TREND_MAX_PAGES
                )
                return entry, _flow_rows(rows)
            except Exception as exc:
                log.warning("Naver full trend expansion failed for %s: %s", entry["stock"]["ticker"], exc)
                return entry, None

        if history_entries:
            if workers == 1:
                expanded = [collect_full_trend(entry) for entry in history_entries]
            else:
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="radar-history") as pool:
                    expanded = list(pool.map(collect_full_trend, history_entries))
            for entry, historical_flows in expanded:
                if historical_flows is not None:
                    entry["flows"] = historical_flows
            reference_observations = [
                observation for entry in entries
                if entry["stock"]["ticker"] in selected_tickers
                and (observation := _reference_observation(entry)) is not None
            ]
            winners, controls = classify_reference_groups(reference_observations)
    index_histories = _collect_market_index_histories(primary, start_day, end_day, log)
    regime = _combined_market_regime(index_histories)
    regime_score = market_regime_score(regime)
    for entry in entries:
        entry["stock"]["relative_strength_20d_pct"] = relative_strength_20d_pct(
            entry["daily"],
            index_histories,
            str(entry["master"].get("market", "KOSPI")),
        )
        entry["stock"]["market_regime_score"] = regime_score
    for lookup_only in lookup_only_stocks:
        lookup_daily = lookup_only.pop("_daily_for_rs", None)
        lookup_only["relative_strength_20d_pct"] = (
            relative_strength_20d_pct(
                lookup_daily,
                index_histories,
                str(lookup_only.get("market", "KOSPI")),
            )
            if lookup_daily else None
        )
    benchmark = index_histories.get("KOSPI", {})
    backtest_periods = _make_backtest_periods(
        entries,
        benchmark,
        config=active_config,
        min_score=min_score,
        index_histories=index_histories,
    )
    # Phase 15 & 16 consume the same daily and investor-flow records already
    # collected for this run without making another provider request.
    t0_entries: list[dict[str, Any]] = []
    for entry in entries:
        t0_entries.append({
            "master": dict(entry["master"]),
            "profile": dict(entry["profile"]),
            "naver_row": dict(entry["naver_row"]),
            "stock": dict(entry["stock"]),
            "daily": [
                {**row, "date": _as_date(row["date"]).isoformat()}
                for row in entry["daily"]
            ],
            "flows": [
                {"date": day.isoformat(), **dict(flow)}
                for day, flow in sorted(entry["flows"].items())
            ],
        })
    t0_index_histories = {
        market: [
            {"date": day.isoformat(), "close": close}
            for day, close in sorted(rows.items())
        ]
        for market, rows in index_histories.items()
    }
    log.info(
        "Live pipeline collected %d/%d tickers; skipped %d (%d collection failures); reference samples %d winners/%d controls; backtest periods %d",
        len(entries), len(master), len(master) - len(entries), collection_failures,
        len(winners), len(controls), len(backtest_periods),
    )
    return {
        "market_date": end_day.isoformat(),
        "market_regime": regime,
        "market_regime_score": regime_score,
        "data_mode": "live",
        "data_sources": (
            (["pykrx", "naver_stock_api"] if source == "krx" else ["naver_stock_api"])
            + (["opendart"] if dart is not None else [])
        ),
        "universe_count": len(master),
        "stocks": [entry["stock"] for entry in entries],
        "t0_entries": t0_entries,
        "t0_index_histories": t0_index_histories,
        "peak_entries": t0_entries,
        "lookup_only_stocks": lookup_only_stocks,
        "reference_observations": reference_observations,
        "backtest_periods": backtest_periods,
        "retrospective_period_label": "최근 52주 (KRX·네이버 증권 수집 데이터)",
        "backtest_lookback_label": "70·95·120·145·170거래일 전 워크포워드 컷오프 검증",
        "collection_stats": {
            "requested": len(master),
            "collected": len(entries),
            "skipped": len(master) - len(entries),
            "collection_failures": collection_failures,
            "dart_failures": dart_failures,
            "source": source,
            "exclusions": exclusions,
        },
        "reference_groups": {"winners": len(winners), "controls": len(controls)},
    }


def build_peak_exit_snapshot(
    bundle: Mapping[str, Any], *, config: RadarConfig | None = None,
    fee_bps_round_trip: float = 35.0,
    slippage_bps_per_side: float = 5.0,
) -> PeakExitSnapshot:
    """Build Phase 16 from the existing live bundle without extra requests."""
    return analyze_peak_exit_snapshot(
        bundle,
        config=config or RadarConfig.from_env(),
        fee_bps_round_trip=fee_bps_round_trip,
        slippage_bps_per_side=slippage_bps_per_side,
    )


def build_pullback_snapshot(
    bundle: Mapping[str, Any], *, allow_negative_flow: bool = False,
    config: RadarConfig | None = None, max_per_sector: int = 2,
) -> PullbackSnapshot:
    """Build Track B from the already collected bundle without extra requests."""
    if max_per_sector < 0:
        raise ValueError("max_per_sector must be zero or a positive integer")
    stocks = bundle.get("stocks")
    if not isinstance(stocks, list):
        raise ValueError("pullback input must contain a stocks array")
    candidates: list[dict[str, Any]] = []
    stage1_passed = 0
    qualified = 0
    active_config = config or RadarConfig.from_env()
    for stock in stocks:
        if not isinstance(stock, Mapping):
            continue
        gate = evaluate_stage1(stock, active_config)
        stage1_passed += int(gate.passed)
        result = score_pullback(
            stock,
            stage1_passed=gate.passed,
            allow_negative_flow=allow_negative_flow,
            config=active_config,
        )
        if result["gate_failures"]:
            continue
        qualified += 1
        if result["total_score"] < 50 or result["pullback_tier"] is None:
            continue
        flow = stock.get("flow_20d")
        flow = dict(flow) if isinstance(flow, Mapping) else {}
        flow.setdefault("foreign_eok", 0.0)
        flow.setdefault("inst_eok", 0.0)
        flow.setdefault("retail_eok", 0.0)
        flow.setdefault("smart_money_mcap_pct", 0.0)
        flow.setdefault("twin_buy_days", 0)
        flow.setdefault("divergence_detected", False)
        value = {
            "ticker": stock.get("ticker"),
            "name": stock.get("name") or stock.get("ticker"),
            "market": str(stock.get("market") or "KOSPI").upper(),
            "sector": stock.get("sector") or "업종 미분류",
            "current_price": stock.get("current_price"),
            "change_1d_pct": stock.get("change_1d_pct", 0.0),
            "market_cap_eok": stock.get("market_cap_eok", 0),
            "avg_value_20d_eok": stock.get("avg_value_20d_eok", 0.0),
            "dist_from_52w_high_pct": stock.get("dist_from_52w_high_pct", 0.0),
            "dist_from_52w_low_pct": stock.get("dist_from_52w_low_pct", 0.0),
            "ma20": stock.get("ma20", 0.0),
            "ma60": stock.get("ma60", 0.0),
            "volume_ratio_20d": stock.get("volume_ratio_20d", 0.0),
            "vol_dryup_10_60_ratio": stock.get("vol_dryup_10_60_ratio"),
            "relative_strength_20d_pct": stock.get("relative_strength_20d_pct"),
            "total_score": result["total_score"],
            "grade": result["grade"],
            "pullback_tier": result["pullback_tier"],
            "scores": result["scores"],
            "flow_20d": flow,
            "smart_money_5d_eok": stock.get("smart_money_5d_eok", 0.0),
            "fundamentals": stock.get("fundamentals") or {
                "per": None, "pbr": None, "roe_pct": None,
                "debt_ratio_pct": None, "op_margin_pct": None,
                "turnaround_label": "자료 부족",
            },
            "rebound_confirmed": result["rebound_confirmed"],
            "rebound_signals": result["rebound_signals"],
            "price_series": stock.get("price_series") or [],
            "evidence_reasons": result["evidence_reasons"],
            "risk_notes": result["risk_notes"],
            "quarterly_trend": list(stock.get("quarterly_trend") or [])[-4:],
            "recent_disclosures": list(stock.get("recent_disclosures") or [])[:5],
            "naver_url": stock.get("naver_url") or (
                f"https://stock.naver.com/domestic/stock/{normalize_ticker_code(stock.get('ticker'))}/price"
            ),
        }
        candidates.append(value)
    candidates.sort(key=lambda row: row["total_score"], reverse=True)
    selected: list[dict[str, Any]] = []
    sector_counts: dict[str, int] = defaultdict(int)
    for candidate in candidates:
        sector = str(candidate.get("sector") or "업종 미분류").strip() or "업종 미분류"
        if max_per_sector > 0 and sector_counts[sector] >= max_per_sector:
            continue
        selected.append(candidate)
        sector_counts[sector] += 1
        if len(selected) >= 20:
            break
    final = selected
    for index, candidate in enumerate(final, start=1):
        candidate["rank"] = index
    market_date = _as_date(bundle.get("market_date") or date.today())
    meta = {
        "generated_at": datetime.now().astimezone(),
        "market_date": market_date,
        "data_mode": bundle.get("data_mode", "live"),
        "market_regime": bundle.get("market_regime"),
        "universe_count": int(_finite(bundle.get("universe_count"), len(stocks)) or 0),
        "stage1_passed_count": stage1_passed,
        "pullback_qualified_count": qualified,
        "final_candidate_count": len(final),
        "data_sources": list(bundle.get("data_sources") or []),
    }
    return PullbackSnapshot.model_validate({"meta": meta, "candidates": final})


def build_t0_snapshot(
    bundle: Mapping[str, Any], *, config: RadarConfig | None = None,
    allow_negative_flow: bool = False, max_per_sector: int = 2,
) -> T0PatternSnapshot:
    """Build T0 analysis from the bundle's collected histories only."""
    return build_t0_pattern_snapshot(
        bundle,
        config=config or RadarConfig.from_env(),
        allow_negative_flow=allow_negative_flow,
        max_per_sector=max_per_sector,
    )


def calibrated_scores(
    analysis: Mapping[str, Any], weights: Mapping[str, float]
) -> tuple[dict[str, float], float]:
    """Use exactly the same score calibration for radar and lookup."""
    raw = analysis.get("scores", {})
    scores: dict[str, float] = {}
    for stage, budget in (("stage2_price", 30), ("stage3_flow", 35), ("stage4_catalyst", 35)):
        raw_score = _finite(raw.get(stage), 0.0)
        weight = _finite(weights.get(stage), 0.0)
        calibrated = (raw_score or 0.0) / budget * (weight or 0.0)
        scores[stage] = round(min(100.0, max(0.0, calibrated)), 1)
    total = round(min(100.0, max(0.0, sum(scores.values()))), 1)
    return scores, total


def _reference_stage_scores(
    stock: Mapping[str, Any],
    config: RadarConfig,
    weights: Mapping[str, float],
) -> tuple[dict[str, float], float, list[str]]:
    """Score later stages for diagnosis without changing the Stage 1 gate."""
    stages = (
        score_stage2(stock, config),
        score_stage3(stock, config),
        score_stage4(stock, config),
    )
    raw_scores = {
        key: stage.score
        for key, stage in zip(
            ("stage2_price", "stage3_flow", "stage4_catalyst"), stages
        )
    }
    scores, total = calibrated_scores({"scores": raw_scores}, weights)
    evidence = generate_evidence_reasons(stages)
    fallbacks = [
        f"{label} 참고 점수는 {stage.score:.1f}/{stage.maximum:.0f}점입니다."
        for label, stage in zip(("가격·거래량", "수급", "업종·실적"), stages)
    ]
    for reason in fallbacks:
        if len(evidence) >= 3:
            break
        if reason not in evidence:
            evidence.append(reason)
    return scores, total, evidence[:4]


def _lookup_nonnegative(value: Any, default: float = 0.0) -> float:
    number = _finite(value, default)
    return max(0.0, float(default if number is None else number))


def _lookup_score(value: Any) -> float:
    number = _finite(value, 0.0)
    return round(min(100.0, max(0.0, float(number or 0.0))), 1)


def candidate_explanations(
    stock: Mapping[str, Any], analysis: Mapping[str, Any]
) -> tuple[list[str], list[str]]:
    """Enrich screener explanations consistently with the radar snapshot."""
    evidence_reasons = list(analysis["evidence_reasons"])
    event_summary = str(stock.get("shareholder_event_summary", "") or "").strip()
    if stock.get("shareholder_event") and event_summary:
        dart_reason = f"DART 공시: {event_summary}"
        event_reason_index = next(
            (
                index for index, reason in enumerate(evidence_reasons)
                if "주주환원/공시 촉매" in reason
            ),
            None,
        )
        if event_reason_index is not None:
            evidence_reasons[event_reason_index] = dart_reason
        elif len(evidence_reasons) < 4:
            evidence_reasons.append(dart_reason)
        elif evidence_reasons:
            evidence_reasons[-1] = dart_reason
    risk_notes = list(analysis["risk_notes"])
    relative_strength = stock.get("relative_strength_20d_pct")
    try:
        relative_strength = float(relative_strength) if relative_strength is not None else None
    except (TypeError, ValueError):
        relative_strength = None
    if relative_strength is not None and math.isfinite(relative_strength):
        if relative_strength >= 3.0:
            evidence_reasons.append(
                f"지수 대비 초과강세: 20D 상대강도 +{relative_strength:.1f}%p"
            )
        if relative_strength <= -5.0:
            risk_notes.append(
                f"지수 대비 약세 주의: 20D 상대강도 {relative_strength:.1f}%p"
            )
    twenty_day_flow, five_day_flow = _smart_money_flow_totals(stock)
    if twenty_day_flow <= 0 < five_day_flow:
        guidance = "20일 누적 수급은 음수이나 최근 5거래일 외인·기관 순매수로 반전 초입"
        if guidance not in risk_notes:
            risk_notes.append(guidance)
    return evidence_reasons, risk_notes


def apply_sector_cap(prepared: list[dict], maximum: int) -> list[dict]:
    """Apply the cap to score-ordered stocks before the global Top 20 cut."""
    if maximum <= 0:
        return prepared
    sector_counts: dict[str, int] = {}
    diverse: list[dict] = []
    for candidate in prepared:
        sector = str(candidate.get("sector") or "업종 미분류").strip() or "업종 미분류"
        if sector_counts.get(sector, 0) >= maximum:
            continue
        sector_counts[sector] = sector_counts.get(sector, 0) + 1
        diverse.append(candidate)
    return diverse


def _lookup_cutoff(
    stock: Mapping[str, Any], stage1_passed: bool, failed_reasons: Sequence[str],
    total_score: float, config: RadarConfig, effective_min_score: float,
) -> tuple[SelectionStatus, str] | None:
    """Return the first failed eligibility gate, in lookup contract order."""
    if not stage1_passed:
        return "STAGE1_FAILED", "1단계 지뢰 제거 탈락: " + "; ".join(failed_reasons)
    if not _passes_low_high_cutoffs(stock, config):
        low = stock.get("dist_from_52w_low_pct")
        high = stock.get("dist_from_52w_high_pct")
        return (
            "CUTOFF_LOW_HIGH",
            f"52주 저점 대비 {low}% · 고점 대비 {high}%로 바닥권 기준"
            f"(저점 0~{config.max_candidate_low_distance_pct:g}% · 고점 {config.max_candidate_high_distance_pct:g}% 이하) 미충족.",
        )
    relative_strength = _finite(stock.get("relative_strength_20d_pct"))
    rs_floor = config.min_candidate_rs_20d_pct
    if rs_floor is not None and relative_strength is not None and relative_strength < rs_floor:
        return (
            "CUTOFF_RS",
            f"최근 20거래일 지수 대비 상대강도 {relative_strength:.1f}%p로 급락 소외주 컷오프({rs_floor:g}%p) 미달.",
        )
    if not passes_smart_flow_cutoff(stock, config):
        twenty, five = _smart_money_flow_totals(stock)
        return "CUTOFF_FLOW", f"외인·기관 합산 20일 {twenty:+.2f}억 원 · 5일 {five:+.2f}억 원으로 순매수 기준 미충족."
    if not math.isfinite(total_score) or total_score < effective_min_score:
        return "CUTOFF_SCORE", f"종합 {total_score:.1f}점으로 최소 선정 점수 {effective_min_score:g}점 미달."
    return None


def _lookup_item(
    stock: Mapping[str, Any], analysis: Mapping[str, Any], gate: GateResult,
    scores: Mapping[str, float], total: float, status: SelectionStatus, summary: str,
    *, rank: int | None = None,
) -> StockLookupItem:
    flow = {key: stock["flow_20d"][key] for key in LookupFlowSummary.model_fields if key != "divergence_detected"}
    flow["divergence_detected"] = flow_price_divergence_detected(stock)
    context = {key: stock["sector_context"][key] for key in LookupSectorContext.model_fields}
    evidence, risks = candidate_explanations(stock, analysis)
    if not gate.passed:
        risks = list(dict.fromkeys([*gate.failed_reasons, *risks]))
    raw_price_series = stock.get("price_series", [])
    closes: list[int] = []
    if isinstance(raw_price_series, Sequence) and not isinstance(raw_price_series, (str, bytes)):
        for point in raw_price_series[-20:]:
            if not isinstance(point, Mapping):
                continue
            close = _finite(point.get("close"))
            if close is None:
                continue
            rounded_close = int(round(close))
            if rounded_close > 0:
                closes.append(rounded_close)
    fallback_ma20 = sum(closes) / len(closes) if len(closes) == 20 else 0.0
    safe_scores = {key: _lookup_score(scores.get(key)) for key in StageScores.model_fields}
    safe_total = _lookup_score(total)
    fields = (
        "ticker", "name", "market", "sector", "current_price", "change_1d_pct", "market_cap_eok",
        "avg_value_20d_eok", "dist_from_52w_low_pct", "dist_from_52w_high_pct", "volume_ratio_20d",
        "fundamentals", "naver_url",
    )
    item_values = {key: stock[key] for key in fields}
    item_values.update({
        "ticker": normalize_ticker_code(stock.get("ticker")),
        "market_cap_eok": int(round(_lookup_nonnegative(stock.get("market_cap_eok")))),
        "avg_value_20d_eok": round(_lookup_nonnegative(stock.get("avg_value_20d_eok")), 4),
        "volume_ratio_20d": round(_lookup_nonnegative(stock.get("volume_ratio_20d")), 4),
    })
    summary_text = " ".join(str(summary or "").split()) or "선정 상태를 확인할 수 없습니다."
    return StockLookupItem.model_validate({
        **item_values,
        "relative_strength_20d_pct": _finite(stock.get("relative_strength_20d_pct")),
        "ma20": round(_lookup_nonnegative(stock.get("ma20"), fallback_ma20), 4),
        "stage1_passed": gate.passed,
        "stage1_failed_reasons": list(gate.failed_reasons),
        "selection_status": status,
        "selection_summary": summary_text,
        "rank": rank,
        "total_score": safe_total,
        "grade": grade_for_score(safe_total),
        "scores": safe_scores,
        "flow_20d": flow,
        "smart_money_5d_eok": _smart_money_flow_totals(stock)[1],
        "sector_context": context,
        "evidence_reasons": evidence,
        "risk_notes": risks,
        "recent_closes": closes,
        "rebound_confirmed": analysis.get("rebound_confirmed"),
        "rebound_signals": list(analysis.get("rebound_signals", [])),
        "quarterly_trend": list(stock.get("quarterly_trend", []) or [])[-4:],
        "recent_disclosures": list(stock.get("recent_disclosures", []) or [])[:5],
    })


def _lookup_only_item(stock: Mapping[str, Any]) -> StockLookupItem:
    """Validate a minimal Stage 1 failure row without fabricating deep features."""
    ticker = str(normalize_ticker_code(stock.get("ticker")))
    name = str(stock.get("name") or ticker)
    current_price = _lookup_nonnegative(stock.get("current_price"))
    if current_price <= 0:
        raise ValueError("lookup-only ticker has no positive current price")
    reasons = [str(reason) for reason in stock.get("stage1_failed_reasons", []) if str(reason).strip()]
    if not reasons:
        reasons = ["필수 시세·유동성·상장 정보가 부족해 정밀 스크리닝에서 제외되었습니다."]
    summary = (
        "1단계 지뢰/기준 미달: " + "; ".join(reasons) +
        ". 정밀 재무·수급 진단은 상단 '실시간 1종목 정밀 조회'를 이용하세요."
    )
    summary = " ".join(summary.split())
    zero_flow = {
        "foreign_eok": 0.0,
        "inst_eok": 0.0,
        "smart_money_mcap_pct": 0.0,
        "twin_buy_days": 0,
        "divergence_detected": False,
    }
    zero_scores = {"stage2_price": 0.0, "stage3_flow": 0.0, "stage4_catalyst": 0.0}
    recent_closes = [
        int(round(number))
        for value in stock.get("recent_closes", [])
        if (number := _finite(value)) is not None and int(round(number)) > 0
    ][-20:]
    return StockLookupItem.model_validate({
        "ticker": ticker,
        "name": name,
        "market": str(stock.get("market") or "KOSPI").upper(),
        "sector": str(stock.get("sector") or "업종 미분류"),
        "current_price": max(1, int(round(current_price))),
        "change_1d_pct": _finite(stock.get("change_1d_pct"), 0.0) or 0.0,
        "market_cap_eok": int(round(_lookup_nonnegative(stock.get("market_cap_eok")))),
        "avg_value_20d_eok": round(_lookup_nonnegative(stock.get("avg_value_20d_eok")), 4),
        "dist_from_52w_low_pct": _finite(stock.get("dist_from_52w_low_pct"), 0.0) or 0.0,
        "dist_from_52w_high_pct": _finite(stock.get("dist_from_52w_high_pct"), 0.0) or 0.0,
        "volume_ratio_20d": round(_lookup_nonnegative(stock.get("volume_ratio_20d")), 4),
        "relative_strength_20d_pct": _finite(stock.get("relative_strength_20d_pct")),
        "ma20": round(_lookup_nonnegative(stock.get("ma20")), 4),
        "stage1_passed": False,
        "stage1_failed_reasons": reasons,
        "selection_status": "STAGE1_FAILED",
        "selection_summary": summary,
        "rank": None,
        "total_score": 0.0,
        "grade": "B",
        "scores": zero_scores,
        "flow_20d": zero_flow,
        "smart_money_5d_eok": 0.0,
        "sector_context": {
            "leader_name": name,
            "leader_dist_52w_high_pct": _finite(stock.get("dist_from_52w_high_pct"), 0.0) or 0.0,
            "catchup_gap_pct": 0.0,
        },
        "fundamentals": {
            "per": None,
            "pbr": None,
            "roe_pct": None,
            "debt_ratio_pct": None,
            "op_margin_pct": None,
            "turnaround_label": "자료 부족",
        },
        "evidence_reasons": [],
        "risk_notes": reasons,
        "naver_url": f"https://stock.naver.com/domestic/stock/{ticker}/price",
        "recent_closes": recent_closes,
        "rebound_confirmed": None,
        "rebound_signals": [],
        "quarterly_trend": [],
        "recent_disclosures": [],
    })


def build_lookup_snapshot(
    bundle: Mapping[str, Any], snapshot: RadarSnapshot, *, config: RadarConfig | None = None,
) -> StockLookupSnapshot:
    """Index every already-collected stock; never call a collector.

    Replay the pre-Top-20 sector cap in stable score order, not just the
    sectors represented in the final Top 20 (some capped stocks rank lower).
    """
    active_config = config or RadarConfig.from_env()
    weights = snapshot.retrospective.calibrated_weights.model_dump()
    effective_min_score = snapshot.meta.effective_min_score
    if effective_min_score is None:
        effective_min_score = active_config.min_candidate_score
    final = {normalize_ticker_code(candidate.ticker): candidate for candidate in snapshot.candidates}
    evaluated = []
    eligible: list[dict] = []
    skipped_item_ids: set[int] = set()
    for stock in bundle["stocks"]:
        ticker = normalize_ticker_code(stock.get("ticker")) if isinstance(stock, Mapping) else ""
        try:
            analysis = score_candidate(stock, active_config)
            gate = evaluate_stage1(stock, active_config)
            if gate.passed:
                scores, total = calibrated_scores(analysis, weights)
            else:
                scores, total, evidence = _reference_stage_scores(
                    stock, active_config, weights
                )
                analysis = {**analysis, "evidence_reasons": evidence}
            cutoff = _lookup_cutoff(
                stock, gate.passed, gate.failed_reasons, total, active_config, effective_min_score
            )
        except Exception as exc:
            LOGGER.warning("Skipping lookup item %s: %s", ticker, exc)
            skipped_item_ids.add(id(stock))
            continue
        evaluated.append((stock, analysis, gate, scores, total, cutoff))
        if cutoff is None:
            eligible.append({"ticker": normalize_ticker_code(stock.get("ticker")), "sector": stock["sector"], "total_score": total})
    eligible.sort(key=lambda row: row["total_score"], reverse=True)
    uncapped = {row["ticker"] for row in apply_sector_cap(eligible, active_config.max_candidates_per_sector)}
    items = []
    for stock, analysis, gate, scores, total, cutoff in evaluated:
        ticker = normalize_ticker_code(stock.get("ticker"))
        candidate = final.get(ticker)
        rank = None
        if candidate is not None:
            rank = candidate.rank
            scores, total = candidate.scores.model_dump(), candidate.total_score
            status, summary = "TOP_CANDIDATE", f"오늘 Top 20 최종 후보 {rank}위로 선정되었습니다 (종합 {total:.1f}점 · {candidate.grade}등급)."
        elif cutoff is not None:
            status, summary = cutoff
        elif ticker not in uncapped:
            status, summary = "SECTOR_CAPPED", f"선정 기준을 충족했으나 동일 업종 최대 {active_config.max_candidates_per_sector}종목 분산 캡으로 제외되었습니다."
        else:
            status, summary = "RANK_OUTSIDE_TOP20", "선정 기준을 충족했으나 전체 종합 점수 상위 20위권 밖입니다."
        try:
            item = _lookup_item(stock, analysis, gate, scores, total, status, summary, rank=rank)
        except Exception as exc:
            LOGGER.warning("Skipping lookup item %s: %s", ticker, exc)
            skipped_item_ids.add(id(stock))
            continue
        items.append(item)
    if skipped_item_ids:
        filtered_bundle = dict(bundle)
        filtered_bundle["stocks"] = [
            stock for stock in bundle["stocks"] if id(stock) not in skipped_item_ids
        ]
        return build_lookup_snapshot(filtered_bundle, snapshot, config=active_config)
    included_tickers = {item.ticker for item in items}
    lookup_only_rows = bundle.get("lookup_only_stocks", [])
    if isinstance(lookup_only_rows, Sequence) and not isinstance(lookup_only_rows, (str, bytes)):
        for stock in lookup_only_rows:
            ticker = normalize_ticker_code(stock.get("ticker")) if isinstance(stock, Mapping) else ""
            if not isinstance(stock, Mapping) or ticker in included_tickers:
                continue
            try:
                item = _lookup_only_item(stock)
            except Exception as exc:
                LOGGER.warning("Skipping lookup item %s: %s", ticker, exc)
                continue
            items.append(item)
            included_tickers.add(item.ticker)
    items.sort(key=lambda item: (-item.market_cap_eok, item.ticker))
    return StockLookupSnapshot(
        schema_version="1.0.0",
        meta={
            "generated_at": snapshot.meta.generated_at, "market_date": snapshot.meta.market_date,
            "data_mode": snapshot.meta.data_mode, "market_regime": snapshot.meta.market_regime or "NEUTRAL",
            "effective_min_score": effective_min_score, "total_stocks": len(items),
        },
        stocks=items,
    )


def write_lookup_snapshot(snapshot: StockLookupSnapshot, path: Path) -> None:
    """Serialize before replacing the target with a same-directory temp file."""
    path = Path(path)
    if len(snapshot.stocks) > 50:
        payload = json.dumps(
            snapshot.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":")
        ) + "\n"
    else:
        payload = snapshot.model_dump_json(indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class _InspectCache(JsonCache):
    """Refresh volatile quotes/flows during today's inspection, not weekly fundamentals."""

    _VOLATILE = frozenset({
        "naver-market", "naver-daily", "naver-investor", "naver-index",
        "naver-stock", "opendart-list",
    })

    def get(self, namespace: str, key: str, cache_date: date | None = None) -> Any | None:
        if namespace in self._VOLATILE and (cache_date or date.today()) == date.today():
            return None
        return super().get(namespace, key, cache_date)


def inspect_stock_snapshot(
    query: str, *, market_date: date | datetime | str | None = None,
    cache_dir: str | Path | None = None, disable_dart: bool = False,
    naver_collector: Any | None = None, dart_collector: Any | None = None,
    config: RadarConfig | None = None,
) -> StockLookupSnapshot:
    """Collect and diagnose just one ticker, retaining metadata for CLI export."""
    from .exit_monitor import _sector_for_profile, resolve_ticker_query

    active_config = config or RadarConfig.from_env()
    as_of = _as_date(market_date) if market_date is not None else date.today()
    cache = _InspectCache(cache_dir or active_config.cache_dir)
    naver = naver_collector or NaverCollector(cache=cache)
    if not str(query or "").strip():
        raise ValueError("종목명 또는 6자리 종목코드를 입력하세요")
    listings = naver.get_market_master(as_of, ("KOSPI", "KOSDAQ"))
    ticker, name = resolve_ticker_query(query, listings)
    listing = next((dict(row) for row in listings if str(row.get("ticker", "")).zfill(6) == ticker), {})
    profile = dict(naver.get_stock_profile(ticker, cache_date=as_of))
    market = str(listing.get("market") or profile.get("market") or "").upper()
    if market not in {"KOSPI", "KOSDAQ"}:
        raise ValueError(f"종목 {ticker}의 KOSPI/KOSDAQ 시장을 확인할 수 없습니다")
    industry_map = {}
    industry_method = getattr(naver, "get_industry_map", None)
    if callable(industry_method):
        try:
            industry_map = industry_method(as_of) or {}
        except Exception as exc:
            LOGGER.warning("Naver industry list collection failed: %s", exc)
    profile["sector"] = _sector_for_profile(profile, listing, industry_map)
    master = {"ticker": ticker, "name": listing.get("name") or profile.get("name") or name, "market": market}
    naver_row = dict(listing)
    for field in ("market_cap", "market_cap_eok"):
        if naver_row.get(field) is None and profile.get(field) is not None:
            naver_row[field] = profile[field]

    start_day = as_of - timedelta(days=HISTORY_CALENDAR_DAYS)
    daily = [
        row for row in _daily_rows(naver.get_daily_market_data(ticker, start_day, as_of))
        if row["date"] <= as_of
    ]
    flows = _flow_rows(naver.get_investor_trading_value(ticker, start_day, as_of, max_pages=FULL_TREND_MAX_PAGES))
    histories = _indexes_as_of(_collect_market_index_histories(naver, start_day, as_of, LOGGER), as_of)
    regime = _combined_market_regime(histories)
    # Historical daily prices must not use today's profile's 52-week range or
    # listed daily percentage; annual/quarterly profile itself is latest available.
    historical = market_date is not None and as_of < date.today()
    stock = _build_stock_features(
        master, daily, flows, profile, naver_row,
        end_index=len(daily) - 1 if historical else None,
        index_histories=histories, regime_score=market_regime_score(regime),
    )
    if stock is None:
        raise ValueError(f"종목 {ticker}의 유효한 일봉이 10거래일 미만입니다")
    # _build_stock_features supplies a self-leader fallback with a zero gap.
    quarter_method = getattr(naver, "get_quarterly_financial_metrics", None)
    if callable(quarter_method):
        try:
            quarterly = quarter_method(ticker, cache_date=as_of)
            if isinstance(quarterly, Mapping):
                trend = quarterly.get("quarterly_trend", [])
                stock["quarterly_trend"] = (
                    list(trend[-4:]) if isinstance(trend, list) else []
                )
                margin_change = _finite(quarterly.get("op_margin_change_qoq_pct"))
                if margin_change is not None:
                    stock["op_margin_change_qoq_pct"] = margin_change
                stock["quarterly_turnaround"] = bool(quarterly.get("quarterly_turnaround"))
                stock["earnings_turnaround"] = bool(stock.get("earnings_turnaround") or stock["quarterly_turnaround"])
        except Exception as exc:
            LOGGER.warning("Naver quarterly collection failed for %s: %s", ticker, exc)

    dart = None if disable_dart else dart_collector
    if dart is None and not disable_dart and active_config.opendart_api_key:
        from .collectors.dart import DartCollector

        dart = DartCollector(active_config.opendart_api_key, cache=cache)
    if dart is not None:
        try:
            events = dart.get_company_events(
                ticker, as_of_date=as_of,
                overhang_lookback_days=active_config.overhang_lookback_days,
                overhang_max_events=active_config.overhang_max_events,
                catalyst_lookback_days=active_config.catalyst_lookback_days,
            )
            if not isinstance(events, Mapping) or events.get("available") is False:
                raise ValueError("OpenDART did not return usable disclosure data")
            stock["overhang_safe"] = bool(stock["overhang_safe"] and events.get("overhang_safe", True))
            stock["shareholder_event"] = bool(stock["shareholder_event"] or events.get("shareholder_event", False))
            stock["shareholder_event_summary"] = str(events.get("shareholder_event_summary") or "")
            recent_disclosures = events.get("recent_disclosures", [])
            stock["recent_disclosures"] = (
                list(recent_disclosures[:5]) if isinstance(recent_disclosures, list) else []
            )
        except Exception as exc:
            stock["overhang_safe"] = False
            LOGGER.warning("OpenDART collection failed for %s: %s", ticker, exc)

    floor = active_config.min_candidate_score
    if regime == "BEAR" and floor > 0:
        floor += active_config.bear_regime_min_score_delta
    if not math.isfinite(floor) or floor < 0:
        raise ValueError("effective_min_score must be finite and non-negative")
    gate = evaluate_stage1(stock, active_config)
    analysis = score_candidate(stock, active_config)
    # No reference population to calibrate against: use the normal stage scores.
    if gate.passed:
        scores = analysis["scores"]
        total = round(sum(scores.values()), 1)
    else:
        weights = {"stage2_price": 30.0, "stage3_flow": 35.0, "stage4_catalyst": 35.0}
        scores, total, evidence = _reference_stage_scores(stock, active_config, weights)
        analysis = {**analysis, "evidence_reasons": evidence}
    cutoff = _lookup_cutoff(stock, gate.passed, gate.failed_reasons, total, active_config, floor)
    status, summary = cutoff or (
        "RANK_OUTSIDE_TOP20",
        "개별 선정 기준을 충족했으나 단일 종목 조회로 Top 20 순위·업종 캡은 확인할 수 없습니다.",
    )
    item = _lookup_item(stock, analysis, gate, scores, total, status, summary)
    if historical:
        item.risk_notes.append("가격·수급은 지정일 기준이며 재무·시가총액은 최신 제공 자료일 수 있습니다.")
    return StockLookupSnapshot(
        schema_version="1.0.0",
        meta={
            "generated_at": datetime.now().astimezone(), "market_date": as_of,
            "data_mode": "live", "market_regime": regime,
            "effective_min_score": floor, "total_stocks": 1,
        },
        stocks=[item],
    )


def inspect_stock(
    query: str, *, market_date: date | datetime | str | None = None,
    cache_dir: str | Path | None = None, disable_dart: bool = False,
    naver_collector: Any | None = None, dart_collector: Any | None = None,
    config: RadarConfig | None = None,
) -> StockLookupItem:
    """Return a single live diagnosis with the same fields as the lookup index."""
    return inspect_stock_snapshot(
        query, market_date=market_date, cache_dir=cache_dir, disable_dart=disable_dart,
        naver_collector=naver_collector, dart_collector=dart_collector, config=config,
    ).stocks[0]
