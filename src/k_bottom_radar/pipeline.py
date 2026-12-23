"""Live KRX/Naver collection and normalized screener feature construction."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
import logging
import math
import os
import re
from statistics import pstdev
from typing import Any, Iterable, Mapping, Sequence

from .analysis.retrospective import classify_reference_groups
from .collectors.cache import JsonCache
from .collectors.krx import KRXCollector
from .collectors.naver import NaverCollector
from .config import RadarConfig
from .screener import score_candidate
from .screener.stage3_flow import flow_price_divergence_detected
from .screener.stage1_filter import evaluate_stage1, filter_stage1


WON_PER_EOK = 100_000_000
HISTORY_CALENDAR_DAYS = 430
BACKTEST_TRADING_DAY_OFFSETS = (240, 180, 120)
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
    avg_value_20d = sum(float(row["trading_value"]) for row in trailing20) / len(trailing20) / WON_PER_EOK
    avg_volume20 = sum(float(row["volume"]) for row in trailing20) / len(trailing20)
    ratio = _rolling_volume_ratio(bars, len(bars) - 1)
    std20 = pstdev([float(row["volume"]) for row in trailing20]) if len(trailing20) > 1 else 0.0
    std60 = pstdev([float(row["volume"]) for row in trailing60]) if len(trailing60) > 1 else 0.0
    ma20 = sum(closes[-20:]) / 20 if len(closes) >= 20 else 0.0
    ma60 = sum(closes[-60:]) / 60 if len(closes) >= 60 else 0.0
    previous_ma20 = sum(closes[-40:-20]) / 20 if len(closes) >= 40 else None
    ma20_slope_positive = previous_ma20 is not None and ma20 > previous_ma20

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
        "relative_strength_20d_pct": relative_strength_20d_pct(
            bars, index_histories, str(master.get("market", "KOSPI"))
        ),
        "market_regime_score": regime_score,
        "recent_bars": recent_bars,
        "volume_std_20d": round(std20, 4),
        "volume_std_60d": round(std60, 4),
        "ma20": round(ma20, 4),
        "ma60": round(ma60, 4),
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
    low_distance = _finite(stock.get("dist_from_52w_low_pct"))
    high_distance = _finite(stock.get("dist_from_52w_high_pct"))
    return bool(
        low_distance is not None
        and 0 <= low_distance <= config.max_candidate_low_distance_pct
        and high_distance is not None
        and high_distance <= config.max_candidate_high_distance_pct
    )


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
            item_score_floor = score_floor
            if (
                item["stock"].get("market_regime_score") == -1.0
                and score_floor > 0
                and min_score != 0
            ):
                item_score_floor += active_config.bear_regime_min_score_delta
            if not _passes_candidate_cutoffs(
                item["stock"],
                float(analysis["total_score"]),
                active_config,
                min_score=item_score_floor,
            ):
                continue
            if not passes_smart_flow_cutoff(item["stock"], active_config):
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
        end_day = requested_day or date.today()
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
        naver_by_ticker = {str(row["ticker"]).zfill(6): row for row in master}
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
                        naver_by_ticker[str(row["ticker"]).zfill(6)] = dict(row)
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
    for master_row in master:
        ticker = str(master_row.get("ticker", "")).zfill(6)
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
        if undersized:
            exclusions["market_cap_ok"] += 1
        if not common_stock or undersized:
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
    ) -> tuple[dict[str, Any] | None, tuple[str, ...], str | None, int]:
        ticker = str(master_row.get("ticker", "")).zfill(6)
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
                return None, tuple(early_rejections), None, 0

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
                (),
                None,
                dart_failures,
            )
        except Exception as exc:
            return None, (), str(exc), 0

    if workers == 1:
        results = [collect_one(master_row) for master_row in preselected_master]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="radar-stock") as pool:
            results = list(pool.map(collect_one, preselected_master))
    entries: list[dict[str, Any]] = []
    collection_failures = 0
    dart_failures = 0
    for master_row, (entry, early_rejections, failure, dart_error_count) in zip(preselected_master, results):
        ticker = str(master_row.get("ticker", "")).zfill(6)
        dart_failures += dart_error_count
        for key in early_rejections:
            exclusions[key] += 1
        if failure:
            collection_failures += 1
            log.warning("Skipping %s (%s): %s", ticker, master_row.get("name", "unknown"), failure)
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
    benchmark = index_histories.get("KOSPI", {})
    backtest_periods = _make_backtest_periods(
        entries,
        benchmark,
        config=active_config,
        min_score=min_score,
        index_histories=index_histories,
    )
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
        "reference_observations": reference_observations,
        "backtest_periods": backtest_periods,
        "retrospective_period_label": "최근 52주 (KRX·네이버 증권 수집 데이터)",
        "backtest_lookback_label": "120·180·240거래일 전 가격·수급 컷오프 (재무는 최신 프로필)",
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
