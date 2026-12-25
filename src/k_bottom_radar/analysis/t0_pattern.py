"""T0 winner/control analysis, leak-free walk-forward, and low-match scoring."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, datetime
import math
from statistics import median
from typing import Any

from ..config import DEFAULT_CONFIG, RadarConfig
from ..models import normalize_ticker_code
from ..t0_models import (
    T0BacktestPeriod,
    T0BacktestReport,
    T0LowCandidate,
    T0PatternSnapshot,
    T0PhaseMetric,
    T0WinnerCase,
)
from ..screener.stage1_filter import evaluate_stage1
from ..screener.stage3_flow import flow_price_divergence_detected


T0_TRADING_DAY_OFFSETS = (70, 95, 120, 145, 170)
T0_BACKTEST_LABEL = "70·95·120·145·170거래일 전 무누수 T0 패턴 워크포워드 검증"
PHASE_METRICS = (
    ("pre20_vol_dryup_ratio", "pre_t0", "저점 직전 10D/60D 거래량 응축비", "배"),
    ("pre20_avg_range_pct", "pre_t0", "저점 직전 20D 평균 일중 변동폭", "%"),
    ("pre20_smart_flow_mcap_pct", "pre_t0", "저점 직전 20D 외인·기관 선취매", "%"),
    ("launch_days_to_ma20", "launch", "저점 후 20일선 첫 회복 소요일", "일"),
    ("launch_vol_breakout_rate_pct", "launch", "이륙 초입 2배↑ 기준봉 출현율", "%"),
    ("launch_smart_flow_mcap_pct", "launch", "이륙 초입 외인·기관 시총비 수급", "%"),
    ("launch_twin_buy_days", "launch", "이륙 초입 외인·기관 쌍끌이 일수", "일"),
    ("launch_rs_20d_pct", "launch", "이륙 초입 20D 지수 대비 상대강도", "%p"),
)


def _num(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _day(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def _daily(entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = entry.get("daily", entry.get("history", []))
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    rows: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        day = _day(item.get("date"))
        close = _num(item.get("close"), 0.0)
        if day is None or close <= 0:
            continue
        opening = _num(item.get("open"), close)
        high = _num(item.get("high"), close)
        low = _num(item.get("low"), close)
        if opening <= 0:
            opening = close
        if high <= 0:
            high = close
        if low <= 0:
            low = close
        rows.append({
            **item,
            "date": day,
            "open": opening,
            "high": max(high, opening, close),
            "low": min(low, opening, close),
            "close": close,
            "volume": max(0.0, _num(item.get("volume"))),
            "trading_value": max(0.0, _num(item.get("trading_value"))),
        })
    rows.sort(key=lambda row: row["date"])
    return rows


def _flows(entry: Mapping[str, Any]) -> dict[date, dict[str, float]]:
    raw = entry.get("flows", {})
    result: dict[date, dict[str, float]] = {}
    if isinstance(raw, Mapping):
        iterable = raw.items()
        for raw_day, fields in iterable:
            day = _day(raw_day)
            if day is None or not isinstance(fields, Mapping):
                continue
            result[day] = {
                "foreign": _num(fields.get("foreign", fields.get("foreign_eok"))),
                "institutional": _num(fields.get("institutional", fields.get("inst_eok"))),
                "individual": _num(fields.get("individual", fields.get("retail_eok"))),
            }
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for fields in raw:
            if not isinstance(fields, Mapping):
                continue
            day = _day(fields.get("date"))
            if day is None:
                continue
            result[day] = {
                "foreign": _num(fields.get("foreign", fields.get("foreign_eok"))),
                "institutional": _num(fields.get("institutional", fields.get("inst_eok"))),
                "individual": _num(fields.get("individual", fields.get("retail_eok"))),
            }
    return result


def _index_maps(value: Any) -> dict[str, dict[date, float]]:
    if not isinstance(value, Mapping):
        return {}
    result: dict[str, dict[date, float]] = {}
    for market, rows in value.items():
        values: dict[date, float] = {}
        if isinstance(rows, Mapping):
            iterable = rows.items()
            for raw_day, raw_close in iterable:
                day = _day(raw_day)
                close = _num(raw_close)
                if day is not None and close > 0:
                    values[day] = close
        elif isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
            for row in rows:
                if not isinstance(row, Mapping):
                    continue
                day = _day(row.get("date"))
                close = _num(row.get("close"))
                if day is not None and close > 0:
                    values[day] = close
        result[str(market).upper()] = values
    return result


def _market_return(
    index_map: Mapping[date, float], start: date, end: date
) -> float | None:
    if start not in index_map or end not in index_map or index_map[start] <= 0:
        return None
    return (index_map[end] / index_map[start] - 1) * 100


def _relative_strength(
    bars: Sequence[Mapping[str, Any]], index_histories: Mapping[str, Mapping[date, float]], market: str
) -> float | None:
    if len(bars) < 21:
        return None
    first, last = bars[-21], bars[-1]
    first_day, last_day = first["date"], last["date"]
    start, finish = _num(first.get("close")), _num(last.get("close"))
    benchmark = index_histories.get(str(market).upper()) or index_histories.get("KOSPI") or index_histories.get("KOSDAQ")
    if benchmark is None or start <= 0:
        return None
    market_return = _market_return(benchmark, first_day, last_day)
    if market_return is None:
        return None
    return round((finish / start - 1) * 100 - market_return, 4)


def _entry_parts(entry: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]:
    stock = entry.get("stock")
    stock = stock if isinstance(stock, Mapping) else entry
    master = entry.get("master")
    master = master if isinstance(master, Mapping) else stock
    profile = entry.get("profile")
    profile = profile if isinstance(profile, Mapping) else stock.get("fundamentals", {})
    naver_row = entry.get("naver_row")
    naver_row = naver_row if isinstance(naver_row, Mapping) else {}
    return stock, master, profile, naver_row


def _market_cap_eok(bars: Sequence[Mapping[str, Any]], stock: Mapping[str, Any], naver_row: Mapping[str, Any]) -> float:
    for row in reversed(bars):
        value = _num(row.get("market_cap"))
        if value > 0:
            return value / 100_000_000 if value >= 100_000_000 else value
    explicit = _num(naver_row.get("market_cap_eok"))
    if explicit > 0:
        return explicit
    fallback = _num(naver_row.get("market_cap"), _num(stock.get("market_cap_eok")))
    if fallback <= 0:
        fallback = _num(stock.get("market_cap_eok"))
    fallback_eok = fallback / 100_000_000 if fallback >= 100_000_000 else fallback
    # Naver's daily bars can omit market cap. Infer the dated value from the
    # latest cap/price pair and the as-of close so historical scoring does not
    # reuse today's market-cap amount as if it were historical.
    latest_price = _num(stock.get("current_price"))
    as_of_price = _num(bars[-1].get("close")) if bars else 0.0
    if fallback_eok > 0 and latest_price > 0 and as_of_price > 0:
        return fallback_eok * as_of_price / latest_price
    return fallback_eok


def _state_at(
    entry: Mapping[str, Any],
    end_index: int,
    index_histories: Mapping[str, Mapping[date, float]],
) -> dict[str, Any] | None:
    all_bars = _daily(entry)
    bars = all_bars[:end_index + 1]
    if len(bars) < 10:
        return None
    stock, master, profile, naver_row = _entry_parts(entry)
    current = bars[-1]
    recent252 = bars[-252:]
    high = max(_num(row.get("high"), _num(row.get("close"))) for row in recent252)
    low = min(_num(row.get("low"), _num(row.get("close"))) for row in recent252)
    price = _num(current.get("close"))
    trailing20 = bars[-20:]
    trailing60 = bars[-60:]
    volumes20 = [float(row["volume"]) for row in trailing20]
    volumes60 = [float(row["volume"]) for row in trailing60]
    avg20_volume = sum(volumes20) / len(volumes20) if volumes20 else 0.0
    avg60_volume = sum(volumes60) / len(volumes60) if volumes60 else 0.0
    avg10_volume = sum(float(row["volume"]) for row in bars[-10:]) / min(10, len(bars))
    closes = [float(row["close"]) for row in bars]
    ma20 = sum(closes[-20:]) / 20 if len(closes) >= 20 else 0.0
    ma60 = sum(closes[-60:]) / 60 if len(closes) >= 60 else 0.0
    previous_ma20 = sum(closes[-40:-20]) / 20 if len(closes) >= 40 else None
    average_range = sum(
        (float(row["high"]) - float(row["low"])) / float(row["close"]) * 100
        for row in trailing20 if float(row["close"]) > 0
    ) / max(1, sum(float(row["close"]) > 0 for row in trailing20))
    flow_map = _flows(entry)
    last20 = [flow_map.get(row["date"], {}) for row in trailing20]
    last5 = last20[-5:]
    foreign = sum(_num(row.get("foreign")) for row in last20)
    institutional = sum(_num(row.get("institutional")) for row in last20)
    retail = sum(_num(row.get("individual")) for row in last20)
    flow5 = sum(_num(row.get("foreign")) + _num(row.get("institutional")) for row in last5)
    asof_stock = {**stock, "current_price": price}
    market_cap = _market_cap_eok(bars, asof_stock, naver_row)
    smart_pct = (foreign + institutional) / market_cap * 100 if market_cap > 0 else 0.0
    flow_available = any(row["date"] in flow_map for row in trailing20)
    twin_days = sum(
        _num(row.get("foreign")) > 0 and _num(row.get("institutional")) > 0
        for row in last20
    )
    recent_bars: list[dict[str, Any]] = []
    breakout = False
    for index in range(max(0, len(bars) - 10), len(bars)):
        row = bars[index]
        previous = bars[max(0, index - 20):index]
        average = sum(float(item["volume"]) for item in previous) / len(previous) if previous else 0.0
        ratio = float(row["volume"]) / average if average > 0 else 0.0
        recent_bars.append({
            "date": row["date"].isoformat(), "open": row["open"], "close": row["close"],
            "volume": row["volume"], "volume_ratio_20d": ratio,
        })
        if row["open"] > 0 and row["close"] >= row["open"] * 1.03 and ratio >= 1.8:
            breakout = True
    relative_strength = _relative_strength(
        bars, index_histories, str(master.get("market") or stock.get("market") or "KOSPI")
    )
    rebound_signals: list[str] = []
    if ma20 > 0 and price >= ma20:
        rebound_signals.append("20일선 회복")
    if breakout:
        rebound_signals.append("거래량 기준봉")
    if (previous_ma20 is not None and ma20 > previous_ma20) or (ma60 > 0 and price >= ma60):
        rebound_signals.append("추세 양전환")
    market = str(master.get("market") or stock.get("market") or "KOSPI").upper()
    sector = str(profile.get("sector") or stock.get("sector") or "업종 미분류")
    fundamentals = stock.get("fundamentals")
    fundamentals = fundamentals if isinstance(fundamentals, Mapping) else {}
    if not fundamentals:
        fundamentals = profile
    historical = end_index < len(all_bars) - 1
    if historical:
        # The collected bundle has no dated fundamentals or disclosure history.
        # Do not let today's balance-sheet, earnings, or DART data affect a
        # historical score or gate.
        fundamentals = {}
    days = [row["date"] for row in trailing20]
    cumulative = 0.0
    price_series = []
    for row in trailing20:
        flow = flow_map.get(row["date"], {})
        cumulative += _num(flow.get("foreign")) + _num(flow.get("institutional"))
        price_series.append({
            "date": row["date"].strftime("%m-%d"),
            "close": max(1, int(round(row["close"]))),
            "cum_smart_flow_eok": round(cumulative, 4),
        })
    previous_close = _num(bars[-2].get("close")) if len(bars) > 1 else price
    state = {
        "ticker": normalize_ticker_code(stock.get("ticker") or master.get("ticker")),
        "name": str(stock.get("name") or master.get("name") or ""),
        "market": market,
        "sector": sector,
        "current_price": max(1, int(round(price))),
        "change_1d_pct": (price / previous_close - 1) * 100 if previous_close > 0 else 0.0,
        "market_cap_eok": max(0, int(round(market_cap))),
        "avg_value_20d_eok": sum(float(row["trading_value"]) for row in trailing20) / len(trailing20) / 100_000_000,
        "dist_from_52w_low_pct": (price / low - 1) * 100 if low > 0 else 0.0,
        "dist_from_52w_high_pct": (price / high - 1) * 100 if high > 0 else 0.0,
        "volume_ratio_20d": float(current["volume"]) / avg20_volume if avg20_volume > 0 else 0.0,
        "avg_range_20d_pct": average_range,
        "vol_dryup_10_60_ratio": avg10_volume / avg60_volume if avg60_volume > 0 else None,
        "relative_strength_20d_pct": relative_strength,
        "ma20": ma20,
        "ma60": ma60,
        "ma20_slope_positive": previous_ma20 is not None and ma20 > previous_ma20,
        "above_ma60": ma60 > 0 and price >= ma60,
        "volume_breakout": breakout,
        "rebound_signals": rebound_signals,
        "recent_bars": recent_bars,
        "flow_20d": {
            "foreign_eok": foreign,
            "inst_eok": institutional,
            "retail_eok": retail,
            "smart_money_mcap_pct": smart_pct,
            "twin_buy_days": int(twin_days),
            "divergence_detected": bool(stock.get("flow_20d", {}).get("divergence_detected", False))
            if isinstance(stock.get("flow_20d"), Mapping) else False,
        },
        "smart_money_5d_eok": flow5,
        "flow_available": flow_available,
        "normal_listing": bool(stock.get("normal_listing", profile.get("normal_listing", True))),
        "is_common_stock": bool(stock.get("is_common_stock", profile.get("is_common_stock", True))),
        "debt_ratio_pct": 0.0 if historical else stock.get("debt_ratio_pct", profile.get("debt_ratio_pct")),
        "consecutive_operating_loss_years": 0 if historical else stock.get("consecutive_operating_loss_years", profile.get("consecutive_operating_loss_years", 0)),
        "capital_impaired": False if historical else bool(stock.get("capital_impaired", profile.get("capital_impaired", False))),
        "overhang_safe": True if historical else bool(stock.get("overhang_safe", True)),
        "fundamentals": dict(fundamentals),
        "earnings_turnaround": False if historical else bool(stock.get("earnings_turnaround", profile.get("earnings_turnaround", False))),
        "sector_context": dict(stock.get("sector_context", {})) if isinstance(stock.get("sector_context"), Mapping) else {},
        "price_series": price_series,
        "naver_url": str(stock.get("naver_url") or f"https://stock.naver.com/domestic/stock/{normalize_ticker_code(stock.get('ticker') or master.get('ticker'))}/price"),
        "_bars": bars,
        "_flow_map": flow_map,
        "_entry": entry,
    }
    state["flow_20d"]["divergence_detected"] = flow_price_divergence_detected(state)
    return state


def _find_low_index(bars: Sequence[Mapping[str, Any]]) -> int:
    start = max(0, len(bars) - 252)
    return min(range(start, len(bars)), key=lambda index: _num(bars[index].get("low"), _num(bars[index].get("close"))))


def _case_metrics(state: Mapping[str, Any], t0_index: int, index_histories: Mapping[str, Mapping[date, float]]) -> dict[str, float | None]:
    bars = state["_bars"]
    flows = state["_flow_map"]
    pre = list(bars[max(0, t0_index - 20):t0_index])
    pre60 = list(bars[max(0, t0_index - 60):t0_index])
    launch = list(bars[t0_index:min(len(bars), t0_index + 21)])
    pre10_volume = sum(float(row["volume"]) for row in pre[-10:]) / len(pre[-10:]) if pre else 0.0
    pre60_volume = sum(float(row["volume"]) for row in pre60) / len(pre60) if pre60 else 0.0
    pre_range = [
        (float(row["high"]) - float(row["low"])) / float(row["close"]) * 100
        for row in pre if float(row["close"]) > 0
    ]
    t0_day = bars[t0_index]["date"]
    stock, _, _, naver_row = _entry_parts(state["_entry"])
    cap_stock = {**stock, "current_price": state["current_price"]}
    t0_cap = _market_cap_eok(bars[:t0_index + 1], cap_stock, naver_row)
    pre_flow_rows = [flows.get(row["date"], {}) for row in pre[-20:]]
    launch_flow_rows = [flows.get(row["date"], {}) for row in launch]
    pre_flow = sum(_num(row.get("foreign")) + _num(row.get("institutional")) for row in pre_flow_rows)
    launch_flow = sum(_num(row.get("foreign")) + _num(row.get("institutional")) for row in launch_flow_rows)
    days_to_ma20: int | None = None
    for offset in range(min(21, len(bars) - t0_index)):
        end = t0_index + offset
        if end + 1 >= 20:
            ma20 = sum(float(row["close"]) for row in bars[end - 19:end + 1]) / 20
            if float(bars[end]["close"]) >= ma20:
                days_to_ma20 = offset
                break
    breakout_count = 0
    for end in range(t0_index, min(len(bars), t0_index + 21)):
        previous = bars[max(0, end - 20):end]
        average_volume = sum(float(row["volume"]) for row in previous) / len(previous) if previous else 0.0
        ratio = float(bars[end]["volume"]) / average_volume if average_volume > 0 else 0.0
        if float(bars[end]["open"]) > 0 and float(bars[end]["close"]) >= float(bars[end]["open"]) * 1.03 and ratio >= 2.0:
            breakout_count += 1
    launch_market = str(state.get("market", "KOSPI"))
    benchmark = index_histories.get(launch_market) or index_histories.get("KOSPI") or {}
    rs20: float | None = None
    if len(launch) >= 21:
        market_return = _market_return(benchmark, launch[0]["date"], launch[20]["date"])
        start_price = float(launch[0]["close"])
        if market_return is not None and start_price > 0:
            rs20 = (float(launch[20]["close"]) / start_price - 1) * 100 - market_return
    return {
        "pre20_vol_dryup_ratio": pre10_volume / pre60_volume if pre60_volume > 0 else None,
        "pre20_avg_range_pct": sum(pre_range) / len(pre_range) if pre_range else None,
        "pre20_smart_flow_mcap_pct": pre_flow / t0_cap * 100 if t0_cap > 0 else None,
        "launch_days_to_ma20": float(days_to_ma20) if days_to_ma20 is not None else None,
        "launch_vol_breakout_rate_pct": breakout_count / len(launch) * 100 if launch else None,
        "launch_smart_flow_mcap_pct": launch_flow / t0_cap * 100 if t0_cap > 0 else None,
        "launch_twin_buy_days": float(sum(
            _num(row.get("foreign")) > 0 and _num(row.get("institutional")) > 0
            for row in launch_flow_rows
        )),
        "launch_rs_20d_pct": rs20,
    }


def _case_record(state: Mapping[str, Any], as_of_index: int, index_histories: Mapping[str, Mapping[date, float]]) -> dict[str, Any] | None:
    bars = state["_bars"]
    if as_of_index < 0 or as_of_index >= len(bars):
        return None
    t0_index = _find_low_index(bars)
    if t0_index + 20 >= len(bars):
        return None
    t0_price = int(round(float(bars[t0_index]["low"])))
    if t0_price <= 0:
        return None
    current_close = _num(bars[as_of_index].get("close"))
    current_price = int(round(current_close))
    if current_close <= 0 or current_price <= 0:
        return None
    peak_end = min(as_of_index + 1, t0_index + 253)
    post_t0 = bars[t0_index + 1:peak_end]
    peak_gain = (
        (max(_num(row.get("high")) for row in post_t0) / t0_price - 1) * 100
        if len(post_t0) >= 20 else 0.0
    )
    future60 = t0_index + 60
    return60 = None
    if future60 < len(bars):
        return60 = (float(bars[future60]["close"]) / t0_price - 1) * 100
    metrics = _case_metrics(state, t0_index, index_histories)
    t0_bar = bars[t0_index]
    launch_signals: list[str] = []
    if metrics["pre20_vol_dryup_ratio"] is not None:
        launch_signals.append(f"거래량 응축 {metrics['pre20_vol_dryup_ratio']:.2f}x")
    if metrics["launch_days_to_ma20"] is not None:
        launch_signals.append(f"{int(metrics['launch_days_to_ma20'])}일차 20선 회복")
    if metrics["launch_vol_breakout_rate_pct"] and metrics["launch_vol_breakout_rate_pct"] > 0:
        launch_signals.append("2배↑ 기준봉")
    if metrics["launch_smart_flow_mcap_pct"] is not None and metrics["launch_smart_flow_mcap_pct"] > 0:
        launch_signals.append(f"외인·기관 +{metrics['launch_smart_flow_mcap_pct']:.2f}%")
    if metrics["launch_twin_buy_days"]:
        launch_signals.append(f"쌍끌이 {int(metrics['launch_twin_buy_days'])}일")
    return {
        "ticker": state["ticker"],
        "name": state["name"],
        "market": state["market"],
        "sector": state["sector"],
        "t0_date": t0_bar["date"],
        "t0_price": t0_price,
        "current_price": current_price,
        "gain_from_t0_pct": (current_price / t0_price - 1) * 100,
        "peak_gain_from_t0_pct": peak_gain,
        "return_60d_from_t0_pct": return60,
        "days_to_ma20": int(metrics["launch_days_to_ma20"]) if metrics["launch_days_to_ma20"] is not None else None,
        "launch_smart_flow_mcap_pct": metrics["launch_smart_flow_mcap_pct"] or 0.0,
        "launch_signals": launch_signals,
        "naver_url": state["naver_url"],
        "metrics": metrics,
        "dist_from_52w_high_pct": state["dist_from_52w_high_pct"],
        "dist_from_52w_low_pct": state["dist_from_52w_low_pct"],
    }


def _groups_as_of(
    entries: Sequence[Mapping[str, Any]], anchor_day: date | None,
    index_histories: Mapping[str, Mapping[date, float]], config: RadarConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    winners: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    for entry in entries:
        bars = _daily(entry)
        if not bars:
            continue
        end_index = len(bars) - 1 if anchor_day is None else max(
            (idx for idx, bar in enumerate(bars) if bar["date"] <= anchor_day), default=-1
        )
        if end_index < 60:
            continue
        indexes_asof = {
            market: {day: close for day, close in rows.items() if day <= bars[end_index]["date"]}
            for market, rows in index_histories.items()
        }
        state = _state_at(entry, end_index, indexes_asof)
        if state is None or not evaluate_stage1(state, config).passed:
            continue
        case = _case_record(state, end_index, indexes_asof)
        if case is None:
            continue
        peak_gain = _num(case.get("peak_gain_from_t0_pct"))
        if peak_gain >= 50.0:
            winners.append(case)
        elif (
            case["return_60d_from_t0_pct"] is not None
            and case["return_60d_from_t0_pct"] < 10.0
        ) or (
            case["return_60d_from_t0_pct"] is None
            and _num(case.get("gain_from_t0_pct")) < 10.0
            and peak_gain < 20.0
        ):
            controls.append(case)
    return winners, controls


def build_t0_phase_metrics(
    winners: Sequence[Mapping[str, Any]], controls: Sequence[Mapping[str, Any]],
) -> list[T0PhaseMetric]:
    """Summarize the eight T0 pre/launch variables by group medians."""
    metrics: list[T0PhaseMetric] = []
    for metric_id, phase, label, unit in PHASE_METRICS:
        winner_values = [
            _num(case.get("metrics", {}).get(metric_id))
            for case in winners
            if isinstance(case.get("metrics"), Mapping) and case["metrics"].get(metric_id) is not None
        ]
        control_values = [
            _num(case.get("metrics", {}).get(metric_id))
            for case in controls
            if isinstance(case.get("metrics"), Mapping) and case["metrics"].get(metric_id) is not None
        ]
        winner_median = round(float(median(winner_values)), 3) if winner_values else 0.0
        control_median = round(float(median(control_values)), 3) if control_values else 0.0
        diff = round(winner_median - control_median, 3)
        direction = "higher" if diff > 0 else "lower" if diff < 0 else "neutral"
        if direction == "higher":
            insight = f"신고가 성공군 중앙값이 대조군보다 {abs(diff):.3f}{unit} 높았습니다."
        elif direction == "lower":
            insight = f"신고가 성공군 중앙값이 대조군보다 {abs(diff):.3f}{unit} 낮았습니다."
        else:
            insight = "성공군과 대조군의 중앙값 차이가 거의 없습니다."
        metrics.append(T0PhaseMetric(
            id=metric_id, phase=phase, label=label, unit=unit,
            winner_median=winner_median,
            control_median=control_median,
            diff=diff, direction=direction, insight=insight,
        ))
    return metrics


def _winner_range_median(metrics: Sequence[T0PhaseMetric]) -> float | None:
    for metric in metrics:
        if metric.id == "pre20_avg_range_pct":
            return metric.winner_median if metric.winner_median > 0 else None
    return None


def _score_details(
    stock: Mapping[str, Any], winner_range_median: float | None,
    *, flow_available: bool = True,
) -> tuple[float, list[str]]:
    low_distance = _num(stock.get("dist_from_52w_low_pct"))
    if 2 <= low_distance <= 15:
        low_score = 12.0
    elif 15 < low_distance <= 35:
        low_score = 12.0 * (35 - low_distance) / 20
    else:
        low_score = 0.0
    dryup_value = stock.get("vol_dryup_10_60_ratio")
    dryup = _num(dryup_value, 9.0) if dryup_value is not None else 9.0
    dryup_score = 10.0 if dryup <= 0.85 else max(0.0, 10.0 * (1.2 - dryup) / 0.35)
    avg_range = _num(stock.get("avg_range_20d_pct"))
    if avg_range <= 0:
        range_score = 0.0
    elif avg_range <= 3.5:
        range_score = 8.0
    else:
        range_score = max(0.0, 8.0 * (1 - (avg_range - 3.5) / 6.5))
    compression = low_score + dryup_score + range_score

    ma20 = _num(stock.get("ma20"))
    close = _num(stock.get("current_price"))
    above20 = ma20 > 0 and close >= ma20
    positive_slope = bool(stock.get("ma20_slope_positive"))
    ma_score = 12.0 if above20 and positive_slope else 6.0 if above20 or positive_slope else 0.0
    recent_bars = stock.get("recent_bars", [])
    volume_breakout = bool(stock.get("volume_breakout"))
    if isinstance(recent_bars, Sequence) and not isinstance(recent_bars, (str, bytes)):
        for row in recent_bars:
            if not isinstance(row, Mapping):
                continue
            opening = _num(row.get("open"))
            closing = _num(row.get("close"))
            ratio = _num(row.get("volume_ratio_20d", row.get("volume_ratio")))
            volume_breakout = volume_breakout or (opening > 0 and closing >= opening * 1.03 and ratio >= 1.8)
    rs = stock.get("relative_strength_20d_pct")
    rs_score = 8.0 if rs is not None and _num(rs) >= 0 else 0.0
    launch = ma_score + (10.0 if volume_breakout else 0.0) + rs_score

    flow = stock.get("flow_20d")
    flow = flow if isinstance(flow, Mapping) else {}
    smart_pct = _num(flow.get("smart_money_mcap_pct", stock.get("flow_20d_mcap_pct")))
    smart5 = _num(stock.get("smart_money_5d_eok"))
    foreign = _num(flow.get("foreign_eok"))
    inst = _num(flow.get("inst_eok"))
    net20 = foreign + inst
    flow_strength = min(13.0, max(0.0, smart_pct * 13.0))
    twin_days = _num(flow.get("twin_buy_days"))
    five_day_acceleration = smart5 > 0 and (net20 <= 0 or smart5 >= net20 * 0.35)
    twin_accel_score = min(4.0, twin_days) + (3.0 if five_day_acceleration else 0.0)
    divergence = bool(flow.get("divergence_detected", stock.get("flow_divergence", False)))
    flow_score = flow_strength + twin_accel_score + (5.0 if divergence else 0.0)
    flow_score = min(25.0, flow_score)

    fundamentals = stock.get("fundamentals")
    fundamentals = fundamentals if isinstance(fundamentals, Mapping) else {}
    earnings = _num(fundamentals.get("op_margin_pct")) > 0 or bool(stock.get("earnings_turnaround"))
    sector_context = stock.get("sector_context")
    sector_context = sector_context if isinstance(sector_context, Mapping) else {}
    leader_high = _num(sector_context.get("leader_dist_52w_high_pct"), -100.0) >= -15.0
    catchup_gap = _num(sector_context.get("catchup_gap_pct"))
    catalyst = (8.0 if earnings else 0.0) + (7.0 if leader_high and catchup_gap > 0 else 0.0)
    raw_score = compression + launch + (flow_score if flow_available else 0.0) + catalyst
    max_available = 100.0 if flow_available else 75.0
    drawdown_penalty = 5.0 if _num(stock.get("dist_from_52w_high_pct")) < -55.0 else 0.0
    score = round(min(100.0, max(0.0, raw_score / max_available * 100 - drawdown_penalty)), 1)
    signals: list[str] = []
    if dryup <= 0.85:
        signals.append(f"거래량 응축 {dryup:.2f}x")
    if above20:
        signals.append("20일선 회복")
    if positive_slope:
        signals.append("20일선 기울기 양전환")
    if volume_breakout:
        signals.append("1.8배↑ 양봉 기준봉")
    if rs_score:
        signals.append(f"20D 상대강도 {float(rs):+.1f}%p")
    if smart_pct > 0:
        signals.append(f"외인·기관 시총비 +{smart_pct:.2f}%")
    if twin_days > 0:
        signals.append(f"외인·기관 쌍끌이 {int(twin_days)}일")
    if divergence:
        signals.append("주가-수급 다이버전스")
    if earnings:
        signals.append("영업이익 흑자·턴어라운드")
    if leader_high and catchup_gap > 0:
        signals.append("업종 대장주 신고가 선행")
    if drawdown_penalty:
        signals.append("52주 고점 대비 -55% 초과 낙폭 감점")
    return score, signals


def score_t0_launch_match(
    stock: Mapping[str, Any], winner_range_median: float | None = None,
    *, flow_available: bool | None = None,
) -> float:
    """Return the shared 0..100 T0-pattern score for a historical/current row."""
    if flow_available is None:
        flow = stock.get("flow_20d")
        has_flow_fields = isinstance(flow, Mapping) and any(
            key in flow for key in (
                "foreign_eok", "foreign", "inst_eok", "institutional",
                "smart_money_mcap_pct", "twin_buy_days",
            )
        )
        flow_available = bool(stock.get("flow_available", has_flow_fields))
    return _score_details(stock, winner_range_median, flow_available=flow_available)[0]


def _entry_states(
    entries: Sequence[Mapping[str, Any]], index_histories: Mapping[str, Mapping[date, float]],
    anchor_day: date | None = None,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for entry in entries:
        bars = _daily(entry)
        end_index = len(bars) - 1 if anchor_day is None else max(
            (idx for idx, row in enumerate(bars) if row["date"] <= anchor_day), default=-1
        )
        if end_index < 9:
            continue
        state = _state_at(entry, end_index, index_histories)
        if state is not None:
            result.append(state)
    return result


def _assign_sector_leaders(states: Sequence[dict[str, Any]]) -> None:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for state in states:
        groups[state["sector"]].append(state)
    for members in groups.values():
        sorted_by_cap = sorted(members, key=lambda row: row["market_cap_eok"], reverse=True)
        top_count = max(1, math.ceil(len(sorted_by_cap) * 0.30))
        cap_pool = sorted_by_cap[:top_count]
        cap_pool.extend(row for row in sorted_by_cap if row["market_cap_eok"] >= 5000 and row not in cap_pool)
        high_pool = [row for row in cap_pool if row["dist_from_52w_high_pct"] >= -15.0]
        leader = max(high_pool or sorted_by_cap, key=lambda row: row["market_cap_eok"])
        for state in members:
            gap = max(0.0, state["dist_from_52w_high_pct"] - leader["dist_from_52w_high_pct"])
            state["sector_context"] = {
                "leader_name": leader["name"],
                "leader_dist_52w_high_pct": leader["dist_from_52w_high_pct"],
                "catchup_gap_pct": gap,
            }


def _is_t0_low_zone(state: Mapping[str, Any], config: RadarConfig) -> bool:
    return (
        2.0 <= _num(state.get("dist_from_52w_low_pct")) <= 35.0
        and _num(state.get("dist_from_52w_high_pct")) <= -25.0
    )


def _passes_flow(state: Mapping[str, Any], *, allow_negative_flow: bool) -> bool:
    if allow_negative_flow or not state.get("flow_available"):
        return True
    flow = state.get("flow_20d", {})
    flow20 = _num(flow.get("foreign_eok")) + _num(flow.get("inst_eok")) if isinstance(flow, Mapping) else 0.0
    return flow20 > 0 or _num(state.get("smart_money_5d_eok")) > 0


def _grade(score: float) -> str:
    return "S" if score >= 80 else "A" if score >= 68 else "B"


def _similar_winners(state: Mapping[str, Any], winners: Sequence[Mapping[str, Any]]) -> list[str]:
    dryup = state.get("vol_dryup_10_60_ratio")
    sector = str(state.get("sector") or "")
    ordered = sorted(
        winners,
        key=lambda case: (
            0 if str(case.get("sector") or "") == sector else 1,
            abs(_num(case.get("metrics", {}).get("pre20_vol_dryup_ratio")) - _num(dryup, 0.85)),
            -_num(case.get("gain_from_t0_pct")),
        ),
    )
    return [
        f"{case['name']} (+{case['gain_from_t0_pct']:.0f}%)"
        for case in ordered[:3]
    ]


def _candidate_payload(
    state: Mapping[str, Any], score: float, signals: Sequence[str], winners: Sequence[Mapping[str, Any]], rank: int,
) -> dict[str, Any]:
    rebound_signals = state.get("rebound_signals")
    rebound_confirmed = bool(rebound_signals) if isinstance(rebound_signals, Sequence) else False
    return {
        "rank": rank,
        "ticker": state["ticker"],
        "name": state["name"],
        "market": state["market"],
        "sector": state["sector"],
        "current_price": state["current_price"],
        "change_1d_pct": state["change_1d_pct"],
        "market_cap_eok": state["market_cap_eok"],
        "dist_from_52w_low_pct": state["dist_from_52w_low_pct"],
        "dist_from_52w_high_pct": state["dist_from_52w_high_pct"],
        "t0_match_score": score,
        "grade": _grade(score),
        "rebound_confirmed": rebound_confirmed,
        "matched_signals": list(signals),
        "similar_winners": _similar_winners(state, winners),
        "flow_20d_mcap_pct": _num(state.get("flow_20d", {}).get("smart_money_mcap_pct"))
        if isinstance(state.get("flow_20d"), Mapping) else 0.0,
        "vol_dryup_10_60_ratio": state.get("vol_dryup_10_60_ratio"),
        "relative_strength_20d_pct": state.get("relative_strength_20d_pct"),
        "price_series": state.get("price_series", []),
        "evidence_reasons": [
            f"T0 이륙 패턴과 {score:.1f}점 일치합니다.",
            "일봉·수급은 평가 기준일까지의 데이터만 사용했습니다.",
        ],
        "naver_url": state["naver_url"],
    }


def _apply_sector_cap(rows: Sequence[dict[str, Any]], max_per_sector: int, limit: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    counts: dict[str, int] = defaultdict(int)
    for row in sorted(rows, key=lambda item: item["score"], reverse=True):
        sector = str(row.get("sector") or "업종 미분류").strip() or "업종 미분류"
        if max_per_sector > 0 and counts[sector] >= max_per_sector:
            continue
        selected.append(row)
        counts[sector] += 1
        if len(selected) >= limit:
            break
    return selected


def run_t0_walk_forward_backtest(
    entries: Sequence[Mapping[str, Any]],
    index_histories: Mapping[str, Mapping[date, float]],
    *,
    config: RadarConfig = DEFAULT_CONFIG,
    offsets: Sequence[int] = T0_TRADING_DAY_OFFSETS,
    allow_negative_flow: bool = False,
    max_per_sector: int = 2,
) -> T0BacktestReport:
    """Backtest five historical anchors, using no price/flow rows after each."""
    if max_per_sector < 0 or any(offset <= 0 for offset in offsets):
        raise ValueError("offsets must be positive and max_per_sector non-negative")
    calendar = sorted(index_histories.get("KOSPI", {}))
    if not calendar:
        calendar = sorted({row["date"] for entry in entries for row in _daily(entry)})
    periods: list[T0BacktestPeriod] = []
    all_returns20: list[float] = []
    all_returns60: list[float] = []
    period_benchmarks: list[float] = []
    for offset in offsets:
        anchor_index = len(calendar) - int(offset) - 1
        if anchor_index < 0 or anchor_index + 60 >= len(calendar):
            continue
        anchor_day = calendar[anchor_index]
        indexes_asof = {
            market: {day: close for day, close in values.items() if day <= anchor_day}
            for market, values in index_histories.items()
        }
        winners, controls = _groups_as_of(entries, anchor_day, indexes_asof, config)
        phase_metrics = build_t0_phase_metrics(winners, controls)
        winner_range = _winner_range_median(phase_metrics)
        states = _entry_states(entries, indexes_asof, anchor_day)
        _assign_sector_leaders(states)
        candidates: list[dict[str, Any]] = []
        state_by_ticker: dict[str, dict[str, Any]] = {}
        for state in states:
            if not evaluate_stage1(state, config).passed or not _is_t0_low_zone(state, config):
                continue
            state_by_ticker[str(state["ticker"])] = state
            if not _passes_flow(state, allow_negative_flow=allow_negative_flow):
                continue
            score, signals = _score_details(state, winner_range, flow_available=bool(state.get("flow_available")))
            if score >= 55.0:
                candidates.append({**state, "score": score, "signals": signals})
        selected = _apply_sector_cap(candidates, max_per_sector, 10)
        picks: list[dict[str, Any]] = []
        for candidate in selected:
            entry = candidate["_entry"]
            bars = _daily(entry)
            entry_anchor = max(
                (idx for idx, row in enumerate(bars) if row["date"] <= anchor_day), default=-1
            )
            if entry_anchor < 0 or entry_anchor + 60 >= len(bars):
                continue
            start_close = float(bars[entry_anchor]["close"])
            if start_close <= 0:
                continue
            return20 = (float(bars[entry_anchor + 20]["close"]) / start_close - 1) * 100
            return60 = (float(bars[entry_anchor + 60]["close"]) / start_close - 1) * 100
            picks.append({
                "ticker": candidate["ticker"], "name": candidate["name"],
                "return_20d_pct": return20, "return_60d_pct": return60,
            })
        benchmark = index_histories.get("KOSPI", {})
        benchmark_return = _market_return(benchmark, calendar[anchor_index], calendar[anchor_index + 60]) or 0.0
        returns20 = [pick["return_20d_pct"] for pick in picks]
        returns60 = [pick["return_60d_pct"] for pick in picks]
        if returns20:
            all_returns20.extend(returns20)
            all_returns60.extend(returns60)
            period_benchmarks.append(benchmark_return)
        avg20 = sum(returns20) / len(returns20) if returns20 else 0.0
        avg60 = sum(returns60) / len(returns60) if returns60 else 0.0
        avg20_rounded = round(avg20, 2)
        avg60_rounded = round(avg60, 2)
        benchmark_rounded = round(benchmark_return, 2) if picks else 0.0
        best = max(picks, key=lambda pick: pick["return_60d_pct"], default=None)
        periods.append(T0BacktestPeriod(
            anchor_date=anchor_day,
            pick_count=len(picks),
            hit_rate_20d_pct=(sum(value > 0 for value in returns20) / len(returns20) * 100) if returns20 else 0.0,
            hit_rate_60d_pct=(sum(value > 0 for value in returns60) / len(returns60) * 100) if returns60 else 0.0,
            avg_return_20d_pct=avg20_rounded,
            avg_return_60d_pct=avg60_rounded,
            kospi_return_60d_pct=benchmark_rounded,
            alpha_60d_pct=round(avg60_rounded - benchmark_rounded, 2),
            best_pick_name=best["name"] if best else None,
            best_pick_return_60d_pct=round(best["return_60d_pct"], 2) if best else None,
        ))
    periods.sort(key=lambda period: period.anchor_date)
    total_picks = len(all_returns20)
    avg20_all = sum(all_returns20) / total_picks if total_picks else 0.0
    avg60_all = sum(all_returns60) / total_picks if total_picks else 0.0
    benchmark_all = sum(period_benchmarks) / len(period_benchmarks) if period_benchmarks else 0.0
    avg20_all_rounded = round(avg20_all, 2)
    avg60_all_rounded = round(avg60_all, 2)
    benchmark_all_rounded = round(benchmark_all, 2)
    equity = peak = 1.0
    max_drawdown = 0.0
    for period in periods:
        if period.pick_count <= 0:
            continue
        equity *= max(0.0, 1 + period.avg_return_60d_pct / 100)
        peak = max(peak, equity)
        max_drawdown = min(max_drawdown, (equity / peak - 1) * 100)
    return T0BacktestReport(
        lookback_label=T0_BACKTEST_LABEL,
        total_periods=len(periods),
        total_picks=total_picks,
        hit_rate_20d_pct=(sum(value > 0 for value in all_returns20) / total_picks * 100) if total_picks else 0.0,
        hit_rate_60d_pct=(sum(value > 0 for value in all_returns60) / total_picks * 100) if total_picks else 0.0,
        avg_return_20d_pct=avg20_all_rounded,
        avg_return_60d_pct=avg60_all_rounded,
        kospi_benchmark_60d_pct=benchmark_all_rounded,
        alpha_60d_pct=round(avg60_all_rounded - benchmark_all_rounded, 2),
        max_drawdown_pct=round(max_drawdown, 2),
        periods=periods,
    )


def build_t0_pattern_snapshot(
    bundle: Mapping[str, Any], *, config: RadarConfig | None = None,
    allow_negative_flow: bool = False, max_per_sector: int = 2,
) -> T0PatternSnapshot:
    """Build a T0 analysis and today low-match snapshot from collected rows."""
    if max_per_sector < 0:
        raise ValueError("max_per_sector must be zero or a positive integer")
    active_config = config or DEFAULT_CONFIG
    raw_entries = bundle.get("t0_entries", bundle.get("entries", []))
    if not isinstance(raw_entries, Sequence) or isinstance(raw_entries, (str, bytes)):
        raw_entries = []
    entries = [row for row in raw_entries if isinstance(row, Mapping)]
    index_histories = _index_maps(bundle.get("t0_index_histories", bundle.get("index_histories", {})))
    market_date = _day(bundle.get("market_date")) or date.today()

    winners, controls = _groups_as_of(entries, market_date, index_histories, active_config)
    phase_metrics = build_t0_phase_metrics(winners, controls)
    winner_range = _winner_range_median(phase_metrics)
    winner_cases = [
        T0WinnerCase.model_validate({
            key: value for key, value in case.items()
            if key in T0WinnerCase.model_fields
        })
        for case in sorted(winners, key=lambda row: _num(row.get("gain_from_t0_pct")), reverse=True)[:10]
    ]
    backtest = run_t0_walk_forward_backtest(
        entries,
        index_histories,
        config=active_config,
        allow_negative_flow=allow_negative_flow,
        max_per_sector=max_per_sector,
    )
    states = _entry_states(entries, index_histories, market_date)
    _assign_sector_leaders(states)
    low_zone_scanned = 0
    matched: list[dict[str, Any]] = []
    for state in states:
        if not evaluate_stage1(state, active_config).passed or not _is_t0_low_zone(state, active_config):
            continue
        low_zone_scanned += 1
        if not _passes_flow(state, allow_negative_flow=allow_negative_flow):
            continue
        score, signals = _score_details(state, winner_range, flow_available=bool(state.get("flow_available")))
        if score >= 55.0:
            matched.append({**state, "score": score, "signals": signals})
    selected = _apply_sector_cap(matched, max_per_sector, 20)
    candidate_rows = [
        _candidate_payload(state, state["score"], state["signals"], winners, rank)
        for rank, state in enumerate(selected, start=1)
    ]
    return T0PatternSnapshot.model_validate({
        "schema_version": "1.0.0",
        "meta": {
            "generated_at": datetime.now().astimezone(),
            "market_date": market_date,
            "data_mode": bundle.get("data_mode", "live"),
            "market_regime": bundle.get("market_regime"),
            "winner_count": len(winners),
            "control_count": len(controls),
            "low_zone_scanned_count": low_zone_scanned,
            "matched_candidate_count": len(candidate_rows),
            "data_sources": list(bundle.get("data_sources", [])),
        },
        "phase_metrics": [metric.model_dump() for metric in phase_metrics],
        "winner_cases": [case.model_dump() for case in winner_cases],
        "backtest": backtest.model_dump(),
        "matched_low_candidates": candidate_rows,
    })
