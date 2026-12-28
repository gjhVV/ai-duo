"""Peak distribution analysis, exit strategy simulations, and live risk radar."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime
import math
from statistics import median
from typing import Any, Literal

from ..config import DEFAULT_CONFIG, RadarConfig
from ..models import normalize_ticker_code
from ..peak_models import (
    ExitStrategyBacktestRow,
    PeakCaseStudy,
    PeakExitSnapshot,
    PeakPhaseMetric,
    PeakRadarItem,
    SellStage,
)
from ..screener.stage1_filter import evaluate_stage1


PEAK_METRICS = (
    ("peak_ma20_gap_pct", "pre_peak", "고점 당일 20일선 과열 이격", "%"),
    ("peak_vol_ratio_20d", "pre_peak", "고점 부근 최대 거래량 배수", "배"),
    ("peak_upper_wick_rate_pct", "pre_peak", "고점 부근 긴 윗꼬리·장대음봉 출현율", "%"),
    ("pre_peak_smart_flow_mcap_pct", "pre_peak", "고점 직전 10D 외인·기관 수급", "%"),
    ("post_peak_days_to_ma20_break", "post_peak", "고점 후 20일선 첫 이탈 소요일", "일"),
    ("post_peak_flow_reversal_rate_pct", "post_peak", "고점 후 10D 외인·기관 매도 전환율", "%"),
    ("post_peak_drawdown_20d_pct", "post_peak", "고점 후 20거래일 낙폭", "%"),
    ("post_peak_drawdown_60d_pct", "post_peak", "고점 후 60거래일 낙폭", "%"),
)

STRATEGIES: tuple[tuple[str, str], ...] = (
    ("artistic_split_exit", "🎨 예술적 3단 분할 매도 (과열+분배+ATR)"),
    ("atr_trailing_exit", "ATR 동적 트레일링 (2.5×ATR + 본전잠금)"),
    ("ma20_break_exit", "20일선 추세 이탈 청산 (-2% / 2일)"),
    ("fixed_tp_sl", "고정 익절/손절 (+20% / -8%)"),
    ("buy_and_hold_60d", "단순 60일 보유 (기준선)"),
)
ROUND_TRIP_COST_PCT = 0.35
MAX_HOLD_DAYS = 120


def _num(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _as_day(value: Any) -> date | None:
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
    for value in raw:
        if not isinstance(value, Mapping):
            continue
        day = _as_day(value.get("date"))
        close = _num(value.get("close"))
        if day is None or close <= 0:
            continue
        opening = _num(value.get("open"), close)
        high = _num(value.get("high"), close)
        low = _num(value.get("low"), close)
        if opening <= 0:
            opening = close
        if high <= 0:
            high = close
        if low <= 0:
            low = close
        high = max(high, opening, close)
        low = min(low, opening, close)
        rows.append({
            "date": day,
            "open": opening,
            "high": high,
            "low": low,
            "close": close,
            "volume": max(0.0, _num(value.get("volume"))),
            "market_cap": max(0.0, _num(value.get("market_cap"))),
        })
    rows.sort(key=lambda row: row["date"])
    return rows


def _flow_map(entry: Mapping[str, Any]) -> dict[date, dict[str, float]]:
    raw = entry.get("flows", {})
    result: dict[date, dict[str, float]] = {}
    pairs = raw.items() if isinstance(raw, Mapping) else (
        ((item.get("date"), item) for item in raw if isinstance(item, Mapping))
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) else ()
    )
    for raw_day, values in pairs:
        day = _as_day(raw_day)
        if day is None or not isinstance(values, Mapping):
            continue
        result[day] = {
            "foreign": _num(values.get("foreign", values.get("foreign_eok"))),
            "institutional": _num(values.get("institutional", values.get("inst_eok"))),
        }
    return result


def _parts(entry: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]:
    stock = entry.get("stock")
    stock = stock if isinstance(stock, Mapping) else entry
    master = entry.get("master")
    master = master if isinstance(master, Mapping) else stock
    profile = entry.get("profile")
    profile = profile if isinstance(profile, Mapping) else {}
    naver = entry.get("naver_row")
    naver = naver if isinstance(naver, Mapping) else {}
    return stock, master, profile, naver


def _to_eok(value: float) -> float:
    return value / 100_000_000 if value >= 100_000_000 else value


def _market_cap_eok(bars: Sequence[Mapping[str, Any]], stock: Mapping[str, Any], naver: Mapping[str, Any]) -> float:
    for row in reversed(bars):
        raw = _num(row.get("market_cap"))
        if raw > 0:
            return _to_eok(raw)
    explicit = _num(naver.get("market_cap_eok"), _num(stock.get("market_cap_eok")))
    if explicit > 0:
        return explicit
    return _to_eok(_num(naver.get("market_cap")))


def _ma(bars: Sequence[Mapping[str, Any]], index: int, period: int = 20) -> float:
    if index + 1 < period:
        return 0.0
    return sum(_num(row.get("close")) for row in bars[index - period + 1:index + 1]) / period


def _volume_ratio(bars: Sequence[Mapping[str, Any]], index: int) -> float:
    prior = bars[max(0, index - 20):index]
    avg = sum(_num(row.get("volume")) for row in prior) / len(prior) if prior else 0.0
    return _num(bars[index].get("volume")) / avg if avg > 0 else 0.0


def _true_range(bars: Sequence[Mapping[str, Any]], index: int) -> float:
    row = bars[index]
    previous_close = _num(bars[index - 1].get("close")) if index > 0 else _num(row.get("close"))
    return max(
        _num(row.get("high")) - _num(row.get("low")),
        abs(_num(row.get("high")) - previous_close),
        abs(_num(row.get("low")) - previous_close),
    )


def _atr_pct(bars: Sequence[Mapping[str, Any]], index: int) -> float:
    start = max(0, index - 19)
    values = [_true_range(bars, position) for position in range(start, index + 1)]
    close = _num(bars[index].get("close"))
    return sum(values) / len(values) / close * 100 if values and close > 0 else 0.0


def _flow_net(flows: Mapping[date, Mapping[str, float]], bars: Sequence[Mapping[str, Any]], start: int, end: int) -> float:
    return sum(
        _num(flows.get(row["date"], {}).get("foreign"))
        + _num(flows.get(row["date"], {}).get("institutional"))
        for row in bars[max(0, start):min(len(bars), end)]
    )


def _mcap_at(bars: Sequence[Mapping[str, Any]], index: int, entry: Mapping[str, Any]) -> float:
    stock, _, _, naver = _parts(entry)
    return _market_cap_eok(bars[:index + 1], stock, naver)


def _stage1_passes(entry: Mapping[str, Any], config: RadarConfig) -> bool:
    stock, _, profile, naver = _parts(entry)
    gate = dict(stock)
    for key in (
        "normal_listing", "is_common_stock", "market_cap_eok", "avg_value_20d_eok",
        "debt_ratio_pct", "consecutive_operating_loss_years", "capital_impaired", "overhang_safe",
    ):
        if key not in gate and key in profile:
            gate[key] = profile[key]
    if "market_cap_eok" not in gate:
        gate["market_cap_eok"] = _market_cap_eok([], stock, naver)
    return evaluate_stage1(gate, config).passed


def _peak_indices(bars: Sequence[Mapping[str, Any]]) -> tuple[int, int] | None:
    if len(bars) < 120:
        return None
    start = max(0, len(bars) - 252)
    t0 = min(range(start, len(bars)), key=lambda idx: _num(bars[idx].get("low")))
    if t0 + 1 >= len(bars):
        return None
    peak = max(range(t0 + 1, len(bars)), key=lambda idx: _num(bars[idx].get("high")))
    return t0, peak


def _peak_stats(
    entry: Mapping[str, Any], *, require_post_window: bool = True,
) -> dict[str, Any] | None:
    bars = _daily(entry)
    indexes = _peak_indices(bars)
    if indexes is None:
        return None
    t0, peak = indexes
    low = _num(bars[t0].get("low"))
    peak_high = _num(bars[peak].get("high"))
    if low <= 0 or peak_high / low < 1.5:
        return None
    flows = _flow_map(entry)
    post60 = bars[peak + 1:min(len(bars), peak + 61)]
    if require_post_window and len(post60) < 20:
        return None
    min_post_low = min((_num(row.get("low")) for row in post60), default=peak_high)
    dd60_low = (min_post_low / peak_high - 1) * 100 if post60 else 0.0
    continued20 = bars[peak + 1:peak + 21]
    continued = (
        len(continued20) == 20
        and all(_num(row.get("close")) >= peak_high * 0.9 for row in continued20)
    )
    peaked = dd60_low <= -15.0
    return {
        "entry": entry,
        "bars": bars,
        "flows": flows,
        "t0_index": t0,
        "peak_index": peak,
        "peak_high": peak_high,
        "drawdown_low_60d_pct": dd60_low,
        "peaked": peaked,
        "continued": continued and not peaked,
    }


def _peak_case_metrics(sample: Mapping[str, Any]) -> dict[str, float | None]:
    bars: Sequence[Mapping[str, Any]] = sample["bars"]
    flows: Mapping[date, Mapping[str, float]] = sample["flows"]
    peak = int(sample["peak_index"])
    peak_close = _num(bars[peak].get("close"))
    peak_high = _num(sample["peak_high"])
    ma20 = _ma(bars, peak)
    gap = (peak_close / ma20 - 1) * 100 if ma20 > 0 else None
    volume_ratios = [_volume_ratio(bars, idx) for idx in range(max(0, peak - 3), peak + 1)]
    candle_indexes = range(max(0, peak - 3), min(len(bars), peak + 3))
    candle_count = 0
    signal_count = 0
    for idx in candle_indexes:
        row = bars[idx]
        opening = _num(row.get("open"))
        close = _num(row.get("close"))
        high = _num(row.get("high"))
        upper_wick = (high - max(opening, close)) / close * 100 if close > 0 else 0.0
        bearish_body = (opening - close) / opening * 100 if opening > 0 else 0.0
        candle_count += 1
        signal_count += upper_wick >= 3.0 or bearish_body >= 3.0
    flow_net = _flow_net(flows, bars, peak - 10, peak)
    mcap = _mcap_at(bars, peak, sample["entry"])
    flow_pct = flow_net / mcap * 100 if mcap > 0 else None
    days_to_break = None
    for idx in range(peak + 1, min(len(bars), peak + 61)):
        if _num(bars[idx].get("close")) < _ma(bars, idx):
            days_to_break = idx - peak
            break
    reversal_rows = bars[peak:min(len(bars), peak + 11)]
    reversal = (
        sum(_flow_net(flows, bars, idx, idx + 1) < 0 for idx in range(peak, peak + len(reversal_rows)))
        / len(reversal_rows) * 100 if reversal_rows else None
    )
    dd20 = (
        (_num(bars[peak + 20].get("close")) / peak_high - 1) * 100
        if peak + 20 < len(bars) and peak_high > 0 else None
    )
    dd60 = (
        (_num(bars[peak + 60].get("close")) / peak_high - 1) * 100
        if peak + 60 < len(bars) and peak_high > 0 else None
    )
    return {
        "peak_ma20_gap_pct": gap,
        "peak_vol_ratio_20d": max(volume_ratios) if volume_ratios else None,
        "peak_upper_wick_rate_pct": signal_count / candle_count * 100 if candle_count else None,
        "pre_peak_smart_flow_mcap_pct": flow_pct,
        "post_peak_days_to_ma20_break": float(days_to_break) if days_to_break is not None else None,
        "post_peak_flow_reversal_rate_pct": reversal,
        "post_peak_drawdown_20d_pct": dd20,
        "post_peak_drawdown_60d_pct": dd60,
    }


def _metric_rows(peaked: Sequence[Mapping[str, Any]], continued: Sequence[Mapping[str, Any]]) -> list[PeakPhaseMetric]:
    result: list[PeakPhaseMetric] = []
    for metric_id, phase, label, unit in PEAK_METRICS:
        values_by_group: list[list[float]] = []
        for group in (peaked, continued):
            values = []
            for sample in group:
                value = sample["metrics"].get(metric_id)
                if value is not None and math.isfinite(float(value)):
                    values.append(float(value))
            values_by_group.append(values)
        peaked_median = round(float(median(values_by_group[0])), 3) if values_by_group[0] else 0.0
        continued_median = round(float(median(values_by_group[1])), 3) if values_by_group[1] else 0.0
        diff = round(peaked_median - continued_median, 3)
        direction: Literal["higher", "lower", "neutral"] = (
            "higher" if diff > 0 else "lower" if diff < 0 else "neutral"
        )
        if direction == "neutral":
            insight = f"{label}의 두 그룹 중앙값 차이는 거의 없습니다."
        else:
            side = "높았습니다" if direction == "higher" else "낮았습니다"
            insight = f"천장 하락군의 {label} 중앙값이 추세 유지군보다 {abs(diff):.2f}{unit} {side}."
        result.append(PeakPhaseMetric(
            id=metric_id, phase=phase, label=label, unit=unit,
            peaked_median=peaked_median,
            continued_median=continued_median,
            diff=diff, direction=direction, insight=insight,
        ))
    return result


def _entry_index(bars: Sequence[Mapping[str, Any]], t0: int, peak: int) -> int | None:
    for idx in range(t0 + 1, min(peak + 1, len(bars))):
        ma = _ma(bars, idx)
        if ma <= 0:
            continue
        prev_ma = _ma(bars, idx - 1)
        if (
            prev_ma > 0
            and _num(bars[idx - 1].get("close")) < prev_ma
            and _num(bars[idx].get("close")) >= ma
        ):
            return idx
    return None


def _distribution_signal(bars: Sequence[Mapping[str, Any]], idx: int) -> bool:
    row = bars[idx]
    opening = _num(row.get("open"))
    close = _num(row.get("close"))
    high = _num(row.get("high"))
    upper_wick = (high - max(opening, close)) / close * 100 if close > 0 else 0.0
    bearish_body = (opening - close) / opening * 100 if opening > 0 else 0.0
    ratio = _volume_ratio(bars, idx)
    candle = upper_wick >= 3.0 or bearish_body >= 3.0
    return candle and ratio >= 2.5


def _sell_at_stop(row: Mapping[str, Any], stop: float) -> float:
    opening = _num(row.get("open"), stop)
    return max(0.0, min(opening, stop))


def _simulate_trade(
    sample: Mapping[str, Any], strategy_id: str,
    *, fee_bps_round_trip: float = ROUND_TRIP_COST_PCT * 100,
    slippage_bps_per_side: float = 0.0,
) -> dict[str, float | int]:
    if (
        not math.isfinite(fee_bps_round_trip) or fee_bps_round_trip < 0
        or not math.isfinite(slippage_bps_per_side)
        or slippage_bps_per_side < 0 or slippage_bps_per_side >= 10_000
    ):
        raise ValueError("fees must be finite and non-negative; slippage must be below 10,000 bps per side")
    bars: Sequence[Mapping[str, Any]] = sample["bars"]
    flows: Mapping[date, Mapping[str, float]] = sample["flows"]
    entry_idx = int(sample["entry_index"])
    slippage_rate = slippage_bps_per_side / 10_000
    entry_price = _num(bars[entry_idx].get("close")) * (1 + slippage_rate)
    end_idx = min(len(bars) - 1, entry_idx + MAX_HOLD_DAYS)
    max_high = max(_num(bars[idx].get("high")) for idx in range(entry_idx, end_idx + 1))
    if strategy_id == "buy_and_hold_60d":
        exit_idx = min(len(bars) - 1, entry_idx + 60)
        exit_price = _num(bars[exit_idx].get("close"))
        final_exit_idx = exit_idx
    elif strategy_id == "artistic_split_exit":
        sold: list[tuple[float, float, int]] = []
        first_done = second_done = False
        peak_high = entry_price
        under_ma_days = 0
        for idx in range(entry_idx + 1, end_idx + 1):
            row = bars[idx]
            close = _num(row.get("close"))
            ma20 = _ma(bars, idx)
            current_return = (close / entry_price - 1) * 100
            high_return = (_num(row.get("high")) / entry_price - 1) * 100
            ma_gap = (close / ma20 - 1) * 100 if ma20 > 0 else 0.0
            if not first_done and (ma_gap >= 22.0 or high_return >= 18.0):
                first_price = entry_price * 1.18 if high_return >= 18.0 and ma_gap < 22.0 else close
                sold.append((0.30, first_price, idx))
                first_done = True
            last5_flow = _flow_net(flows, bars, idx - 4, idx + 1)
            distribution = _distribution_signal(bars, idx) or last5_flow < 0
            if not second_done and (
                high_return >= 35.0 or (current_return >= 10.0 and distribution)
            ):
                second_price = entry_price * 1.35 if high_return >= 35.0 and current_return < 35.0 else close
                sold.append((0.30, second_price, idx))
                second_done = True
            remaining_weight = max(0.0, 1.0 - sum(weight for weight, _, _ in sold))
            # Remaining 40%: hard stop, a locked +1% stop from +12%, ATR
            # trail after +8%, or a confirmed MA20 break. Use only the peak
            # and indicators already known before today's close for stops.
            prior_peak = peak_high
            peak_return = (prior_peak / entry_price - 1) * 100
            stop = entry_price * 0.92
            if peak_return >= 12.0:
                stop = max(stop, entry_price * 1.01)
            if peak_return >= 8.0:
                atr_pct = _atr_pct(bars, idx - 1)
                trail_pct = min(11.0, max(4.0, atr_pct * 2.5))
                stop = max(stop, prior_peak * (1 - trail_pct / 100))
            prev_ma = _ma(bars, idx - 1)
            under_ma_days = under_ma_days + 1 if ma20 > 0 and close < ma20 else 0
            ma_break = ma20 > 0 and (
                close <= ma20 * 0.98
                or (under_ma_days >= 2 and prev_ma > 0)
            )
            if remaining_weight > 0 and _num(row.get("low")) <= stop:
                sold.append((remaining_weight, _sell_at_stop(row, stop), idx))
                break
            if remaining_weight > 0 and ma_break:
                sold.append((remaining_weight, close, idx))
                break
            peak_high = max(peak_high, _num(row.get("high")))
        if sum(weight for weight, _, _ in sold) < 0.999:
            sold.append((1.0 - sum(weight for weight, _, _ in sold), _num(bars[end_idx].get("close")), end_idx))
        exit_price = sum(weight * price for weight, price, _ in sold)
        final_exit_idx = max(idx for _, _, idx in sold)
    else:
        peak_high = entry_price
        prev_under_ma = False
        exit_idx = end_idx
        exit_price = _num(bars[end_idx].get("close"))
        for idx in range(entry_idx + 1, end_idx + 1):
            row = bars[idx]
            close = _num(row.get("close"))
            ma20 = _ma(bars, idx)
            if strategy_id == "fixed_tp_sl":
                if _num(row.get("low")) <= entry_price * 0.92:
                    exit_idx = idx
                    exit_price = _sell_at_stop(row, entry_price * 0.92)
                    break
                if _num(row.get("high")) >= entry_price * 1.20:
                    exit_idx = idx
                    exit_price = entry_price * 1.20
                    break
            elif strategy_id == "ma20_break_exit":
                if _num(row.get("low")) <= entry_price * 0.92:
                    exit_idx = idx
                    exit_price = _sell_at_stop(row, entry_price * 0.92)
                    break
                under = ma20 > 0 and close < ma20
                if ma20 > 0 and (close <= ma20 * 0.98 or (under and prev_under_ma)):
                    exit_idx = idx
                    exit_price = close
                    break
                prev_under_ma = under
            elif strategy_id == "atr_trailing_exit":
                prior_peak = peak_high
                peak_return = (prior_peak / entry_price - 1) * 100
                stop = entry_price * 0.92
                if peak_return >= 12.0:
                    stop = max(stop, entry_price * 1.01)
                if peak_return >= 8.0:
                    trail = min(11.0, max(4.0, _atr_pct(bars, idx - 1) * 2.5))
                    stop = max(stop, prior_peak * (1 - trail / 100))
                if _num(row.get("low")) <= stop:
                    exit_idx = idx
                    exit_price = _sell_at_stop(row, stop)
                    break
                peak_high = max(peak_high, _num(row.get("high")))
        final_exit_idx = exit_idx
    # Slippage is charged once on the entry and proportionally across exits;
    # the sell fill is therefore below the signal price for every strategy.
    exit_price *= 1 - slippage_rate
    gross_return = (exit_price / entry_price - 1) * 100 if entry_price > 0 else -100.0
    net_return = gross_return - fee_bps_round_trip / 100
    after_idx = final_exit_idx + 20
    avoided = 0.0
    if after_idx < len(bars) and exit_price > 0:
        after_close = _num(bars[after_idx].get("close"))
        avoided = (exit_price - after_close) / exit_price * 100
    return {
        "gross_return_pct": gross_return,
        "net_return_pct": net_return,
        "peak_capture_pct": exit_price / max_high * 100 if max_high > 0 else 0.0,
        "holding_days": max(0, final_exit_idx - entry_idx),
        "avoided_crash_pct": avoided,
        "exit_index": final_exit_idx,
        "exit_price": exit_price,
        "entry_index": entry_idx,
        "entry_price": entry_price,
    }


def _make_trade_samples(
    entries: Sequence[Mapping[str, Any]], config: RadarConfig,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for entry in entries:
        if not _stage1_passes(entry, config):
            continue
        stats = _peak_stats(entry, require_post_window=False)
        if stats is None:
            continue
        bars = stats["bars"]
        t0, peak = stats["t0_index"], stats["peak_index"]
        low = _num(bars[t0].get("low"))
        if peak <= t0 + 10 or low <= 0 or _num(bars[peak].get("high")) / low < 1.30:
            continue
        entry_idx = _entry_index(bars, t0, peak)
        if entry_idx is None or entry_idx >= peak:
            continue
        result.append({**stats, "entry_index": entry_idx})
    return result


def _mdd(returns: Sequence[tuple[date, float]]) -> float:
    equity = peak = 1.0
    maximum = 0.0
    for _, value in sorted(returns, key=lambda item: item[0]):
        equity *= max(0.0, 1 + value / 100)
        peak = max(peak, equity)
        maximum = min(maximum, (equity / peak - 1) * 100)
    return maximum


def _strategy_rows(
    samples: Sequence[Mapping[str, Any]], *, fee_bps_round_trip: float,
    slippage_bps_per_side: float,
) -> list[ExitStrategyBacktestRow]:
    result: list[ExitStrategyBacktestRow] = []
    for strategy_id, label in STRATEGIES:
        metrics = [
            _simulate_trade(
                sample, strategy_id,
                fee_bps_round_trip=fee_bps_round_trip,
                slippage_bps_per_side=slippage_bps_per_side,
            )
            for sample in samples
        ]
        returns = [float(row["net_return_pct"]) for row in metrics]
        dated_returns = [
            (sample["bars"][int(row["entry_index"])]["date"], float(row["net_return_pct"]))
            for sample, row in zip(samples, metrics)
        ]
        count = len(metrics)
        avg_return = sum(returns) / count if count else 0.0
        avg_capture = sum(float(row["peak_capture_pct"]) for row in metrics) / count if count else 0.0
        avg_holding = sum(float(row["holding_days"]) for row in metrics) / count if count else 0.0
        avoided = sum(float(row["avoided_crash_pct"]) for row in metrics) / count if count else 0.0
        is_recommended = strategy_id == "artistic_split_exit"
        if not count:
            verdict = "조건을 만족하는 공통 진입 표본이 없습니다."
        elif is_recommended:
            verdict = f"예술적 3단 분할 매도의 평균 순수익은 {avg_return:+.1f}%, 고점 포착률은 {avg_capture:.1f}%입니다."
        else:
            verdict = f"공통 표본 {count}건에서 평균 순수익 {avg_return:+.1f}%, 고점 포착률 {avg_capture:.1f}%입니다."
        result.append(ExitStrategyBacktestRow(
            strategy_id=strategy_id,
            label=label,
            is_recommended=is_recommended,
            trade_count=count,
            win_rate_pct=(sum(value > 0 for value in returns) / count * 100) if count else 0.0,
            avg_net_return_pct=round(avg_return, 2),
            avg_peak_capture_pct=round(avg_capture, 2),
            avg_holding_days=round(avg_holding, 2),
            max_drawdown_pct=round(_mdd(dated_returns), 2),
            avoided_crash_pct=round(avoided, 2),
            verdict=verdict,
        ))
    return result


def _case_study(sample: Mapping[str, Any], artistic_capture: float | None) -> PeakCaseStudy:
    entry = sample["entry"]
    stock, master, profile, _ = _parts(entry)
    bars: Sequence[Mapping[str, Any]] = sample["bars"]
    peak = int(sample["peak_index"])
    metrics = sample["metrics"]
    t0 = int(sample["t0_index"])
    peak_date = bars[peak]["date"]
    peak_price = max(1, int(round(_num(sample["peak_high"]))))
    ma_gap = _num(metrics.get("peak_ma20_gap_pct"))
    signals: list[str] = []
    if ma_gap >= 8:
        signals.append(f"MA20 +{ma_gap:.1f}% 과열")
    vol = _num(metrics.get("peak_vol_ratio_20d"))
    if vol >= 1.8 and _num(metrics.get("peak_upper_wick_rate_pct")) > 0:
        signals.append(f"거래량 {vol:.1f}x 윗꼬리·음봉")
    flow = _num(metrics.get("pre_peak_smart_flow_mcap_pct"))
    if flow < 0:
        signals.append(f"고점 전 외인·기관 {flow:.2f}% 매도")
    days_to_break = metrics.get("post_peak_days_to_ma20_break")
    if days_to_break is not None:
        signals.append(f"{int(days_to_break)}일차 20선 이탈")
    ticker = normalize_ticker_code(stock.get("ticker") or master.get("ticker"))
    return PeakCaseStudy(
        ticker=ticker,
        name=str(stock.get("name") or master.get("name") or ticker),
        market=str(master.get("market") or stock.get("market") or "KOSPI").upper(),
        sector=str(stock.get("sector") or profile.get("sector") or "업종 미분류"),
        peak_date=peak_date,
        peak_price=peak_price,
        days_to_ma20_break=int(days_to_break) if days_to_break is not None else None,
        drawdown_20d_pct=metrics.get("post_peak_drawdown_20d_pct"),
        drawdown_60d_pct=metrics.get("post_peak_drawdown_60d_pct"),
        ma20_gap_at_peak_pct=round(ma_gap, 2),
        artistic_exit_capture_pct=round(artistic_capture, 2) if artistic_capture is not None else None,
        top_signals=signals[:4],
        naver_url=str(stock.get("naver_url") or f"https://stock.naver.com/domestic/stock/{ticker}/price"),
    )


def _radar_state(entry: Mapping[str, Any]) -> dict[str, Any] | None:
    bars = _daily(entry)
    if len(bars) < 20:
        return None
    stock, master, profile, _ = _parts(entry)
    flows = _flow_map(entry)
    current_idx = len(bars) - 1
    recent = bars[-252:]
    high = max(_num(row.get("high")) for row in recent)
    low = min(_num(row.get("low")) for row in recent)
    current = bars[-1]
    price = _num(current.get("close"))
    ma20 = _ma(bars, current_idx)
    volume_ratio = _volume_ratio(bars, current_idx)
    previous_close = _num(bars[-2].get("close"))
    flow5 = _flow_net(flows, bars, len(bars) - 5, len(bars))
    flow20 = _flow_net(flows, bars, len(bars) - 20, len(bars))
    market_cap = _market_cap_eok(bars, stock, entry.get("naver_row", {}))
    state = {
        **dict(stock),
        "ticker": normalize_ticker_code(stock.get("ticker") or master.get("ticker")),
        "name": str(stock.get("name") or master.get("name") or ""),
        "market": str(master.get("market") or stock.get("market") or "KOSPI").upper(),
        "sector": str(stock.get("sector") or profile.get("sector") or "업종 미분류"),
        "current_price": max(1, int(round(price))),
        "change_1d_pct": (price / previous_close - 1) * 100 if previous_close > 0 else 0.0,
        "market_cap_eok": market_cap,
        "dist_from_52w_high_pct": (price / high - 1) * 100 if high > 0 else 0.0,
        "dist_from_52w_low_pct": (price / low - 1) * 100 if low > 0 else 0.0,
        "ma20": ma20,
        "ma20_gap_pct": (price / ma20 - 1) * 100 if ma20 > 0 else 0.0,
        "flow_5d_eok": flow5,
        "flow_20d_eok": flow20,
        "volume_ratio_20d": volume_ratio,
        "_bars": bars,
        "_flows": flows,
    }
    if not state.get("price_series") or len(state.get("price_series", [])) < 10:
        cumulative = 0.0
        points = []
        for row in bars[-20:]:
            flow = flows.get(row["date"], {})
            cumulative += _num(flow.get("foreign")) + _num(flow.get("institutional"))
            points.append({
                "date": row["date"].strftime("%m-%d"),
                "close": max(1, int(round(_num(row.get("close"))))),
                "cum_smart_flow_eok": round(cumulative, 4),
            })
        state["price_series"] = points
    return state


def _risk_components(stock: Mapping[str, Any]) -> tuple[float, list[str]]:
    ma_gap = _num(stock.get("ma20_gap_pct"))
    if "ma20_gap_pct" not in stock:
        price, ma20 = _num(stock.get("current_price")), _num(stock.get("ma20"))
        ma_gap = (price / ma20 - 1) * 100 if price > 0 and ma20 > 0 else 0.0
    score = 30.0 if ma_gap >= 25 else 22.0 if ma_gap >= 18 else 12.0 if ma_gap >= 12 else 5.0 if ma_gap >= 8 else 0.0
    signals: list[str] = []
    if ma_gap >= 8:
        signals.append(f"MA20 +{ma_gap:.1f}% 단기 과열")

    volume_ratio = _num(stock.get("distribution_volume_ratio", stock.get("volume_ratio_20d")))
    distribution = bool(stock.get("distribution_candle"))
    if not distribution:
        recent_bars = stock.get("recent_bars")
        if isinstance(recent_bars, Sequence) and not isinstance(recent_bars, (str, bytes)):
            for row in recent_bars[-3:]:
                if not isinstance(row, Mapping):
                    continue
                opening = _num(row.get("open"))
                close = _num(row.get("close"))
                high = _num(row.get("high"), max(opening, close))
                ratio = _num(row.get("volume_ratio_20d", row.get("volume_ratio")))
                wick = (high - max(opening, close)) / close * 100 if close > 0 else 0.0
                body = (opening - close) / opening * 100 if opening > 0 else 0.0
                if ratio >= 1.8 and (wick >= 3.0 or body >= 3.0):
                    distribution = True
                    volume_ratio = max(volume_ratio, ratio)
    if distribution and volume_ratio >= 2.5:
        score += 25.0
        signals.append(f"거래량 {volume_ratio:.1f}x 급증 분배 캔들")
    elif distribution and volume_ratio >= 1.8:
        score += 14.0
        signals.append(f"거래량 {volume_ratio:.1f}x 윗꼬리·음봉")

    flow5 = _num(stock.get("flow_5d_eok", stock.get("smart_money_5d_eok")))
    market_cap = _num(stock.get("market_cap_eok"))
    if flow5 < 0:
        ratio = abs(flow5) / market_cap * 100 if market_cap > 0 else 3.0
        flow_score = min(25.0, 10.0 + ratio * 5.0)
        score += flow_score
        signals.append(f"최근 5일 외인·기관 {flow5:.1f}억 순매도")
    else:
        signals.append("외인·기관 5D 순매수 유지")

    price, ma20 = _num(stock.get("current_price")), _num(stock.get("ma20"))
    dist_high = _num(stock.get("dist_from_52w_high_pct"))
    if ma20 > 0 and price < ma20:
        score += 14.0
        signals.append("종가 20일선 하회")
    if -15.0 <= dist_high <= -6.0:
        score += 6.0
        signals.append(f"52주 고점 대비 {dist_high:.1f}% 이탈")
    return min(100.0, score), signals


def score_peak_risk(stock: Mapping[str, Any]) -> float:
    """Return a bounded 0..100 ceiling/distribution risk score."""
    return round(_risk_components(stock)[0], 1)


def _sell_stage(score: float) -> tuple[SellStage, str]:
    if score >= 70:
        return "EXIT_TOP_ALERT", "🔴 천장 분배 경보 — 잔여 물량 방어 청산"
    if score >= 50:
        return "SPLIT_SELL_2", "🟠 2차 분할 매도 구간 (30% 추가 익절)"
    if score >= 32:
        return "SPLIT_SELL_1", "🟡 1차 분할 익절 구간 (30% 수익 확정)"
    return "HOLD_TREND", "🟢 상승 추세 유지 (트레일링 보유)"


def _radar_items(entries: Sequence[Mapping[str, Any]], config: RadarConfig) -> list[PeakRadarItem]:
    rows: list[dict[str, Any]] = []
    for entry in entries:
        state = _radar_state(entry)
        if state is None or not _stage1_passes(entry, config):
            continue
        if _num(state.get("dist_from_52w_high_pct")) < -15.0 or _num(state.get("dist_from_52w_low_pct")) < 40.0:
            continue
        bars = state["_bars"]
        distribution = False
        distribution_ratio = 0.0
        for idx in range(max(0, len(bars) - 3), len(bars)):
            row = bars[idx]
            opening, close = _num(row.get("open")), _num(row.get("close"))
            high = _num(row.get("high"))
            wick = (high - max(opening, close)) / close * 100 if close > 0 else 0.0
            body = (opening - close) / opening * 100 if opening > 0 else 0.0
            ratio = _volume_ratio(bars, idx)
            if ratio >= 1.8 and (wick >= 3 or body >= 3):
                distribution = True
                distribution_ratio = max(distribution_ratio, ratio)
        state["distribution_candle"] = distribution
        state["distribution_volume_ratio"] = distribution_ratio
        score, signals = _risk_components(state)
        rounded_score = round(score, 1)
        stage, action = _sell_stage(rounded_score)
        rows.append({
            **state, "peak_risk_score": rounded_score, "sell_stage": stage,
            "recommended_action": action, "triggered_signals": signals,
        })
    selected = sorted(rows, key=lambda row: (-row["peak_risk_score"], row["ticker"]))[:20]
    result: list[PeakRadarItem] = []
    for rank, row in enumerate(selected, start=1):
        result.append(PeakRadarItem.model_validate({
            "rank": rank,
            "ticker": row["ticker"], "name": row["name"], "market": row["market"], "sector": row["sector"],
            "current_price": row["current_price"], "change_1d_pct": row["change_1d_pct"],
            "dist_from_52w_high_pct": row["dist_from_52w_high_pct"],
            "ma20_gap_pct": row["ma20_gap_pct"], "flow_5d_eok": row["flow_5d_eok"],
            "volume_ratio_20d": row["volume_ratio_20d"], "peak_risk_score": row["peak_risk_score"],
            "sell_stage": row["sell_stage"], "recommended_action": row["recommended_action"],
            "triggered_signals": row["triggered_signals"], "price_series": row["price_series"],
            "naver_url": row.get("naver_url") or f"https://stock.naver.com/domestic/stock/{row['ticker']}/price",
        }))
    return result


def build_peak_exit_snapshot(
    bundle: Mapping[str, Any], *, config: RadarConfig | None = None,
    fee_bps_round_trip: float = ROUND_TRIP_COST_PCT * 100,
    slippage_bps_per_side: float = 5.0,
) -> PeakExitSnapshot:
    """Build the Phase 16 report from histories already present in a bundle."""
    if (
        not math.isfinite(fee_bps_round_trip) or fee_bps_round_trip < 0
        or not math.isfinite(slippage_bps_per_side)
        or slippage_bps_per_side < 0 or slippage_bps_per_side >= 10_000
    ):
        raise ValueError("fees must be finite and non-negative; slippage must be below 10,000 bps per side")
    active_config = config or DEFAULT_CONFIG
    raw = bundle.get("peak_entries", bundle.get("entries", []))
    entries = [row for row in raw if isinstance(row, Mapping)] if isinstance(raw, Sequence) else []
    peak_samples: list[dict[str, Any]] = []
    continued_samples: list[dict[str, Any]] = []
    for entry in entries:
        if not _stage1_passes(entry, active_config):
            continue
        sample = _peak_stats(entry)
        if sample is None:
            continue
        if sample["peaked"]:
            sample["metrics"] = _peak_case_metrics(sample)
            peak_samples.append(sample)
        elif sample["continued"]:
            sample["metrics"] = _peak_case_metrics(sample)
            continued_samples.append(sample)
    metrics = _metric_rows(peak_samples, continued_samples)

    trades = _make_trade_samples(entries, active_config)
    for trade in trades:
        trade["metrics"] = _peak_case_metrics(trade)
    strategies = _strategy_rows(
        trades,
        fee_bps_round_trip=fee_bps_round_trip,
        slippage_bps_per_side=slippage_bps_per_side,
    )
    artistic = {
        normalize_ticker_code(_parts(sample["entry"])[0].get("ticker") or _parts(sample["entry"])[1].get("ticker")):
        _simulate_trade(
            sample, "artistic_split_exit",
            fee_bps_round_trip=fee_bps_round_trip,
            slippage_bps_per_side=slippage_bps_per_side,
        )["peak_capture_pct"]
        for sample in trades
    }
    cases = sorted(
        peak_samples,
        key=lambda sample: _num(sample["metrics"].get("post_peak_drawdown_60d_pct"), _num(sample["drawdown_low_60d_pct"])),
    )[:10]
    case_rows = [
        _case_study(
            sample,
            artistic.get(normalize_ticker_code(
                _parts(sample["entry"])[0].get("ticker")
                or _parts(sample["entry"])[1].get("ticker")
            )),
        )
        for sample in cases
    ]
    radar = _radar_items(entries, active_config)
    market_date = _as_day(bundle.get("market_date")) or date.today()
    mode = bundle.get("data_mode", "live")
    return PeakExitSnapshot.model_validate({
        "schema_version": "1.0.0",
        "meta": {
            "generated_at": datetime.now().astimezone(),
            "market_date": market_date,
            "data_mode": mode,
            "market_regime": bundle.get("market_regime"),
            "peaked_sample_count": len(peak_samples),
            "continued_sample_count": len(continued_samples),
            "backtest_trade_count": len(trades),
            "radar_item_count": len(radar),
            "recommended_strategy_id": "artistic_split_exit",
            "data_sources": list(bundle.get("data_sources", [])),
            "execution_fee_bps_round_trip": fee_bps_round_trip,
            "execution_slippage_bps_per_side": slippage_bps_per_side,
        },
        "peak_metrics": [item.model_dump() for item in metrics],
        "strategy_backtests": [row.model_dump() for row in strategies],
        "peak_cases": [row.model_dump() for row in case_rows],
        "peak_radar_items": [row.model_dump() for row in radar],
    })
