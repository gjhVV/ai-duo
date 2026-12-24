"""Exit signal evaluation and live portfolio-monitor collection."""

from __future__ import annotations

from datetime import date, datetime, timedelta
import logging
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .collectors.cache import JsonCache
from .collectors.dart import DartCollector
from .collectors.naver import NaverCollector, WICS_UPJONG_NAMES
from .config import RadarConfig
from .exit_models import (
    EXIT_ALERT_SIGNALS,
    ExitPosition,
    ExitPricePoint,
    ExitSignals,
    ExitSnapshot,
    ExitSnapshotMeta,
    Watchlist,
    WatchlistPosition,
)


LOGGER = logging.getLogger(__name__)
WON_PER_EOK = 100_000_000
NAVER_STOCK_URL = "https://stock.naver.com/domestic/stock/{ticker}/price"
THRESHOLD_EPSILON = 1e-9
ROUND_TRIP_COST_PCT = 0.35


def _as_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if len(text) == 8 and text.isdigit():
        return date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    return date.fromisoformat(text[:10])


def _number(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    try:
        result = float(str(value).replace(",", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _daily_rows(values: Sequence[Mapping[str, Any]], as_of: date) -> list[dict[str, Any]]:
    rows: dict[date, dict[str, Any]] = {}
    for raw in values:
        raw_day = raw.get("date", raw.get("localDate", raw.get("tradingDate")))
        if raw_day is None:
            continue
        try:
            day = _as_date(raw_day)
        except (TypeError, ValueError):
            continue
        close = _number(raw.get("close", raw.get("closePrice")))
        if day > as_of or close <= 0:
            continue
        opening = _number(raw.get("open", raw.get("openPrice")), close)
        high = max(close, _number(raw.get("high", raw.get("highPrice")), close))
        low = min(close, _number(raw.get("low", raw.get("lowPrice")), close))
        rows[day] = {
            "date": day,
            "open": opening if opening > 0 else close,
            "high": high,
            "low": low if low > 0 else close,
            "close": close,
            "volume": max(0.0, _number(raw.get("volume", raw.get("tradingVolume")))),
            "market_cap": _number(raw.get("market_cap", raw.get("marketCap"))),
        }
    return [rows[day] for day in sorted(rows)]


def _flow_amount_eok(row: Mapping[str, Any], keys_eok: tuple[str, ...], keys_won: tuple[str, ...]) -> float:
    for key in keys_eok:
        if row.get(key) is not None:
            return _number(row.get(key))
    for key in keys_won:
        if row.get(key) is not None:
            return _number(row.get(key)) / WON_PER_EOK
    return 0.0


def _flow_rows(values: Sequence[Mapping[str, Any]], as_of: date) -> list[dict[str, Any]]:
    rows: dict[date, dict[str, Any]] = {}
    for raw in values:
        raw_day = raw.get("date", raw.get("bizdate", raw.get("localDate")))
        if raw_day is None:
            continue
        try:
            day = _as_date(raw_day)
        except (TypeError, ValueError):
            continue
        if day > as_of:
            continue
        foreign = _flow_amount_eok(
            raw,
            ("foreign_eok", "foreigner_eok"),
            ("foreign", "foreigner", "foreignerNetBuyAmount"),
        )
        institutional = _flow_amount_eok(
            raw,
            ("inst_eok", "institutional_eok"),
            ("institutional", "institution", "organ", "organNetBuyAmount"),
        )
        rows[day] = {"date": day, "foreign": foreign, "institutional": institutional}
    return [rows[day] for day in sorted(rows)]


def _market_cap_eok(*values: Any) -> float:
    for value in values:
        if value is None:
            continue
        amount = _number(value)
        if amount <= 0:
            continue
        text = str(value)
        if "조" in text or "억" in text:
            return amount
        return amount / WON_PER_EOK if amount >= WON_PER_EOK else amount
    return 0.0


def _sector_for_profile(profile: Mapping[str, Any], listing: Mapping[str, Any], industry_map: Mapping[str, str]) -> str:
    sector = str(profile.get("sector") or listing.get("sector") or "").strip()
    if sector and sector != "업종 미분류" and not sector.startswith("업종#"):
        return sector
    code = str(profile.get("industry_code") or "").strip()
    if code:
        normalized = code.lstrip("0") or "0" if code.isdigit() else code
        padded = code.zfill(4) if code.isdigit() else code
        mapped = industry_map.get(code) or industry_map.get(normalized) or industry_map.get(padded)
        if mapped:
            return str(mapped)
        fallback = WICS_UPJONG_NAMES.get(normalized)
        if fallback:
            return fallback
        return f"업종#{code}"
    return sector or "업종 미분류"


def resolve_ticker_query(
    query: str, listings: Sequence[Mapping[str, Any]]
) -> tuple[str, str]:
    """Resolve a six-digit ticker or a Korean listing name to code and name."""
    text = str(query or "").strip()
    if not text:
        raise ValueError("종목명 또는 6자리 종목코드를 입력하세요")
    listing_rows = [row for row in listings if isinstance(row, Mapping)]

    def row_code(row: Mapping[str, Any]) -> str:
        for key in ("ticker", "itemCode", "stockCode", "code"):
            value = row.get(key)
            if value is not None and str(value).strip():
                return str(value).strip().upper().zfill(6)
        return ""

    def row_name(row: Mapping[str, Any]) -> str:
        for key in ("name", "stockName", "itemName"):
            value = row.get(key)
            if value is not None and str(value).strip():
                return str(value).strip()
        return ""

    code_match = re.search(r"(?<![A-Za-z0-9])([A-Za-z0-9]{6})(?![A-Za-z0-9])", text)
    if code_match and any(character.isdigit() for character in code_match.group(1)):
        ticker = code_match.group(1).strip().upper().zfill(6)
        row = next((item for item in listing_rows if row_code(item) == ticker), None)
        return ticker, row_name(row) if row and row_name(row) else text if text != ticker else ticker

    normalized = text.casefold()
    for row in listing_rows:
        name = row_name(row)
        if name.casefold() == normalized:
            return row_code(row), name
    for row in listing_rows:
        name = row_name(row)
        if normalized in name.casefold():
            return row_code(row), name
    raise ValueError(f"종목 마스터에서 '{text}' 종목을 찾을 수 없습니다")


def _price_series(rows: Sequence[Mapping[str, Any]]) -> list[ExitPricePoint]:
    result: list[ExitPricePoint] = []
    start = max(0, len(rows) - 20)
    for index in range(start, len(rows)):
        window = rows[max(0, index - 19):index + 1]
        ma20 = sum(float(row["close"]) for row in window) / len(window)
        result.append(
            ExitPricePoint(
                date=rows[index]["date"].strftime("%m-%d"),
                close=int(round(float(rows[index]["close"]))),
                ma20=round(ma20, 2),
            )
        )
    return result


def _reason_text(signals: ExitSignals, metrics: Mapping[str, float], position: WatchlistPosition) -> list[str]:
    reasons: list[str] = []
    if signals.stop_loss_hit:
        reasons.append(
            f"매수가 대비 {metrics['return_pct']:+.2f}%로 절대 손절 기준({position.stop_loss_pct:.1f}%)을 하회했습니다."
        )
    if signals.trailing_stop_hit:
        reasons.append(
            f"매수 이후 최고가 대비 {metrics['drawdown_pct']:.2f}%로 트레일링 스탑({metrics['effective_trailing_pct']:.1f}%)을 이탈했습니다."
        )
    if signals.below_ma20:
        reasons.append(
            f"종가({metrics['current_price']:,.0f}원)가 20일 이동평균선({metrics['ma20']:,.0f}원)을 하향 이탈했습니다."
        )
    if signals.flow_reversal:
        reasons.append(
            f"최근 5거래일 외인·기관 합산 순매수가 {metrics['flow_5d']:+.1f}억 원({metrics['flow_5d_mcap_pct']:+.2f}%)으로 매도 반전되었습니다."
        )
    if signals.climax_volume:
        reasons.append(
            f"거래량이 20일 평균의 {metrics['volume_ratio']:.2f}배로 급증하며 음봉을 기록했습니다."
        )
    if signals.overhang_alert:
        reasons.append("매수일 이후 유상증자·전환사채·신주인수권부사채 등 오버행 공시가 확인되었습니다.")
    if signals.time_stop_hit:
        reasons.append(
            f"보유 {int(metrics['holding_days'])}거래일 경과, 수익률 {metrics['return_pct']:+.2f}%와 20일 수급 부진으로 시간 손절 기준에 도달했습니다."
        )
    if signals.zombie_stagnant:
        reasons.append(
            f"보유 {int(metrics['holding_days'])}거래일 경과에도 수익률 {metrics['return_pct']:+.2f}%로 "
            "20일 횡보(좀비) 기준(+3.0% 미만)에 해당해 자금 회전 교체를 검토하세요."
        )
    if signals.overheated_ma20:
        reasons.append(
            f"현재가가 20일선보다 {metrics['ma20_gap_pct']:.1f}% 높아 단기 과열 분할 익절 구간에 도달했습니다."
        )
    elif signals.take_profit_2_hit:
        reasons.append(
            f"매수가 대비 {metrics['return_pct']:+.2f}%로 2차 분할 익절 구간에 도달했습니다. 권고 비중 30%를 검토하세요."
        )
    elif signals.take_profit_1_hit:
        reasons.append(
            f"매수가 대비 {metrics['return_pct']:+.2f}%로 1차 분할 익절 기준({position.take_profit_1_pct:.1f}%)에 도달했습니다. 권고 비중 30%를 검토하세요."
        )
    if not reasons:
        reasons.append(
            f"종가({metrics['current_price']:,.0f}원)가 20일선({metrics['ma20']:,.0f}원) 위에서 보유 추세를 유지 중입니다."
        )
        reasons.append(
            f"최근 5일({metrics['flow_5d']:+.1f}억)·20일({metrics['flow_20d']:+.1f}억) 외인·기관 합산 수급을 확인하세요."
        )
    if metrics["breakeven_lock_active"]:
        lock_reason = (
            f"최고/현재 수익률 +12% 도달로 본전 보호 잠금을 적용해 방어 손절선을 "
            f"매수가의 +1%인 {metrics['breakeven_lock_price']:,.0f}원 이상으로 올렸습니다."
        )
        if len(reasons) >= 4:
            reasons[-1] = lock_reason
        else:
            reasons.append(lock_reason)
    elif len(reasons) < 4:
        reasons.append(
            f"자동 방어 손절선은 {metrics['stop_price']:,.0f}원이며, 매수 기준 손실 한도는 {position.stop_loss_pct:.1f}%입니다."
        )
    return reasons[:4]


def evaluate_position(
    position: WatchlistPosition | Mapping[str, Any],
    daily_rows: Sequence[Mapping[str, Any]],
    flow_rows: Sequence[Mapping[str, Any]] = (),
    *,
    market: str = "KOSPI",
    sector: str = "업종 미분류",
    as_of_date: date | str | None = None,
    market_cap_eok: float = 0.0,
    overhang_event_count: int = 0,
    name: str | None = None,
    market_regime: str | None = None,
) -> ExitPosition:
    """Calculate one holding's nine exit signals and defensive stop price."""
    holding = position if isinstance(position, WatchlistPosition) else WatchlistPosition.model_validate(position)
    as_of = _as_date(as_of_date or date.today())
    daily = _daily_rows(daily_rows, as_of)
    if not daily:
        raise ValueError(f"no usable daily price data for {holding.ticker}")
    buy_rows = [row for row in daily if row["date"] >= holding.buy_date]
    if not buy_rows:
        raise ValueError(f"no daily price data on or after buy date for {holding.ticker}")
    current = daily[-1]
    current_price = float(current["close"])
    close_window = daily[-20:]
    ma20 = sum(float(row["close"]) for row in close_window) / len(close_window)
    previous_window = daily[-21:-1]
    previous_ma20 = (
        sum(float(row["close"]) for row in previous_window[-20:]) / len(previous_window[-20:])
        if previous_window else 0.0
    )
    volume_history = daily[-21:-1]
    average_volume = (
        sum(float(row["volume"]) for row in volume_history) / len(volume_history)
        if volume_history else 0.0
    )
    volume_ratio = float(current["volume"]) / average_volume if average_volume > 0 else 0.0
    peak_price = max(float(row["high"]) for row in buy_rows)
    holding_days = sum(row["date"] > holding.buy_date for row in daily)
    return_pct = (current_price / holding.avg_buy_price - 1) * 100
    peak_return_pct = (peak_price / holding.avg_buy_price - 1) * 100
    drawdown_pct = min(0.0, (current_price / peak_price - 1) * 100) if peak_price > 0 else 0.0
    recent_252 = daily[-252:]
    high_52w = max(float(row["high"]) for row in recent_252)
    dist_high_pct = (current_price / high_52w - 1) * 100 if high_52w > 0 else 0.0
    normalized_flows = _flow_rows(flow_rows, as_of)
    trailing_20_flows = normalized_flows[-20:]
    trailing_5_flows = trailing_20_flows[-5:]
    flow_20d = sum(row["foreign"] + row["institutional"] for row in trailing_20_flows)
    flow_5d = sum(row["foreign"] + row["institutional"] for row in trailing_5_flows)
    flow_reversal_days = sum(row["foreign"] + row["institutional"] < 0 for row in trailing_5_flows)
    market_cap = market_cap_eok or _market_cap_eok(current.get("market_cap"))
    flow_5d_mcap_pct = flow_5d / market_cap * 100 if market_cap > 0 else 0.0
    change_1d_pct = (
        (current_price / float(daily[-2]["close"]) - 1) * 100
        if len(daily) > 1 and float(daily[-2]["close"]) > 0 else 0.0
    )
    bearish_body_pct = (
        (float(current["open"]) - current_price) / float(current["open"]) * 100
        if float(current["open"]) > 0 else 0.0
    )
    below_ma20 = ma20 > 0 and (
        current_price <= ma20 * 0.98
        or (
            len(daily) > 1
            and current_price < ma20
            and float(daily[-2]["close"]) < previous_ma20
        )
    )
    atr_rows = daily[-20:]
    true_ranges: list[float] = []
    for index, row in enumerate(atr_rows):
        high = float(row["high"])
        low = float(row["low"])
        if index == 0:
            true_range = high - low
        else:
            previous_close = float(atr_rows[index - 1]["close"])
            true_range = max(high - low, abs(high - previous_close), abs(low - previous_close))
        true_ranges.append(max(0.0, true_range))
    atr_20d_pct = (
        (sum(true_ranges) / len(true_ranges)) / current_price * 100
        if current_price > 0 and true_ranges else 0.0
    )
    raw_dynamic_trailing_pct = -min(11.0, max(4.0, atr_20d_pct * 2.5))
    dynamic_trailing_stop_pct = (
        min(-3.0, raw_dynamic_trailing_pct + 2.0)
        if market_regime == "BEAR" else raw_dynamic_trailing_pct
    )
    effective_trailing_pct = (
        dynamic_trailing_stop_pct if holding.use_atr_trailing else holding.trailing_stop_pct
    )
    if market_regime == "BEAR" and not holding.use_atr_trailing:
        effective_trailing_pct = min(-3.0, holding.trailing_stop_pct + 2.0)
    trailing_activation_pct = 8.0 if holding.use_atr_trailing else 10.0
    ma20_gap_pct = (current_price / ma20 - 1) * 100 if ma20 > 0 else 0.0
    overheated_ma20 = ma20 > 0 and ma20_gap_pct >= 25.0 - THRESHOLD_EPSILON
    breakeven_lock_price = int(round(holding.avg_buy_price * 1.01))
    breakeven_lock_active = (
        peak_return_pct >= 12.0 - THRESHOLD_EPSILON
        or return_pct >= 12.0 - THRESHOLD_EPSILON
    )

    signals = ExitSignals(
        stop_loss_hit=return_pct <= holding.stop_loss_pct + THRESHOLD_EPSILON,
        trailing_stop_hit=(
            peak_return_pct >= trailing_activation_pct - THRESHOLD_EPSILON
            and drawdown_pct <= effective_trailing_pct + THRESHOLD_EPSILON
        ),
        below_ma20=below_ma20,
        flow_reversal=(
            flow_5d < 0
            and flow_reversal_days >= 3
            and flow_5d_mcap_pct <= -0.3 + THRESHOLD_EPSILON
        ),
        climax_volume=(
            volume_ratio >= 3.0
            and (change_1d_pct <= -2.0 or bearish_body_pct >= 3.0 - THRESHOLD_EPSILON)
        ),
        overhang_alert=overhang_event_count >= 1,
        time_stop_hit=holding_days >= 25 and return_pct < 3.0 and flow_20d <= 0,
        zombie_stagnant=holding_days >= 20 and return_pct < 3.0,
        take_profit_1_hit=return_pct >= holding.take_profit_1_pct - THRESHOLD_EPSILON,
        take_profit_2_hit=(
            return_pct >= holding.take_profit_2_pct - THRESHOLD_EPSILON
            or (
                return_pct >= 20.0 - THRESHOLD_EPSILON
                and dist_high_pct >= -8.0 - THRESHOLD_EPSILON
            )
        ),
        overheated_ma20=overheated_ma20,
    )
    alert_active = any(getattr(signals, key) for key in EXIT_ALERT_SIGNALS)
    if alert_active:
        status = "EXIT_ALERT"
        alert_labels = {
            "stop_loss_hit": "절대 손절선 이탈",
            "trailing_stop_hit": "트레일링 스탑 이탈",
            "below_ma20": "20일선 이탈",
            "flow_reversal": "수급 반전",
            "climax_volume": "거래량 폭증 음봉",
            "overhang_alert": "오버행 공시",
            "time_stop_hit": "시간 손절",
            "zombie_stagnant": "20일 좀비 횡보",
        }
        active_labels = [label for key, label in alert_labels.items() if getattr(signals, key)]
        action_label = f"🔴 {' · '.join(active_labels[:2])} 경보"
    elif signals.overheated_ma20:
        status = "TAKE_PROFIT"
        action_label = "🟡 단기 과열 분할 익절 (MA20 +25%↑)"
    elif signals.take_profit_2_hit:
        status = "TAKE_PROFIT"
        action_label = "🟡 2차 분할 익절 (30% 권장)"
    elif signals.take_profit_1_hit:
        status = "TAKE_PROFIT"
        action_label = "🟡 1차 분할 익절 구간 (30% 권장)"
    else:
        status = "HOLD"
        action_label = "🟢 보유 유지"

    stop_price = int(round(holding.avg_buy_price * (1 + holding.stop_loss_pct / 100)))
    if return_pct >= holding.take_profit_1_pct - THRESHOLD_EPSILON:
        stop_price = max(stop_price, holding.avg_buy_price)
    if peak_return_pct >= trailing_activation_pct - THRESHOLD_EPSILON:
        stop_price = max(
            stop_price,
            int(round(peak_price * (1 + effective_trailing_pct / 100))),
            int(round(ma20)) if ma20 > 0 else 0,
        )
    if breakeven_lock_active:
        stop_price = max(stop_price, breakeven_lock_price)
    stop_price = max(1, stop_price)
    metrics = {
        "return_pct": return_pct,
        "net_return_pct": return_pct - ROUND_TRIP_COST_PCT,
        "atr_20d_pct": atr_20d_pct,
        "dynamic_trailing_stop_pct": dynamic_trailing_stop_pct,
        "drawdown_pct": drawdown_pct,
        "current_price": current_price,
        "ma20": ma20,
        "flow_5d": flow_5d,
        "flow_20d": flow_20d,
        "flow_5d_mcap_pct": flow_5d_mcap_pct,
        "volume_ratio": volume_ratio,
        "holding_days": float(holding_days),
        "stop_price": float(stop_price),
        "effective_trailing_pct": effective_trailing_pct,
        "ma20_gap_pct": ma20_gap_pct,
        "breakeven_lock_active": float(breakeven_lock_active),
        "breakeven_lock_price": float(breakeven_lock_price),
    }
    return ExitPosition(
        ticker=holding.ticker,
        name=(name or holding.name or holding.ticker),
        market=market,
        sector=sector,
        avg_buy_price=holding.avg_buy_price,
        buy_date=holding.buy_date,
        shares=holding.shares,
        holding_trading_days=holding_days,
        current_price=int(round(current_price)),
        change_1d_pct=round(change_1d_pct, 4),
        return_pct=round(return_pct, 4),
        net_return_pct=round(return_pct - ROUND_TRIP_COST_PCT, 4),
        atr_20d_pct=round(atr_20d_pct, 4),
        dynamic_trailing_stop_pct=round(dynamic_trailing_stop_pct, 4),
        peak_price_since_buy=int(round(peak_price)),
        drawdown_from_peak_pct=round(drawdown_pct, 4),
        dist_from_52w_high_pct=round(dist_high_pct, 4),
        ma20=round(ma20, 2),
        volume_ratio_20d=round(volume_ratio, 4),
        flow_5d_eok=round(flow_5d, 4),
        flow_20d_eok=round(flow_20d, 4),
        suggested_stop_price=stop_price,
        status=status,
        action_label=action_label,
        signals=signals,
        reasons=_reason_text(signals, metrics, holding),
        notes=holding.notes,
        naver_url=NAVER_STOCK_URL.format(ticker=holding.ticker),
        price_series=_price_series(daily),
    )


def _make_snapshot(
    positions: Sequence[ExitPosition],
    *,
    market_date: date,
    data_sources: Sequence[str],
    data_mode: str = "live",
    market_regime: str | None = None,
) -> ExitSnapshot:
    sorted_positions = sorted(
        positions,
        key=lambda item: (
            {"EXIT_ALERT": 0, "TAKE_PROFIT": 1, "HOLD": 2}[item.status],
            -item.return_pct,
        ),
    )
    counts = {
        "HOLD": sum(item.status == "HOLD" for item in sorted_positions),
        "TAKE_PROFIT": sum(item.status == "TAKE_PROFIT" for item in sorted_positions),
        "EXIT_ALERT": sum(item.status == "EXIT_ALERT" for item in sorted_positions),
    }
    return ExitSnapshot(
        schema_version="1.0.0",
        meta=ExitSnapshotMeta(
            generated_at=datetime.now().astimezone(),
            market_date=market_date,
            data_mode=data_mode,
            total_positions=len(sorted_positions),
            hold_count=counts["HOLD"],
            take_profit_count=counts["TAKE_PROFIT"],
            exit_alert_count=counts["EXIT_ALERT"],
            data_sources=list(data_sources),
            market_regime=market_regime,
        ),
        positions=sorted_positions,
    )


def build_exit_snapshot(
    watchlist: Watchlist | Mapping[str, Any],
    *,
    market_date: date | str | None = None,
    naver_collector: Any | None = None,
    dart_collector: Any | None = None,
    config: RadarConfig | None = None,
    cache_dir: str | Path | None = None,
    disable_dart: bool = False,
) -> ExitSnapshot:
    """Collect live Naver/DART inputs and create a validated ExitSnapshot."""
    positions = watchlist if isinstance(watchlist, Watchlist) else Watchlist.model_validate(watchlist)
    as_of = _as_date(market_date or date.today())
    if not positions.positions:
        return _make_snapshot([], market_date=as_of, data_sources=[])

    active_config = config or RadarConfig.from_env()
    cache = JsonCache(cache_dir or active_config.cache_dir)
    naver = naver_collector or NaverCollector(cache=cache)
    dart = None if disable_dart else dart_collector
    if dart is None and not disable_dart and active_config.opendart_api_key:
        dart = DartCollector(active_config.opendart_api_key, cache=cache)

    start_dates = [position.buy_date - timedelta(days=60) for position in positions.positions]
    earliest_needed = min(as_of - timedelta(days=370), min(start_dates))
    listing_rows = naver.get_market_master(as_of, ("KOSPI", "KOSDAQ"))
    listings = {
        str(row.get("ticker", "")).strip().upper().zfill(6): dict(row)
        for row in listing_rows
        if isinstance(row, Mapping) and row.get("ticker")
    }
    industry_map: Mapping[str, str] = {}
    get_industry_map = getattr(naver, "get_industry_map", None)
    if callable(get_industry_map):
        try:
            candidate_map = get_industry_map(as_of)
            if isinstance(candidate_map, Mapping):
                industry_map = candidate_map
        except Exception as exc:
            LOGGER.warning("Naver industry mapping failed during exit monitor: %s", exc)

    market_regime: str | None = None
    get_index_data = getattr(naver, "get_index_daily_market_data", None)
    if callable(get_index_data):
        index_histories: dict[str, Any] = {}
        for index_market in ("KOSPI", "KOSDAQ"):
            try:
                index_rows = get_index_data(index_market, as_of - timedelta(days=150), as_of)
                if index_rows:
                    index_histories[index_market] = index_rows
            except Exception as exc:
                LOGGER.warning("Naver %s index lookup failed during exit monitor: %s", index_market, exc)
        if index_histories:
            # Reuse the radar's regime aggregation so both commands apply the same rule.
            from .pipeline import _combined_market_regime

            market_regime = _combined_market_regime(index_histories)

    results: list[ExitPosition] = []
    data_sources = ["naver_stock_api"]
    dart_used = False
    for position in positions.positions:
        ticker = position.ticker
        listing = listings.get(ticker, {})
        profile: Mapping[str, Any] = {}
        try:
            candidate_profile = naver.get_stock_profile(ticker, cache_date=as_of)
            if isinstance(candidate_profile, Mapping):
                profile = candidate_profile
        except Exception as exc:
            LOGGER.warning("Naver profile lookup failed for %s: %s", ticker, exc)
        market = str(listing.get("market") or profile.get("market") or "").upper()
        if market not in {"KOSPI", "KOSDAQ"}:
            raise ValueError(f"could not resolve KOSPI/KOSDAQ market for watchlist ticker {ticker}")
        daily_values = naver.get_daily_market_data(ticker, earliest_needed, as_of)
        daily = _daily_rows(daily_values, as_of)
        if not daily:
            raise ValueError(f"no usable daily price data for {ticker}")
        flow_start = max(earliest_needed, as_of - timedelta(days=150))
        flow_values = naver.get_investor_trading_value(
            ticker,
            flow_start,
            as_of,
            max_pages=5,
        )
        market_cap = _market_cap_eok(
            listing.get("market_cap_eok"),
            listing.get("market_cap"),
            profile.get("market_cap_eok"),
            profile.get("market_cap"),
            daily[-1].get("market_cap"),
        )
        overhang_count = 0
        if dart is not None and as_of > position.buy_date:
            dart_used = True
            lookback = max(0, (as_of - position.buy_date).days - 1)
            event_result = dart.get_company_events(
                ticker,
                as_of_date=as_of,
                overhang_lookback_days=lookback,
                overhang_max_events=0,
                catalyst_lookback_days=0,
            )
            if isinstance(event_result, Mapping):
                overhang_count = int(_number(event_result.get("overhang_event_count")))
        results.append(
            evaluate_position(
                position,
                daily,
                flow_values,
                market=market,
                sector=_sector_for_profile(profile, listing, industry_map),
                as_of_date=as_of,
                market_cap_eok=market_cap,
                overhang_event_count=overhang_count,
                name=str(profile.get("name") or listing.get("name") or position.name or ticker),
                market_regime=market_regime,
            )
        )
    if dart_used:
        data_sources.append("opendart")
    return _make_snapshot(
        results, market_date=as_of, data_sources=data_sources, market_regime=market_regime
    )
