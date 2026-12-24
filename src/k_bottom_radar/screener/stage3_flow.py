"""Stage 3: smart money flow intensity, persistence, and divergence (35 pts)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..config import DEFAULT_CONFIG, RadarConfig
from .common import StageResult, get_metric, number


def _price_change_and_flow_slope(stock: Mapping[str, Any]) -> tuple[float | None, float | None]:
    series = stock.get("price_series")
    if not isinstance(series, Sequence) or isinstance(series, (str, bytes)) or len(series) < 2:
        change = stock.get("price_change_20d_pct")
        slope = stock.get("smart_flow_slope_20d")
        return (
            None if change is None else number(change),
            None if slope is None else number(slope),
        )
    points = [point for point in series if isinstance(point, Mapping)]
    if len(points) < 2:
        return None, None
    first_close = number(get_metric(points[0], "close", "current_price"))
    last_close = number(get_metric(points[-1], "close", "current_price"))
    change = (last_close / first_close - 1) * 100 if first_close > 0 else None
    flows = [get_metric(point, "cum_smart_flow_eok", "smart_flow_cumulative_eok") for point in points]
    values = [number(value, float("nan")) for value in flows]
    if any(value != value for value in values):
        return change, None
    # Least-squares slope; only its sign is used for divergence detection.
    count = len(values)
    x_mean = (count - 1) / 2
    y_mean = sum(values) / count
    denominator = sum((index - x_mean) ** 2 for index in range(count))
    slope = sum((index - x_mean) * (value - y_mean) for index, value in enumerate(values)) / denominator
    return change, slope


def flow_price_divergence_detected(stock: Mapping[str, Any]) -> bool:
    """Return the same divergence decision used by stage 3 and the UI contract."""
    flow20 = stock.get("flow_20d")
    flow20 = flow20 if isinstance(flow20, Mapping) else stock
    price_change, flow_slope = _price_change_and_flow_slope(stock)
    if price_change is None:
        price_change = number(stock.get("price_change_20d_pct"), float("nan"))
    if flow_slope is None:
        flow_slope = number(stock.get("smart_flow_slope_20d"), float("nan"))
    return (
        price_change == price_change
        and -5 <= price_change <= 12
        and flow_slope == flow_slope
        and flow_slope > 0
    ) or bool(get_metric(flow20, "divergence_detected", default=False))


def score_stage3(stock: Mapping[str, Any], config: RadarConfig = DEFAULT_CONFIG) -> StageResult:
    """Score normalized 20-day flow (16), twin-buy persistence (11), divergence (8)."""
    flow20 = stock.get("flow_20d")
    flow20 = flow20 if isinstance(flow20, Mapping) else stock
    mcap = number(get_metric(stock, "market_cap_eok", "market_cap"))
    direct_ratio = get_metric(flow20, "smart_money_mcap_pct")
    if direct_ratio is not None:
        intensity_pct = number(direct_ratio)
    elif mcap > 0:
        intensity_pct = (
            number(get_metric(flow20, "foreign_eok", "foreign"))
            + number(get_metric(flow20, "inst_eok", "institutional", "institution"))
        ) / mcap * 100
    else:
        intensity_pct = 0.0
    floor = config.stage3_smart_money_mcap_min_pct
    full = max(config.stage3_smart_money_mcap_full_pct, floor + 0.01)
    intensity_score = 0.0 if intensity_pct < floor else min(16.0, 16 * intensity_pct / full)
    intensity_score = round(intensity_score, 1)
    evidence: list[str] = []
    risks: list[str] = []
    if intensity_score:
        evidence.append(f"최근 20일 외국인·기관 순매수는 시가총액 대비 {intensity_pct:+.2f}%입니다.")
    else:
        risks.append("최근 20일 외국인·기관 수급이 시가총액 대비 기준(+0.3%)에 미치지 못했습니다.")

    twin_days = int(number(get_metric(flow20, "twin_buy_days", "twin_buy_streak_days")))
    twin_score = min(8.0, max(0.0, twin_days))
    prior_foreign = number(get_metric(stock, "prior_foreign_20d_eok", "foreign_prev_20d_eok"))
    prior_inst = number(get_metric(stock, "prior_inst_20d_eok", "institution_prev_20d_eok"))
    current_foreign = number(get_metric(flow20, "foreign_eok", "foreign"))
    current_inst = number(get_metric(flow20, "inst_eok", "institutional", "institution"))
    turned_positive = bool(stock.get("flow_turnaround")) or (
        prior_foreign + prior_inst < 0 and current_foreign + current_inst > 0
    )
    if turned_positive:
        twin_score += 3.0
        evidence.append("외국인·기관 합산 수급이 직전 20일 매도에서 최근 매수로 전환됐습니다.")
    if twin_days >= config.stage3_twin_buy_days_min:
        evidence.append(f"최근 20거래일 외국인·기관 쌍끌이 매수가 {twin_days}일 발생했습니다.")
    elif twin_days:
        risks.append(f"쌍끌이 매수는 {twin_days}일로 기준 {config.stage3_twin_buy_days_min}일에 못 미칩니다.")
    twin_score = min(11.0, twin_score)

    divergence = flow_price_divergence_detected(stock)
    divergence_score = 8.0 if divergence else 0.0
    if divergence:
        evidence.append("주가가 바닥권에서 횡보하는 동안 누적 외인·기관 수급은 우상향했습니다.")
    else:
        risks.append("주가 횡보와 누적 수급 우상향이 동시에 나타나는 다이버전스는 확인되지 않았습니다.")
    twenty_day = current_foreign + current_inst
    five_day = number(get_metric(stock, "smart_money_5d_eok"))
    short_term_momentum = 0.0
    if twenty_day > 0 and five_day > 0 and five_day >= 0.35 * twenty_day:
        short_term_momentum = 2.0
        evidence.append(f"최근 5거래일 외인·기관 순매수 가속 (+{five_day:.1f}억)")
    elif twenty_day > 0 and five_day < 0 and abs(five_day) >= 0.30 * twenty_day:
        short_term_momentum = -3.0
        risks.append(
            f"20일 누적은 순매수이나 최근 5거래일 외인·기관 순매도 전환 주의 ({five_day:.1f}억)"
        )
    total_score = max(
        0.0,
        min(35.0, intensity_score + twin_score + divergence_score + short_term_momentum),
    )
    return StageResult(
        score=round(total_score, 1),
        maximum=35.0,
        evidence=tuple(evidence),
        risks=tuple(risks),
        details={
            "smart_money_intensity": intensity_score,
            "twin_buy_persistence": twin_score,
            "flow_price_divergence": divergence_score,
            "short_term_flow_momentum": short_term_momentum,
            "smart_money_mcap_pct": intensity_pct,
        },
    )
